"""Paired frozen-A HR/LR refinement; training-only coverage and exact labels."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import os
import time

import numpy as np
import torch

from route3_ovg_subpixel import TRAIN_FRAMES, intersect, save_npz, save_json, ROOT
from route3_v2data_B_inputs import formal_unit, supervision
from route3_ovg_data import b_foreground_reference
from route3_v2data_stage3a import thin_surface_ids
from route3_v2data_stage3a_prior_diagnostic import gt_regions
from route3_v2data_stage1_da3_farhyp import data_for
from route3_v2data_stage1 import SEED, phase_tiers, batch_plan
from route3_v2data_thin_depth_train import PAIR, START
from route3_v2data_stage1_da3_farhyp_eval import load_net
from route3_v2data_a1 import mesh
from route3_v2data_B_batch import sha256
from route3_v2data_prior_ablation import read
from src.ovg_thin_match import ThinMatch, search_mask, pairs, bins_at, centres_at, visibility

OUT=ROOT/'outputs/route3-v2data-thin-match-2026-12-09'
THRESHOLDS=read(ROOT/'outputs/route3-v2data-a1-2026-12-03/config.json')['routing']
ARMS=('LR','HR')
STEPS=10000
RATE=1e-4
EMA=.999
PAIR_LIMIT=4096


def digest(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def key(item):
    return hashlib.sha256(json.dumps(list(item)).encode()).hexdigest()[:24]


def label_path(item):
    return OUT/'labels'/str(item[0])/(key(item)+'.npz')


def label_fields(item, dev=False):
    tier,name,idx=item
    if tier not in ('C','B'):raise ValueError('No G/R depth supervision')
    if tier=='B':
        unit=formal_unit(name)
        if unit is None or (not dev and unit.parent.name!='training') or (dev and unit.parent.name!='development'):
            raise ValueError(f'B label split mismatch {item}')
        frame=TRAIN_FRAMES[idx]
        lab=supervision(unit,frame,('depth1','alpha','valid','valid_alpha','depth_axial_m','center_visible',
                                     'object_id','foreground_alpha','subpixel_grid'))
        gt=lab['depth_axial_m']
        q=lab['valid']&lab['valid_alpha']&((lab['alpha']==0)|(lab['alpha']==1))
        q &= lab['center_visible'] & ((lab['foreground_alpha']==0)|(lab['foreground_alpha']==1))
        q &= (gt>0)&(abs(lab['depth1']-gt)<=np.finfo(np.float16).eps*gt)
        ref=b_foreground_reference(name,frame)
        ids=thin_surface_ids(unit)
        if (dev and name.split('-')[1]=='008') or (
                not len(ids) and read(unit/'scene-spec.json')['category']=='thin_structure'):
            ids=ref['foreground']
        z=gt_regions(ref,ids)[0]
        rod,gap=z['foreground'],z['gap_background']
        # Exactly filter_labels()'s 64 (or registered grid^2) subrays,
        # requiring the same object identity as the centre ray.
        indices=np.flatnonzero(q)
        reliable=np.zeros(gt.shape,bool)
        for ch in np.array_split(indices,max(1,int(np.ceil(len(indices)/8192)))):
            if not len(ch):continue
            zz,_,oo=intersect(mesh(unit),frame,np.column_stack((ch%gt.shape[1],ch//gt.shape[1])),int(lab['subpixel_grid']))
            reliable.flat[ch]=(zz>0).all(-1)&(oo==lab['object_id'].ravel()[ch,None]).all(-1)
        return gt,reliable,rod,gap
    meta=read(Path(name))
    if meta['split']!='train':raise ValueError('C label split mismatch')
    recipe=read(ROOT/meta['geometry_label_recipe'])
    with np.load(ROOT/meta['rows'][idx]['label']) as f:
        ids=f['center_surface_id'];front=f['depth1'].astype(np.float32)
        alpha=f['alpha'].astype(np.float32)
        origin=np.asarray(meta['rows'][idx]['c2w'],np.float32)[2,3]
        zz=np.asarray(recipe['rectangles'],np.float32)[:,0]-origin
        gt=zz[np.maximum(ids,1)-1]
        valid=f['valid']&(ids>0)
        reliable=valid&f['valid_alpha']&((alpha==0)|(alpha==1))&(ids==f['first_hit_object'])&(
            abs(front-gt)<=np.finfo(np.float16).eps*gt)
    # C's designated thin first card (generator width_bucket=thin); holes and
    # enclosed background follow the same GT bounding-box rule as B.
    thin=[1] if recipe['width_bucket']=='thin' else []
    z=gt_regions(dict(gt=gt,object_id=ids,valid=valid,foreground=np.arange(1,recipe['front_layers']+1)),thin)[0]
    return gt,reliable,z['foreground'],z['gap_background']


def prepare_label(item):
    p=label_path(item)
    if not p.exists():
        gt,reliable,rod,gap=label_fields(item)
        pp=pairs(gt,rod,gap,reliable)
        # GT stored float32 to preserve the source C metric depth exactly;
        # B source centre is already FP16. Only reliable pixels are retained.
        save_npz(p,gt=np.where(reliable,gt,0).astype(np.float32),reliable=reliable,pairs=pp,
                 rod=rod,gap=gap)
    with np.load(p) as d:
        return dict(item=list(item),pairs=len(d['pairs']),reliable=int(d['reliable'].sum()),bytes=p.stat().st_size)


def make_plan():
    if (OUT/'plan.json').exists():return read(OUT/'plan.json')
    inv=data_for('A'); schedule=phase_tiers('1b'); seq=[]
    refs={s:set(read(PAIR/'training/reference-pools'/f'step-{s:06d}.json')['scene_ids']) for s in (0,5000)}
    for s in range(1,STEPS+1):
        item,_,seed=batch_plan(inv,'1b',s,str(schedule[s-1]),refs[(s-1)//5000*5000])
        seq.append(dict(step=s,item=list(item),seed=seed))
    pool=list(dict.fromkeys(tuple(r['item']) for r in seq if r['item'][0] in ('B','C')))
    plan=dict(seed=SEED,steps=STEPS,sequence=seq,batch_sequence_sha256=digest(seq),
              pool=[list(x) for x in pool],eligible_inventory={k:len(inv.items[k]) for k in ('B','C','G','R')},
              pool_definition='All unique B/C frames in the frozen actual 10k 1b batch sequence; no development selection. Both arms use same pool.',
              A_sha256=sha256(START),thresholds=THRESHOLDS,windows=[15,31],pair_limit=PAIR_LIMIT,
              C_rod='Designated first card of width_bucket=thin; gap = background in rod bounding box, deeper than rod',
              supervision='Exact filter_labels B/C; G/R scheduled, no gradient nor optimizer/EMA update',
              lr=RATE,optimizer='AdamW',ema=EMA,weights=[1,1],arms=ARMS,
              s='unconstrained scalar as specified; nonpositive written inverse depth treated as divergence')
    save_json(OUT/'plan.json',plan)
    print('MATCH_PLAN',len(pool),plan['batch_sequence_sha256'],flush=True)
    return plan


def prepare_labels(workers):
    plan=make_plan();t=time.monotonic();rows=[]
    items=[tuple(i) for i in plan['pool']]
    # B meshes grouped per scene reduces repeat acceleration construction.
    items.sort(key=lambda x:(x[0],x[1],x[2]))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i,row in enumerate(ex.map(prepare_label,items,chunksize=1),1):
            rows.append(row)
            if i%50==0 or i==len(items):
                print('MATCH_LABEL',i,len(items),'elapsed',round(time.monotonic()-t,1),flush=True)
    save_json(OUT/'labels-receipt.json',dict(rows=rows,seconds=time.monotonic()-t,bytes=sum(r['bytes'] for r in rows)))


def setup(memory=14.):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.cuda.set_per_process_memory_fraction(memory*2**30/torch.cuda.get_device_properties(0).total_memory,0)


def frozen():
    return load_net(PAIR,'A').requires_grad_(False).eval()


def load_labels(item):
    with np.load(label_path(item)) as d:return {k:d[k] for k in d.files}


def counts_coverage(bins, gt, valid):
    lo=bins[:,[0,16]];hi=bins[:,[15,31]]
    continuous=((gt[:,None]>=lo)&(gt[:,None]<=hi)).any(1)
    near=(abs(bins-gt[:,None])<=.03*gt[:,None])
    return dict(pairs=len(gt),continuous=int(continuous.sum()),discrete=int(near.any(1).sum()),
                visible_discrete=int((near&valid).any(1).sum()),visible_any=int(valid.any(1).sum()))


@torch.no_grad()
def coverage(x,a,lab,windows=(15,31)):
    p=lab['pairs']
    m,old,rgb=search_mask(x,a,THRESHOLDS)
    out=dict(pairs=len(p),both=0,one=0,neither=0,windows={str(w):{} for w in windows})
    if not len(p):return out
    dev=m.device
    pi=torch.as_tensor(p,device=dev,dtype=torch.long)
    inside=m.flatten()[pi].sum(1)
    out.update(both=int((inside==2).sum()),one=int((inside==1).sum()),neither=int((inside==0).sum()))
    rho_gt=torch.as_tensor(lab['gt'],device=dev).flatten()
    for w in windows:
        totals=Counter()
        for sub in pi[:,1].split(4096):
            far=centres_at(a['depth1'][0],sub,w)
            bins,_=bins_at(a['inverse1'].flatten()[sub],far)
            valid=torch.stack([q[1] for q in visibility(x,sub,bins)]).any(0)&m.flatten()[sub,None]
            totals.update(counts_coverage(bins,1/rho_gt[sub],valid))
        out['windows'][str(w)]=dict(totals)
    return out


def choose_window():
    setup(8.)
    inv=data_for('A');net=frozen();t=time.monotonic()
    plan=read(OUT/'plan.json')
    rows=[];total={str(w):Counter() for w in (15,31)};route=Counter()
    pending={tuple(v) for v in plan['pool']}; done=0
    # Process labels as soon as the atomic cache arrives. The CPU label
    # producer and the GPU coverage calculation run concurrently.
    while pending:
        ready=sorted(i for i in pending if label_path(i).is_file())
        if not ready:
            if (OUT/'labels-receipt.json').exists():raise ValueError('Label receipt written with missing frame(s)')
            time.sleep(3);continue
        for item in ready:
            lab=load_labels(item);pending.remove(item);done+=1
            if not len(lab['pairs']):continue
            path=OUT/'coverage'/f'{key(item)}.json'
            if path.exists():result=read(path)
            else:
                with torch.no_grad():
                    x=inv.load(item,'cuda')[0]
                    a=net(x,protect_residual=True,render_heads=False,return_features=True)
                    result=coverage(x,a,lab)
                save_json(path,result)
            for w,c in result['windows'].items():total[w].update(c)
            route.update({k:result[k] for k in ('pairs','both','one','neither')})
            rows.append(dict(item=list(item),**result))
            if len(rows)%25==0:print('MATCH_COVERAGE',len(rows),'pool_checked',done,len(plan['pool']),round(time.monotonic()-t,1),flush=True)
    if not rows:raise ValueError('No reliable rod-gap pairs in training pool')
    selected=max((15,31),key=lambda w:total[str(w)]['continuous'])
    save_json(OUT/'window.json',dict(selected=selected,training_pool=plan['pool_definition'],counts=total,
              routing=route,scenes=len({(r['item'][0],r['item'][1]) for r in rows}),frames=len(rows),
              by_tier={tier:dict(scenes=len({r['item'][1] for r in rows if r['item'][0]==tier}),
                       frames=sum(r['item'][0]==tier for r in rows),pairs=sum(r['pairs'] for r in rows if r['item'][0]==tier)) for tier in ('B','C')},
              rows=rows,seconds=time.monotonic()-t))
    print('MATCH_WINDOW',selected,dict(total),flush=True)


def selected_indices(lab,mask,seed):
    dev=mask.device
    gt=torch.as_tensor(lab['gt'],device=dev)
    reliable=torch.as_tensor(lab['reliable'],device=dev)
    abs_idx=(reliable&mask[0]).flatten().nonzero().flatten()
    p=lab['pairs']
    if len(p)>PAIR_LIMIT:
        p=p[np.random.default_rng(seed).choice(len(p),PAIR_LIMIT,replace=False)]
    pp=torch.as_tensor(p,device=dev,dtype=torch.long)
    # All reliable routed pixels are supervised. A pair outside the route
    # uses the frozen depth on that endpoint, not a separately sampled pass.
    return gt,abs_idx,pp


def objective(module,x,a,lab,arm,window,seed,diagnostics=False):
    m,old,rgb=search_mask(x,a,THRESHOLDS)
    gt,idx,pp=selected_indices(lab,m,seed)
    pred,info=module(x,a,m,window,arm,idx,diagnostics=diagnostics)
    rho=pred['inverse1'].flatten()
    zgt=gt.flatten()
    abs_loss=(rho[idx].log()+zgt[idx].log()).abs().mean() if len(idx) else rho.new_zeros(())
    pair_loss=((rho[pp[:,0]].log()-rho[pp[:,1]].log())-(zgt[pp[:,1]].log()-zgt[pp[:,0]].log())).abs().mean() if len(pp) else rho.new_zeros(())
    # Count steps with nonzero derivative reaching a valid, routed output.
    # This excludes merely labelled pixels with no accepted candidate.
    active=torch.zeros_like(rho,dtype=torch.bool)
    if len(idx):
        active[idx]=info.get('has',info.get('valid',torch.zeros((len(idx),32),device=rho.device,dtype=torch.bool)).any(1))
    abs_grad=bool(len(idx) and (active[idx]&((rho[idx].detach().log()+zgt[idx].log()).abs()>0)).any())
    if len(pp):
        pe=(rho[pp[:,0]].detach().log()-rho[pp[:,1]].detach().log())-(zgt[pp[:,1]].log()-zgt[pp[:,0]].log())
        pair_grad=bool((active[pp].any(1)&(pe.abs()>0)).any())
    else:pair_grad=False
    return abs_loss+pair_loss,dict(abs=abs_loss,pair=pair_loss,abs_pixels=len(idx),pairs=len(pp),
             abs_grad=abs_grad,pair_grad=pair_grad,gate=info.get('gate',rho.new_zeros(1)).mean()),pred,info,m


def norms(module):
    return dict(s=float(abs(module.s.grad)) if module.s.grad is not None else 0.,
                descriptor=float(sum(float(p.grad.square().sum()) for n,p in module.named_parameters() if p.grad is not None and not n.startswith('readout') and n not in ('s','temperature'))**.5),
                readout=float(sum(float(p.grad.square().sum()) for n,p in module.named_parameters() if p.grad is not None and n.startswith('readout'))**.5))


def checkpoint(path,model,ema,opt,step,hashes,seconds):
    tmp=path.with_suffix('.part')
    torch.save(dict(model=model.state_dict(),ema=ema,optimizer=opt.state_dict(),step=step,hashes=hashes,
                    batch_sequence_sha256=digest(hashes),seconds=seconds),tmp)
    tmp.replace(path)


def train(arm,memory):
    setup(memory);plan=read(OUT/'plan.json');window=read(OUT/'window.json')['selected']
    inv=data_for('A');net=frozen()
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    mod=ThinMatch().cuda().train()
    ema={k:v.detach().clone() for k,v in mod.state_dict().items()}
    opt=torch.optim.AdamW(mod.parameters(),lr=RATE)
    path=OUT/'training'/arm;path.mkdir(parents=True,exist_ok=True)
    log=path/'steps.jsonl';ckdir=path/'checkpoints';ckdir.mkdir(exist_ok=True)
    hashes=[];counts=Counter();test=None;start=time.monotonic()
    if log.exists():raise FileExistsError(f'Use new or explicitly resume run: {log}')
    init_sha=digest([(k,hashlib.sha256(v.cpu().numpy().tobytes()).hexdigest()) for k,v in ema.items()])
    save_json(path/'initial.json',dict(init_sha256=init_sha,parameters=sum(p.numel() for p in mod.parameters()),
              descriptor_parameters=sum(p.numel() for n,p in mod.named_parameters() if not n.startswith('readout') and n not in ('s','temperature')),
              architecture=str(mod),window=window,arm=arm,config_batch_sequence_sha256=plan['batch_sequence_sha256']))
    with log.open('a',buffering=1) as f:
        for row in plan['sequence']:
            step=row['step'];item=tuple(row['item']);tier=item[0];t=time.monotonic()
            hashes.append(row)
            result=dict(step=step,tier=tier,s=float(mod.s.detach()),abs=0.,pair=0.,gate=0.,abs_pixels=0,pairs=0,
                        abs_grad=False,pair_grad=False)
            if tier in ('B','C'):
                lab=load_labels(item)
                with torch.no_grad():
                    x=inv.load(item,'cuda')[0]
                    a=net(x,protect_residual=True,render_heads=False,return_features=True)
                loss,v,pred,info,m=objective(mod,x,a,lab,arm,window,row['seed'])
                if v['abs_grad'] or v['pair_grad']:
                    if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                    opt.zero_grad(set_to_none=True)
                    first=test is None
                    if first:
                        off,_=mod(x,a,m,window,arm,enabled=False)
                        if not torch.equal(off['depth1'],a['depth1']) or not torch.equal(pred['depth1'],a['depth1']):
                            raise ValueError('Initial writeback not bitwise frozen A')
                    loss.backward()
                    if first:before=norms(mod)
                    if not all(torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None):raise ValueError('Nonfinite gradient')
                    opt.step()
                    with torch.no_grad():
                        for k,vv in mod.state_dict().items():ema[k].lerp_(vv,1-EMA)
                    if first:
                        # No extra optimiser update: verify descriptors after
                        # the real first update on that same batch.
                        opt.zero_grad(set_to_none=True)
                        l2,_,_,_,_=objective(mod,x,a,lab,arm,window,row['seed'])
                        l2.backward();after=norms(mod)
                        opt.zero_grad(set_to_none=True)
                        test=dict(step=step,off_bitwise=True,s0_bitwise=True,first_gradient=before,
                                  post_first_update_gradient=after,s=float(mod.s.detach()),extra_updates=0)
                        save_json(path/'unit-tests.json',test);print('MATCH_FIRST',arm,test,flush=True)
                        if before['s']<=0 or after['descriptor']<=0 or after['s']<=0:
                            raise ValueError('Real-batch gradient check failed')
                    counts.update({tier+'/absolute':int(v['abs_grad']),tier+'/pair':int(v['pair_grad'])})
                    result.update(abs_grad=v['abs_grad'],pair_grad=v['pair_grad'])
                result.update({k:float(v[k].detach()) if torch.is_tensor(v[k]) else v[k] for k in ('abs','pair','gate','abs_pixels','pairs')})
                result['s']=float(mod.s.detach())
                del x,a,pred,info,loss,v
            result.update(seconds=time.monotonic()-t,elapsed=time.monotonic()-start)
            f.write(json.dumps(result,allow_nan=False)+'\n')
            if step%50==0:print('MATCH_TRAIN',arm,step,result['elapsed'],result['s'],flush=True)
            if step in (500,5000,10000) or step%1000==0:
                checkpoint(ckdir/f'step-{step:06d}.pt',mod,ema,opt,step,hashes,result['elapsed'])
                save_json(path/'progress.json',dict(step=step,seconds=result['elapsed'],grad_steps=counts,
                          peak_gib=torch.cuda.max_memory_reserved()/2**30,eta_seconds=(STEPS-step)*result['elapsed']/step))
    actual=digest(hashes)
    if actual!=plan['batch_sequence_sha256']:raise ValueError('Batch schedule hash mismatch')
    save_json(path/'receipt.json',dict(arm=arm,steps=STEPS,batch_sequence_sha256=actual,init_sha256=init_sha,
              grad_steps=counts,seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_reserved()/2**30,unit_tests=test))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('plan','labels','window','train'))
    p.add_argument('--workers',type=int,default=10);p.add_argument('--arm',choices=ARMS);p.add_argument('--memory',type=float,default=14.)
    a=p.parse_args()
    if a.action=='plan':make_plan()
    elif a.action=='labels':prepare_labels(a.workers)
    elif a.action=='window':choose_window()
    else:train(a.arm,a.memory)
