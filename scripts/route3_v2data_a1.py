"""Frozen-A full-resolution replacement experiment, using only observation inputs."""
import argparse
from collections import Counter
from functools import lru_cache
import json
import os
from time import monotonic, sleep

import cv2
import numpy as np
import torch
from torch.nn import functional as F

import route3_v2data_prior_metrics as metrics
from route3_ovg_data import TRAIN_FRAMES
from route3_ovg_subpixel import intersect, save_json, save_npz
from route3_v2data_B_inputs import formal_unit, supervision
from route3_v2data_B_labels import StaticWorld
from route3_v2data_da3_filtered_capture import OUT as FILTER_AUDIT
from route3_v2data_da3_pose_audit import PAIR
from route3_v2data_prior_ablation import DA3_SLOT, cache_dir, da3_observation, load_da3, observation, read, view_ids
from route3_v2data_stage1 import MIX, ROOT, SEED, phase_tiers
from route3_v2data_stage1_da3_farhyp import ABLATION, data_for
from route3_v2data_stage1_da3_farhyp_eval import checkpoint, load_net
from src.aperture_renderer import aperture_disk
from src.ovg_a1 import CANDIDATES, CandidateScorer, apply_candidates, changes, peak_choice, routing
from src.ovg_net import scene_consistency
from src.ovg_optics import fixed_visible_surfels, raster


OUT=ROOT/'outputs/route3-v2data-a1-2026-12-03'
STEPS=10000
TRAIN_POINTS=2048
CHUNK_POINTS=8192
LR=1e-4
BATCHES_PER_CAL_TIER=6
EMA=.999


@lru_cache(maxsize=8)
def mesh(unit):
    return StaticWorld(unit/'labels/scene-geometry.npz',512)


def source_ids(item):
    tier,key,index=item
    available=view_ids(tier,key)
    ranked=sorted((j for j in available if j!=index),key=lambda j:(abs(index-j),j))[:4]
    if tier=='R' and set(ranked)&set(read(key)['heldout']):
        raise ValueError('Held-out R observation leaked into the candidate inputs')
    if len(ranked)<2 or len(set(ranked))!=len(ranked):
        raise ValueError('Candidate matching requires at least two distinct input views')
    return ranked


def tensor(x, value):
    return torch.as_tensor(value,dtype=torch.float32,device=x['rgb'].device)


def neighboring(item,x,mode='provided', scale=1.):
    tier,key,_=item
    data=load_da3(cache_dir(ABLATION,tier,key)/f'{mode}.npz')
    ids=source_ids(item)
    rows=[da3_observation(observation(tier,key,i),data,i,mode) for i in ids]
    poses=np.stack([r['pose'] for r in rows]).copy()
    poses[:,:3,3]*=scale
    return dict(rgb=tensor(x,np.stack([r['rgb'].transpose(2,0,1) for r in rows])),
                K=tensor(x,np.stack([r['K'] for r in rows])),pose=tensor(x,poses),
                depth=tensor(x,np.stack([r['depth'][DA3_SLOT] for r in rows])),
                conf=tensor(x,np.stack([r['confidence'][DA3_SLOT] for r in rows])),ids=ids)


def raw_candidate(item,x,mode='provided'):
    tier,key,index=item
    capture=FILTER_AUDIT/'capture'/key/'same-forward.npz' if tier=='B' and mode=='provided' else None
    compact=cache_dir(OUT/'raw-candidates',tier,key)/f'{mode}.npz'
    if capture is not None and capture.is_file():
        from route3_v2data_da3_filtered_audit import native
        with np.load(capture) as a:
            z,conf=(native(a[k][index]) for k in ('pre_depth','final_conf'))
            sky=native(a['sky'][index],cv2.INTER_NEAREST_EXACT)>0
        z=np.where(~sky & (conf==1) & np.isfinite(z) & (z>=.05) & (z<=200),z,0.)
    elif compact.is_file():
        d=load_da3(compact)
        loc=int(np.flatnonzero(d['indices']==index).item())
        z=d['depth'][loc]
    else:
        return None
    return tensor(x,z)


def depths_at(frozen,indices,raw):
    z=frozen['depth1'].flatten()[indices,None]
    grid=torch.logspace(np.log10(.3),np.log10(20.),CANDIDATES,device=z.device).expand(len(z),-1)
    return torch.cat((z,grid),1) if raw is None else torch.cat((z,grid,raw.flatten()[indices,None]),1)


def filter_labels(inventory,item,batch,indices):
    """Conservative exact center and subpixel supervision at routed points."""
    tier,key,idx=item
    x,y=batch[:2]
    if tier in ('R','G'):
        return x['rgb'].new_zeros(len(indices)),indices.new_zeros(len(indices),dtype=torch.bool)
    front=y['depth1'].flatten()[indices]
    alpha=y['alpha'].flatten()[indices]
    qualified=y['valid'].flatten()[indices]&y['valid_alpha'].flatten()[indices] & ((alpha==0)|(alpha==1))
    if tier=='C':
        reference=inventory.pair_reference(item,y)
        meta=read(key)
        fields=np.load(ROOT/meta['rows'][idx]['label'])
        with fields:
            same=(fields['center_surface_id']==fields['first_hit_object'])
        center=tensor(x,reference['gt']).flatten()[indices]
        center_ok=torch.as_tensor(reference['valid'] & same,device=indices.device).flatten()[indices]
        return center,qualified&center_ok&((front-center).abs()<=torch.finfo(torch.float16).eps*center)
    unit=formal_unit(key)
    frame=TRAIN_FRAMES[idx]
    fields=supervision(unit,frame,('depth_axial_m','center_visible','object_id','foreground_alpha','subpixel_grid'))
    center=tensor(x,fields['depth_axial_m']).flatten()[indices]
    flat=indices.cpu().numpy()
    fg=fields['foreground_alpha'].ravel()[flat]
    qualified &= torch.as_tensor(fields['center_visible'].ravel()[flat]&((fg==0)|(fg==1)),device=indices.device)
    qualified &= ((front-center).abs()<=torch.finfo(torch.float16).eps*center)&(center>0)
    q=np.flatnonzero(qualified.cpu().numpy())
    exact=np.zeros(len(flat),bool)
    if len(q):
        pos=flat[q]
        yx=np.column_stack((pos%512,pos//512))
        z,_,ids=intersect(mesh(unit),frame,yx,int(fields['subpixel_grid']))
        exact[q]=(z>0).all(-1)&(ids==fields['object_id'].ravel()[pos,None]).all(-1)
    return center,torch.as_tensor(exact,device=indices.device)


def deterministic(inventory):
    rng=np.random.default_rng(SEED+1)
    result=[]
    for tier in MIX['1b']:
        windows=list(dict.fromkeys(key for _,key,_ in inventory.items[tier]))
        for k in rng.choice(len(windows),BATCHES_PER_CAL_TIER,replace=False):
            result.append(next(i for i in inventory.items[tier] if i[1]==windows[k]))
    return result


def calibrate_routes(inventory, items):
    distributions={k:[] for k in ('confidence','depth_edge','rgb_detail','weak_depth','color_radius')}
    for item in items:
        x=inventory.load(item,'cpu')[0]
        depth,conf=x['prior_depth'][:,1],x['prior_conf'][:,1]
        has=(conf>0)&(depth>0)
        edge,rgb,valid=changes(torch.where(has,depth.clamp_min(.05).reciprocal(),0.),x['rgb'],has)
        delta=(x['rgb'][:,:,:,1:]-x['rgb'][:,:,:,:-1]).abs().mean(1)
        for key,values in (('confidence',conf[has]),('depth_edge',edge[valid]),('weak_depth',edge[valid]),
                           ('rgb_detail',rgb.flatten()),('color_radius',delta.flatten())):
            distributions[key].append(values.flatten()[::29].numpy())
    qs=dict(confidence=.20,depth_edge=.90,rgb_detail=.75,weak_depth=.50,color_radius=.70)
    t={k:float(np.quantile(np.concatenate(distributions[k]),q)) for k,q in qs.items()}
    t['color_radius']=max(t['color_radius'],1e-3)
    t['depth_edge']=max(t['depth_edge'],1e-4)
    t['occlusion_confidence']=float(np.quantile(np.concatenate(distributions['confidence']),.75))
    return t


def routed_indices(routed,limit=None,generator=None):
    idx=torch.nonzero(routed.flatten(),as_tuple=True)[0]
    if limit is not None and len(idx)>limit:
        idx=idx[torch.randperm(len(idx),device=idx.device,generator=generator)[:limit]]
    return idx


def candidates(scorer,x,other,frozen,raw,t,m,indices):
    descriptor=scorer.encode(x,other,t)
    outputs=[]
    for chunk in indices.split(CHUNK_POINTS):
        z=depths_at(frozen,chunk,raw)
        cost=scorer.compare(descriptor,x,other,chunk,z,t)
        outputs.append(dict(z=z,cost=cost,**peak_choice(z,cost,m)))
    return {k:torch.cat([v[k] for v in outputs]) for k in outputs[0]}


@torch.no_grad()
def calibrate_margins(scorer, net, inventory, items, t):
    rng=torch.Generator(device='cuda').manual_seed(SEED+2)
    scores=[[],[]]
    for item in items:
        x=inventory.load(item,'cuda')[0]
        base=net(x,protect_residual=True,render_heads=False)
        other=neighboring(item,x)
        idx=routed_indices(routing(x,t)[0],1024,rng)
        if not len(idx):
            continue
        v=candidates(scorer,x,other,base,raw_candidate(item,x),t,dict(m1=0.,m2=0.),idx)
        for acc,k in zip(scores,('ref_margin','peak_margin'),strict=True):
            d=v[k]
            acc.append(d[torch.isfinite(d)&(d>0)].cpu().numpy())
    m={k:float(max(.0001,np.quantile(np.concatenate(values),q)))
       for k,values,q in zip(('m1','m2'),scores,(.50,.25),strict=True) if values and any(len(v) for v in values)}
    if set(m)!=set(('m1','m2')):
        raise ValueError('Routed training-window sample has insufficient independent comparisons')
    return m


def score_loss(v,center,qualified):
    valid=v['valid']
    eligible=qualified&valid.any(1)
    distance=(v['z'].clamp_min(.05).log()-center.clamp_min(.05).log()[:,None]).abs().masked_fill(~valid,torch.inf)
    target=distance.argmin(1)
    logits=-30*v['cost'].masked_fill(~valid,1e4)
    loss=F.cross_entropy(logits,target,reduction='none')
    return torch.where(eligible,loss,0.).sum()/eligible.sum().clamp_min(1),int(eligible.sum())


def optimize_one(scorer,net,inventory,item,config,rng,*, smoke=False):
    batch=inventory.load(item,'cuda')
    x=batch[0]
    with torch.no_grad():
        frozen=net(x,protect_residual=True,render_heads=False)
    t,m=config['routing'],config['margins']
    other=neighboring(item,x)
    raw=raw_candidate(item,x)
    route,_=routing(x,t)
    idx=routed_indices(route,TRAIN_POINTS,rng)
    if not len(idx):
        return dict(routed=0,scored=0,labels=0,adopted=0,loss=0.,gradient=0.)
    out=candidates(scorer,x,other,frozen,raw,t,m,idx)
    prediction,picked=apply_candidates(frozen,idx,out,enabled=not smoke)
    if not torch.equal(prediction['depth1'].flatten()[idx[~picked]],frozen['depth1'].flatten()[idx[~picked]]) or \
       not torch.equal(prediction['inverse1'].flatten()[idx[~picked]],frozen['inverse1'].flatten()[idx[~picked]]):
        raise ValueError('Rejected candidate changed the frozen depth')
    if smoke and not torch.equal(prediction['inverse1'],frozen['inverse1']):
        raise ValueError('Step 0 is not exactly the frozen baseline')
    center,qualified=filter_labels(inventory,item,batch,idx)
    if item[0]=='R':
        # Use the existing held-out observation consistency. The soft depth
        # only averages the selected peak, and does not change rejection at inference.
        proxy=frozen['depth1'].clone().flatten()
        proxy[idx]=out['proposed']
        loss,support=scene_consistency(dict(depth1=proxy.reshape_as(frozen['depth1'])),batch[1])
        labels=int(support)
    else:
        loss,labels=score_loss(out,center,qualified)
    if smoke:
        gradients=torch.autograd.grad(loss,tuple(scorer.parameters()),allow_unused=True)
        gradient=float(sum(g.square().sum() for g in gradients if g is not None).sqrt())
    else:
        loss.backward()
        gradient=float(torch.nn.utils.clip_grad_norm_(scorer.parameters(),5.,error_if_nonfinite=True))
    return dict(routed=int(route.sum()),pixels=route.numel(),scored=len(idx),labels=labels,
                adopted=int(out['accepted'].sum()),loss=float(loss.detach()),gradient=gradient,
                source_views=other['ids'],shape=list(x['rgb'].shape[-2:]))


def initialize():
    metrics.gpu_setup(dict(training=dict(max_process_gpu_gib=12)))
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    inv=data_for('A')
    scorer=CandidateScorer().cuda()
    net=load_net(PAIR,'A').requires_grad_(False)
    return inv,scorer,net


def smoke():
    OUT.mkdir(parents=True,exist_ok=True)
    inv,scorer,net=initialize()
    sample=deterministic(inv)
    t=calibrate_routes(inv,sample)
    m=calibrate_margins(scorer,net,inv,sample,t)
    config=dict(fallback=str(checkpoint(PAIR,'A').relative_to(ROOT)), frozen=True,routing=t,margins=m,
                calibration_items=sample, seed=SEED, steps=STEPS, mix=MIX['1b'],learning_rate=LR,ema=EMA,
                sampling='Native-grid 2048 randomly drawn from routed sites per optimization batch. All routed sites at inference.',
                G_supervision='No sub-pixel same-surface evidence in G. Pass the existing sample through without a depth gradient.',
                raw_candidate='Add finite non-sky DA3 raw confidence==1 where the capture exists. Never change the fallback prior.')
    rng=torch.Generator(device='cuda').manual_seed(SEED)
    rows={}
    for tier in MIX['1b']:
        choices=[i for i in sample if i[0]==tier]
        for item in choices:
            torch.cuda.reset_peak_memory_stats()
            start=monotonic()
            row=optimize_one(scorer,net,inv,item,config,rng,smoke=True)
            torch.cuda.synchronize()
            row.update(item=item,seconds=monotonic()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            if row['gradient']>0 or tier=='G':
                break
        if tier in ('B','C','R') and row['gradient']<=0:
            raise ValueError(f'{tier} scoring had no gradient in the real training smoke')
        rows[tier]=row
    save_json(OUT/'config.json',config)
    save_json(OUT/'smoke.json',dict(batches=rows,
        measured_seconds_10k=STEPS*sum(rows[t]['seconds']*v/100 for t,v in MIX['1b'].items())))
    print('A1_SMOKE',rows,flush=True)


@torch.inference_mode()
def two_pixels(inventory,net,config):
    """Use a controlled ranking only to check the actual adoption/render path."""
    for item in inventory.items['B']:
        if TRAIN_FRAMES[item[2]]!=30:
            continue
        unit=formal_unit(item[1])
        with np.load(unit/'labels/scene-geometry.npz') as a:
            objects=dict(zip(a['object_names'].tolist(),a['object_ids'].tolist(),strict=True))
        if 'foreground_structure' not in objects or 'background_wall' not in objects:
            continue
        f=supervision(unit,30,('depth1','depth_axial_m','object_id','center_visible','first_hit_object'))
        wall=f['center_visible'] & (f['object_id']==objects['background_wall'])
        examples=np.flatnonzero(wall & (f['first_hit_object']==objects['foreground_structure'])
                                & (f['depth_axial_m']>1.03*f['depth1']))
        if not len(examples):
            continue
        batch=inventory.load(item,'cuda')
        x=batch[0]
        core=net(x,protect_residual=True,render_heads=False)
        mixed=torch.as_tensor(examples[:1],device='cuda')
        _,qualified=filter_labels(inventory,item,batch,mixed)
        if qualified.any():
            raise ValueError('A center-wall/front-rod pixel entered supervision')
        difference=np.abs(core['depth1'][0].cpu().numpy()-f['depth_axial_m'])
        select=wall & (np.abs(f['depth_axial_m']-f['depth1'])<.001*f['depth_axial_m']) & (difference>.10)
        choices=np.flatnonzero(select)
        indices=torch.as_tensor(choices[np.argsort(-difference.ravel()[choices])[:128]],device='cuda')
        actual,confirmed=filter_labels(inventory,item,batch,indices)
        if not confirmed.any():
            continue
        idx=indices[confirmed][:1]
        actual=actual[confirmed][:1]
        # Model a positive margin and full support at an actual pure-wall pixel.
        baseline=core['depth1'].flatten()[idx]
        fake_depth=torch.stack((baseline,actual,actual*.5),1)
        fake_cost=torch.tensor([[1.,0.,1.]],device='cuda')
        preferred=peak_choice(fake_depth,fake_cost,config['margins'])
        pred,accepted=apply_candidates(core,idx,preferred,enabled=True)
        if not accepted.all() or torch.equal(pred['depth1'],core['depth1']) or torch.equal(pred['inverse1'],core['inverse1']):
            raise ValueError('Controlled pure-wall acceptance had no geometry effect')
        pixel=torch.ones_like(core['depth1'],dtype=torch.bool).flatten()
        pixel[idx]=False
        if not torch.equal(pred['depth1'].flatten()[pixel],core['depth1'].flatten()[pixel]) or \
           not torch.equal(pred['inverse1'].flatten()[pixel],core['inverse1'].flatten()[pixel]):
            raise ValueError('Controlled acceptance modified the other pixels')
        K=x['K'][0]
        pupil=aperture_disk(64,.05/(2*1.4),device=K.device,dtype=K.dtype)
        focus=float(actual[0])
        def render(p):
            cloud=fixed_visible_surfels(p,x)
            return torch.stack([raster(cloud,K,focus,r,512,512).mean(0) for r in pupil.split(4)]).mean(0)
        before,after=render(core),render(pred)
        diff=(before-after).abs()
        if not (diff.max()>0):
            raise ValueError('Controlled accepted depth did not change the finished render')
        save_npz(OUT/'smoke-render.npz',baseline=before.cpu().numpy(),candidate=after.cpu().numpy())
        return dict(item=item,center_wall_front_rod_pixel=int(mixed[0]),excluded=True,
                    pure_wall_pixel=int(idx[0]),controlled_ranking=True, pure_wall_accepted=True,
                    baseline_depth=float(baseline[0]),accepted_depth=float(actual[0]),
                    max_render_linear_delta=float(diff.max()), changed_render_pixels=int((diff>1e-7).any(-1).sum()))
    raise ValueError('Could not locate both real B smoke-test pixels')


def qualify_and_plan():
    inv,scorer,net=initialize()
    config=read(OUT/'config.json')
    trials=read(OUT/'smoke.json')
    trials['two_pixels']=two_pixels(inv,net,config)
    for t,row in trials['batches'].items():
        item=tuple(row['item'])
        with torch.inference_mode():
            x=inv.load(item,'cuda')[0]
            other=neighboring(item,x)
            torch.cuda.reset_peak_memory_stats()
            start=monotonic()
            pred=net(x,protect_residual=True,render_heads=False)
            idx=routed_indices(routing(x,config['routing'])[0])
            full=candidates(scorer,x,other,pred,raw_candidate(item,x),config['routing'],config['margins'],idx)
            result,accepted=apply_candidates(pred,idx,full,enabled=False)
            if accepted.any() or not torch.equal(result['depth1'],pred['depth1']) or not torch.equal(result['inverse1'],pred['inverse1']):
                raise ValueError(f'{t} full native step-0 pose changed the fallback')
            torch.cuda.synchronize()
            row.update(full_forward_seconds=monotonic()-start,
                       full_forward_peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                       full_scored=len(idx),step_zero_exact=True)
    save_json(OUT/'qualification.json',trials)
    plan=[]
    for step,tier in enumerate(phase_tiers('1b')[:STEPS],1):
        rng=np.random.default_rng([SEED,1,step])
        plan.append(inv.choose(tier,rng))
    windows=list(dict.fromkeys((t,key) for t,key,i in plan))
    from route3_v2data_ffgs import jobs
    windows+=list(dict.fromkeys(('B',job[1]) for job in jobs() if not job[3]))
    need=[(t,k) for t,k in windows if read(cache_dir(ABLATION,t,k)/'provided.json')['valid_fraction']<1]
    save_json(OUT/'train-plan.json',plan)
    save_json(OUT/'raw-candidate-plan.json',need)
    print('A1_QUALIFIED',trials['two_pixels'],dict(Counter(t for t,k in need)),flush=True)


def train(candidate_worker=None):
    inv,scorer,net=initialize()
    plan=read(OUT/'train-plan.json')
    config=read(OUT/'config.json')
    if not (OUT/'qualification.json').is_file() or len(plan)!=STEPS:
        raise ValueError('A1 requires a qualified and fixed training plan')
    pending={(t,k):cache_dir(OUT/'raw-candidates',t,k)/'provided.npz'
             for t,k in read(OUT/'raw-candidate-plan.json')}
    if candidate_worker is None and any(not dest.is_file() for dest in pending.values()):
        raise ValueError('Incomplete candidate-only DA3 replay')
    opt=torch.optim.AdamW(scorer.parameters(),lr=LR)
    ema={k:p.detach().clone() for k,p in scorer.named_parameters()}
    counts=Counter()
    final=OUT/'checkpoints'/f'step-{STEPS:06d}.pt'
    if final.is_file():
        return
    final.parent.mkdir(parents=True,exist_ok=True)
    start=monotonic()
    previous=sorted(final.parent.glob('step-*.pt'))
    initial=0
    if previous:
        state=torch.load(previous[-1],weights_only=True,map_location='cuda')
        initial=state['step']
        scorer.load_state_dict(state['raw'])
        opt.load_state_dict(state['optimizer'])
        ema=state['ema']
        counts.update(state['counts'])
    for step in range(initial+1,STEPS+1):
        item=tuple(plan[step-1])
        cache=pending.get(item[:2])
        while cache is not None and not cache.is_file():
            try:
                os.kill(candidate_worker,0)
            except ProcessLookupError as error:
                raise RuntimeError(f'A1 raw-candidate worker exited before completing {cache}') from error
            sleep(1)
        rng=torch.Generator(device='cuda').manual_seed(SEED+step)
        opt.zero_grad(set_to_none=True)
        row=optimize_one(scorer,net,inv,item,config,rng)
        if not np.isfinite(row['loss']):
            raise FloatingPointError(f'Invalid A1 scorer loss at step {step}')
        if row['labels']:
            opt.step()
        with torch.no_grad():
            for name,p in scorer.named_parameters():
                ema[name].lerp_(p,1-EMA)
        counts[item[0]]+=1
        with (OUT/'train-steps.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(step=step,tier=item[0],**row))+'\n')
        if step%50==0:
            receipt=dict(step=step,counts=dict(counts),seconds=monotonic()-start,
                         resumed_from=initial,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            save_json(OUT/'progress.json',receipt)
            print('A1_TRAIN',receipt,flush=True)
        if step%1000==0:
            path=final.parent/f'step-{step:06d}.pt'
            temporary=path.with_suffix('.part')
            torch.save(dict(step=step,ema=ema,raw=scorer.state_dict(),optimizer=opt.state_dict(),counts=dict(counts)),temporary)
            temporary.rename(path)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('smoke','qualify','train'))
    cli.add_argument('--candidate-worker',type=int)
    a=cli.parse_args()
    {'smoke':smoke,'qualify':qualify_and_plan,'train':lambda:train(a.candidate_worker)}[a.action]()
