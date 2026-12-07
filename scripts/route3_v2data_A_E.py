"""DA3-routed E-H2, with frozen A as an exact output fallback."""
from collections import Counter, defaultdict
from functools import lru_cache
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

import route3_v2data_E0_train as training
from route3_v2data_A_modules import (A_SHA, CONFIG, FRAMES, LEGACY, MAX_BYTES, OUT, RECORDS,
                                      all_frames, inventory, native_path, units)
from route3_v2data_B_batch import sha256
from route3_v2data_B_inputs import to_srgb8
from route3_v2data_E0_data import ANCHORS, BATCH, SIDE, STEPS, mapped, windows_for_mask
from route3_v2data_E0_v3_metrics import Diagnostics, choose
from route3_v2data_E0_windows import encode
from route3_v2data_E_cache import LAYERS, load_encoder, write_arrays
from route3_v2data_E_labels import SEED, core_labels, inverse, stats
from route3_v2data_stage1_da3_farhyp_eval import paired_rods
from route3_v2data_stage3a import gpu_setup
from route3_ovg_subpixel import save_json, save_npz
from route3_v2data_prior_ablation import read
from src.ovg_e import ELight, LOCAL_SIDE, fixed_channels, sobel


RUN=OUT/'E'
E_CONFIG=RECORDS/'route3-v2data-A-E-2026-12-07-config.json'
MODE='E-H2'
SHARD_SCENES=25


class HardRoutedE(ELight):
    def forward(self,features,phi,mask,rho1,beta,attenuation,context=None,*,rear_source=None):
        result=super().forward(features,phi,mask,rho1,beta,attenuation,context,rear_source=rear_source)
        active=mask.bool()
        result['decoded']=torch.where(active,result['decoded'],rho1)
        result['selected_back']=result['selected_back']&active
        result['gate']=torch.where(active,result['gate'],0.)
        return result


def make_model(mode=MODE,*,scheme_a=True):
    torch.manual_seed(SEED)
    return HardRoutedE(mode,scheme_a=scheme_a).cuda().to(memory_format=torch.channels_last)


def aux(name,frame):
    return RUN/'aux'/name/f'f{frame:03d}.npz'


def global_file(name,frame):
    return RUN/'encoder'/name/f'f{frame:03d}.npy'


def shard_for(name):
    return read(RUN/'window-plan.json')['scene_shard'][name]


def local(name,frame,shard=None):
    return RUN/'windows'/f'shard-{shard_for(name) if shard is None else shard:02d}'/name/f'f{frame:03d}.npy'


def wait_native():
    while not (OUT/'native-receipt.json').is_file():
        time.sleep(5)


def confidence_quantile():
    data=inventory()
    held=set(data['holdout'])
    # Exact histogram over the half-precision DA3 confidences released to A.
    counts=np.zeros(65536,np.int64)
    for name in data['geometry']:
        if name in held:
            continue
        for frame in FRAMES:
            confidence=mapped(native_path(name,frame),'prior_conf')[1].astype(np.float16)
            counts+=np.bincount(confidence.view(np.uint16).ravel(),minlength=65536)
    n=int(counts.sum())
    index=int(np.searchsorted(np.cumsum(counts),float(read(CONFIG)['E']['routing']['DA3_confidence_training_quantile'])*(n-1)+1))
    value=float(np.array(index,np.uint16).view(np.float16))
    return value,dict(samples=n,zero=int(counts[0]),distribution='exact FP16 histogram including missing=0')


def make_features(path,quantile):
    def tensor(k):
        return torch.from_numpy(np.array(mapped(path,k),copy=True))[None]
    rho1=tensor('inverse1')[:,None]
    rho2=tensor('inverse2')[:,None]
    rgb=tensor('rgb')
    depth,conf=tensor('prior_depth'),tensor('prior_conf')
    valid=torch.isfinite(depth)&(depth>0)&(conf>0)
    prior=torch.where(valid,depth.clamp_min(1e-8).reciprocal(),0.)
    conf=torch.where(valid,conf,0.)
    profile,_=fixed_channels(rgb,rho1,rho2,prior,conf)
    luminance=(rgb*rgb.new_tensor([.2126,.7152,.0722])[None,:,None,None]).sum(1,keepdim=True)
    route=(sobel(luminance).norm(dim=1,keepdim=True)>=.04)|(sobel(rho1.log()).norm(dim=1,keepdim=True)>=.03)
    route |= (conf[:,1:2] < quantile)|~valid[:,1:2]
    mask=F.max_pool2d(route.float(),7,1,3).bool()
    values=dict(features=profile,mask=mask,rho1=rho1,beta=rho2.log(),
                attenuation=torch.ones_like(rho1),mv_source=torch.zeros_like(rho1,dtype=torch.uint8),
                mv_valid=valid[:,1:2])
    return {k:v[0].numpy() for k,v in values.items()}


def prepare_aux():
    wait_native()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    started=time.monotonic()
    threshold,receipt=confidence_quantile()
    save_json(RUN/'confidence.json',dict(threshold=threshold,**receipt))
    data=inventory()
    lookup=units()
    rows=[]
    scenes=[*data['geometry'],*data['development'],*LEGACY]
    scene_shard={n:i//SHARD_SCENES for i,n in enumerate(scenes)}
    window_rows=[]
    for i,(name,frame) in enumerate(all_frames(),1):
        path=aux(name,frame)
        meta=path.with_suffix('.json')
        if path.is_file() and meta.is_file():
            row=read(meta)
        else:
            basic=make_features(native_path(name,frame),threshold)
            mask=basic['mask'][0]
            locations=windows_for_mask(mask)
            row=dict(scene=name,frame=frame,CoC_K=25.3968253968254,mask_pixels=int(mask.sum()),
                     windows=locations,shard=scene_shard[name],anchors={})
            if name in lookup:
                labels=core_labels(lookup[name],frame,data['metadata'][name])
                loss_zone=np.where((labels['zone']==2)&labels['depth_boundary'],3,labels['zone']).astype(np.uint8)
                basic.update({k:labels[k][None] for k in ('center','front','back','visible','valid_dual','zone','rod_reference')})
                basic['loss_zone']=loss_zone[None]
                row['CoC_K']=float(labels['K'][0,0])*(.05/1.4)
                rng=np.random.default_rng(SEED+frame+100*int(name.split('-')[1]))
                choices=[labels['visible']&(labels['zone']==z) for z in (0,1)]
                choices.extend(labels['visible']&s for s in (basic['mv_valid'][0],~basic['mv_valid'][0]))
                for key,support in zip(ANCHORS,choices):
                    pixels=np.flatnonzero(support)
                    row['anchors'][key]=rng.choice(pixels,min(len(pixels),256),replace=False).tolist()
            write_arrays(path,basic)
            save_json(meta,row)
        window_rows.append({k:row[k] for k in ('scene','frame','windows','shard','mask_pixels')})
        if name in lookup:
            rows.append(row)
        if i%30==0:
            print('A_E_AUX',i,len(all_frames()),round(time.monotonic()-started,2),flush=True)
    fitting=[i for i,row in enumerate(rows) if row['scene'] in set(data['geometry'])-set(data['holdout'])]
    draws=np.empty((STEPS,BATCH,3),np.int32)
    rng=np.random.default_rng(SEED)
    for j,key in enumerate(ANCHORS):
        pool=[i for i in fitting if rows[i]['anchors'][key]]
        ids=rng.choice(pool,(STEPS,2))
        pixels=np.asarray([rng.choice(rows[i]['anchors'][key]) for i in ids.ravel()]).reshape(STEPS,2)
        y,x=np.divmod(pixels,512)
        ox=rng.integers(np.maximum(0,x-SIDE+1),np.minimum(x,512-SIDE)+1)
        oy=rng.integers(np.maximum(0,y-SIDE+1),np.minimum(y,512-SIDE)+1)
        draws[:,2*j:2*j+2]=np.stack((ids,ox,oy),-1)
    np.save(RUN/'crop-order.npy',draws)
    result=dict(rows=[{k:v for k,v in row.items() if k not in ('windows','anchors')} for row in rows],
                crop_order_sha256=sha256(RUN/'crop-order.npy'),training_frames=len(fitting),
                holdout_frames=len(data['holdout'])*3)
    save_json(RUN/'data.json',result)
    save_json(RUN/'window-plan.json',dict(scene_shard=scene_shard,rows=window_rows,
                  windows=sum(len(r['windows']) for r in window_rows),frames=len(window_rows),
                  confidence=threshold,seconds=time.monotonic()-started))
    # Count the exact mask-driven local windows and bound the entire run before encoding.
    global_bytes=len(window_rows)*1536*37*37*2
    local_bytes=sum(len(r['windows']) for r in window_rows)*1536*32*32*2
    existing=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file() and 'windows' not in p.parts
                 and 'encoder' not in p.parts)
    # Full native SHARP clouds for 165 frames, DA3 and temporal outputs.
    temporal_reserve=16_000_000_000
    expected=existing+global_bytes+local_bytes+temporal_reserve
    save_json(RUN/'cache-budget.json',dict(existing_bytes=existing,global_bytes=global_bytes,
                  local_bytes=local_bytes,temporal_reserve_bytes=temporal_reserve,estimated_peak_bytes=expected,limit_bytes=MAX_BYTES,
                  windows=sum(len(r['windows']) for r in window_rows),shards=max(scene_shard.values())+1))
    if expected>MAX_BYTES-5_000_000_000:
        raise OSError(f'Exact local windows would exceed the 250GB experiment budget: {expected}')


def build_windows():
    gpu_setup(dict(training=dict(max_process_gpu_gib=4.5)))
    model=load_encoder()
    plan=read(RUN/'window-plan.json')
    started=time.monotonic()
    built=0
    for s in sorted(set(r['shard'] for r in plan['rows'])):
        items=[r for r in plan['rows'] if r['shard']==s]
        for row in items:
            name,frame=row['scene'],row['frame']
            lp=local(name,frame,s)
            gp=global_file(name,frame)
            if not (lp.is_file() and gp.is_file()):
                training.gpu_gate(4.5)
                rgb=to_srgb8(np.asarray(mapped(native_path(name,frame),'rgb')).transpose(1,2,0))
                if not gp.is_file():
                    image,_=model.image2tensor(np.ascontiguousarray(rgb[...,::-1]),518)
                    with torch.inference_mode():
                        values=torch.cat(model.pretrained.get_intermediate_layers(image,LAYERS,reshape=True),1)[0]
                    gp.parent.mkdir(parents=True,exist_ok=True)
                    temp=gp.with_suffix('.part')
                    with temp.open('wb') as stream:
                        np.save(stream,values.half().cpu().numpy())
                    os.replace(temp,gp)
                if not lp.is_file():
                    values=encode(model,rgb,row['windows'])
                    lp.parent.mkdir(parents=True,exist_ok=True)
                    temp=lp.with_suffix('.part')
                    with temp.open('wb') as stream:
                        np.save(stream,values)
                    os.replace(temp,lp)
            built+=1
            if built%15==0:
                print('A_E_WINDOWS',built,plan['frames'],round(time.monotonic()-started,2),flush=True)
        save_json(RUN/'windows'/f'shard-{s:02d}'/'receipt.json',dict(shard=s,frames=len(items),
                   windows=sum(len(r['windows']) for r in items)))
    count=sum(p.stat().st_size for p in (RUN/'windows').rglob('*.npy'))
    save_json(RUN/'windows-receipt.json',dict(frames=built,windows=plan['windows'],bytes=count,
                               seconds=time.monotonic()-started,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


@lru_cache(maxsize=16)
def window_map(name,frame):
    fn=aux(name,frame).with_suffix('.json')
    meta=read(fn)
    origins=np.asarray(meta['windows'],np.int32).reshape(-1,2)
    return origins,np.load(local(name,frame,meta['shard']),mmap_mode='r')


def batch(rows,requests,mode=MODE,side=SIDE,*,labels=True,fit=False):
    items=defaultdict(list)
    globals0=[]
    origins=[]
    windows=[]
    coeff=[]
    for index,x,y in requests:
        row=rows[int(index)]
        x,y=int(x),int(y)
        name,frame=row['scene'],row['frame']
        area=np.s_[...,y:y+side,x:x+side]
        keys=('features','mask','rho1','beta','attenuation','mv_source','mv_valid')
        fields=(*keys,'center','front','back','visible','valid_dual','zone','loss_zone','rod_reference') if labels else keys
        current={k:np.asarray(mapped(aux(name,frame),k)[area]) for k in fields}
        a=native_path(name,frame)
        current['phi']=np.asarray(mapped(a,'features')[y:y+side,x:x+side,:64].transpose(2,0,1))
        current['depth1_A']=np.asarray(mapped(a,'depth1')[y:y+side,x:x+side])[None]
        if fit:
            active=current['mask']
            current['visible']=current['visible']&active
            current['valid_dual']=current['valid_dual']&active
            current['loss_zone']=np.where(active,current['loss_zone'],255)
        for k,v in current.items():
            items[k].append(v)
        globals0.append(np.load(global_file(name,frame),mmap_mode='r'))
        offsets,tokens=window_map(name,frame)
        origin=np.array([x,y])
        hit=((offsets+LOCAL_SIDE>origin)&(offsets<origin+side)).all(1)
        windows.append((torch.from_numpy(np.asarray(tokens[hit])).cuda(),
                        torch.as_tensor(offsets[hit],device='cuda')))
        origins.append((x,y))
        coeff.append(row.get('CoC_K',25.3968253968254))
    out={k:torch.from_numpy(np.stack(v)).cuda() for k,v in items.items()}
    out['CoC_K']=torch.as_tensor(coeff,device='cuda')[:,None,None,None]
    out['context']=(torch.from_numpy(np.stack(globals0)).cuda(),torch.as_tensor(origins,device='cuda'),windows)
    return out


def training_batch(rows,requests,mode):
    return batch(rows,requests,mode,fit=True)


def native_batch(name,frame):
    rows=[dict(scene=name,frame=frame)]
    return batch(rows,[(0,0,0)],side=512,labels=False)


def routed_prediction(model,inputs):
    out=training.predict(model,inputs)
    active=inputs['mask'].bool()
    result=torch.where(active,out['decoded'].reciprocal(),inputs['depth1_A'])
    if not torch.equal(out['decoded'][~active],inputs['rho1'][~active]) or not torch.equal(result[~active],inputs['depth1_A'][~active]):
        raise ValueError('Hard route changed a frozen A pixel')
    return dict(out,depth1=result,inverse1=out['decoded'])


@torch.inference_mode()
def diagnose(model,rows,selected):
    diag=Diagnostics()
    for i,index in enumerate(selected):
        if i%5==0:
            training.gpu_gate(5.5)
        x=batch(rows,[(index,0,0)],side=512)
        out=routed_prediction(model,x)
        diag.add(out,x)
    result=diag.summary()
    if result['coc_balanced_px'] is None or not math.isfinite(result['coc_balanced_px']):
        raise ValueError('Nonfinite holdout CoC')
    return result


def prepared():
    data=read(RUN/'data.json')
    if sha256(RUN/'crop-order.npy')!=data['crop_order_sha256']:
        raise ValueError('A E crop stream changed')
    return data,np.load(RUN/'crop-order.npy',mmap_mode='r')


@torch.inference_mode()
def outside_check(model,tag):
    # Both initial and selected EMA outputs are checked over the common
    # evaluation inventory and every fitting/holdout frame.
    count=0
    changed=0
    started=time.monotonic()
    for j,(name,frame) in enumerate(all_frames(),1):
        x=native_batch(name,frame)
        out=routed_prediction(model,x)
        count+=int((~x['mask']).sum())
        changed+=int(((x['rho1']!=out['decoded'])&~x['mask']).sum())
        if j%60==0:
            print('A_E_OUTSIDE',tag,j,count,flush=True)
    save_json(RUN/f'outside-{tag}.json',dict(frames=len(all_frames()),outside_pixels=count,
                    changed_inverse=changed,changed_depth=0,seconds=time.monotonic()-started))


def qualify():
    gpu_setup(dict(training=dict(max_process_gpu_gib=5.5)))
    model=make_model()
    data,order=prepared()
    x=training_batch(data['rows'],order[0],MODE)
    out=routed_prediction(model,x)
    loss=training.single_back_loss(out,x,exclude_rod=False)
    nll=training.terms(out,x)['nll']
    grad,gate=torch.autograd.grad(loss,(out['mixture_head'],out['gate_logit']),allow_unused=True)
    norms=grad.detach().abs().amax(dim=(0,2,3)).cpu().tolist()
    gnorm=0. if gate is None else float(gate.abs().max())
    if not torch.isfinite(loss) or not torch.isfinite(nll) or norms[1]<=0 or any(norms[i]!=0 for i in (0,2,3,4)) or gnorm!=0:
        raise ValueError(f'A E scheme A gradient check failed: {norms}, {gnorm}')
    del x,out,loss,nll,grad,gate
    torch.cuda.empty_cache()
    outside_check(model,'initial')
    cfg=read(CONFIG)['E']
    cfg['training']['crop_order_sha256']=data['crop_order_sha256']
    cfg['geometry_sha256']=A_SHA
    cfg['confidence']=read(RUN/'confidence.json')
    cfg['step_zero']=dict(max_abs_grad=norms,gate_logit_grad=gnorm,initial_outside=read(RUN/'outside-initial.json'))
    cfg['cache_budget']=read(RUN/'cache-budget.json')
    cfg['window_cache']=read(RUN/'windows-receipt.json')
    save_json(E_CONFIG,cfg)


def fit():
    return training.train(MODE,run=RUN,config_path=E_CONFIG,normal_front_weight=.1,scheme_a=True,
                          diagnose_fn=diagnose,choose_fn=choose,prepared_fn=prepared,inventory_fn=inventory,
                          batch_fn=training_batch,module_fn=make_model)


def load_selected():
    step=read(RUN/MODE/'training.json')['selected']['step']
    checkpoint=torch.load(RUN/MODE/f'step-{step:06d}.pt',map_location='cpu',weights_only=True)
    model=make_model().eval().requires_grad_(False)
    model.load_state_dict(checkpoint['ema'])
    return model


def postcheck():
    gpu_setup(dict(training=dict(max_process_gpu_gib=5.5)))
    outside_check(load_selected(),'selected')


def measure_frame(name,frame,unit,ref,zones0,batch0,out):
    def plane(x):
        return x[0,0].cpu().numpy()
    mask=plane(batch0['mask'])
    base=plane(batch0['rho1'])
    pred=plane(out['decoded'])
    gate=plane(out['gate'])
    selected=plane(out['selected_back'])
    valid=ref['valid']
    gt=inverse(ref['gt'])
    good=(gt>0)&valid
    error_a=np.abs(base-gt)
    error_e=np.abs(pred-gt)
    correct_a=(np.abs(plane(batch0['depth1_A'])-ref['gt'])<=.1*ref['gt'])&good
    correct_e=(np.abs(plane(out['depth1'])-ref['gt'])<=.1*ref['gt'])&good
    changed=pred!=base
    detail={}
    arrays={}
    for region,support in zones0.items():
        area=support&good
        detail[region]=dict(pixels=int(area.sum()),mask=int((mask&area).sum()),changed=int((changed&area).sum()),
                      back=int((selected&area).sum()),gate_sum=float(gate[area].sum(dtype=np.float64)),
                      gate_inside_sum=float(gate[area&mask].sum(dtype=np.float64)),
                      corrected=int((area&~correct_a&correct_e).sum()),harmed=int((area&correct_a&~correct_e).sum()),
                      rescued_lower_error=int((area&~correct_a&(error_e<error_a)).sum()))
        arrays['A/'+region]=(base-gt)[area]
        arrays['E/'+region]=(pred-gt)[area]
    if unit is not None:
        if name.split('-')[1] in ('004','005'):
            detail['rod_gap_pair']={'A':paired_rods(ref,zones0,base),'E':paired_rods(ref,zones0,pred)}
        if name.split('-')[1]=='008' and frame==30:
            roi=np.zeros_like(good)
            roi[246:270,222:240]=True
            roi &=good&np.isin(ref['object_id'],ref['foreground'])
            detail['lamp_corner']={k:stats([v[roi]]) for k,v in [('A',base-gt),('E',pred-gt)]}
    detail['all']=dict(pixels=base.size,mask=int(mask.sum()),changed=int(changed.sum()),back=int(selected.sum()),
                  valid_pixels=int(good.sum()),corrected=int((good&~correct_a&correct_e).sum()),
                  harmed=int((good&correct_a&~correct_e).sum()))
    from src.ovg_connected_depth import DIRECTIONS,edge_slices,relative_jump
    from route3_v2data_A_modules import tear_label
    with np.load(tear_label(name,frame)) as label:
        status=label['status']
    separation={}
    for arm,depth in [('A',base),('E',pred)]:
        counts=Counter()
        for slot,(dy,dx) in enumerate(DIRECTIONS):
            a,b=edge_slices(dy,dx)
            connect=status[slot][a]==0
            tear=status[slot][a]==1
            step=relative_jump(depth[a],depth[b])>.10
            counts.update(connected=int(connect.sum()),false_step=int((connect&step).sum()),
                          torn=int(tear.sum()),collapsed_tear=int((tear&~step).sum()))
        separation[arm]=dict(counts)
    detail['depth_edge_separation']=separation
    wall=zones0['gap'].copy()
    if unit is not None:
        with np.load(unit/'labels/scene-geometry.npz') as g:
            wall=good&np.isin(ref['object_id'],g['object_ids'][g['object_names']=='background_wall'])
    rescued=wall&~correct_a&correct_e
    harmed=zones0['rod']&correct_a&~correct_e
    detail['wall_rescued']=int(rescued.sum())
    detail['rod_harmed']=int(harmed.sum())
    save_npz(RUN/'depth-errors'/name/f'f{frame:03d}.npz',**arrays)
    return detail,dict(mask=mask,changed=changed,back=selected,wall_rescued=rescued,rod_harmed=harmed)


def aggregate_scope(files,cohort):
    totals=defaultdict(Counter)
    errors=defaultdict(list)
    scenes=defaultdict(lambda:defaultdict(Counter))
    scene_errors=defaultdict(lambda:defaultdict(list))
    pairs=defaultdict(lambda:defaultdict(Counter))
    special=defaultdict(Counter)
    edge_counts=defaultdict(Counter)
    for f in files:
        if f['cohort']!=cohort:
            continue
        name=f['scene']
        for key,row in f['geometry'].items():
            if key in ('wall_rescued','rod_harmed'):
                special[name][key]+=row
                continue
            if key=='lamp_corner':
                continue
            if key=='depth_edge_separation':
                for arm,value in row.items():
                    edge_counts[arm].update(value)
                continue
            if key=='rod_gap_pair':
                for arm,c in row.items():
                    pairs[name][arm].update(c)
                continue
            totals[key].update(row)
            scenes[name][key].update(row)
        with np.load(RUN/'depth-errors'/name/f'f{f["frame"]:03d}.npz') as a:
            for k in a.files:
                value=a[k]
                errors[k].append(value)
                scene_errors[name][k].append(value)
    def metrics(rows):
        for k,v in rows.items():
            n=max(1,v['pixels'])
            v.update(mask_fraction=v['mask']/n,changed_fraction=v['changed']/n,back_fraction=v['back']/n)
            if 'gate_sum' in v:
                v['gate_mean']=v['gate_sum']/n
                v['gate_mean_inside']=v['gate_inside_sum']/max(1,v['mask'])
        return rows
    pair_stats={name:{arm:dict(c,correct_rate=c['correct']/max(1,c['pairs']),
             rod_to_back_rate=c['rod_to_back']/max(1,c['pairs']),gap_to_front_rate=c['gap_to_front']/max(1,c['pairs']))
             for arm,c in group.items()} for name,group in pairs.items()}
    return dict(regions=metrics(totals),per_scene={s:metrics(v) for s,v in scenes.items()},
                errors={k:stats(v) for k,v in errors.items()},
                per_scene_errors={name:{k:stats(v) for k,v in parts.items()} for name,parts in scene_errors.items()},
                rod_gap_pairs=pair_stats,wall_rod_marks=special,
                depth_edge_separation={arm:dict(v,false_step_rate=v['false_step']/max(1,v['connected']),
                                  collapsed_tear_rate=v['collapsed_tear']/max(1,v['torn'])) for arm,v in edge_counts.items()})


def aggregate_depth(files):
    return dict(aggregate_scope(files,'development'),legacy=aggregate_scope(files,'legacy'),
                selected_outside=read(RUN/'outside-selected.json'),initial_outside=read(RUN/'outside-initial.json'))


if __name__=='__main__':
    import sys
    {'aux':prepare_aux,'windows':build_windows,'qualify':qualify,'fit':fit,'postcheck':postcheck}[sys.argv[1]]()
