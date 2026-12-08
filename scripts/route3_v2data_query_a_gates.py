"""Train and evaluate ray-level Query gates on a frozen DA3-visible geometry."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import subprocess
import sys
from time import monotonic

import cv2
import numpy as np
import torch
from torch import nn

import route3_v2data_a1 as a1
import route3_v2data_gt_hidden_diagnostic as diagnostic
import route3_v2data_prior_metrics as metrics
import route3_v2data_stage3b as query
from route3_ovg_data import TRAIN_FRAMES
from route3_ovg_subpixel import save_json, save_npz
from route3_v2data_B_batch import sha256
from route3_v2data_B_labels import StaticWorld
from route3_v2data_bokehme_attribution import cached_case, reference_labels
from route3_v2data_E0_v4_optics import base as optical_replay, query_net, render
from route3_v2data_ffgs_report import contrast, draw_grid, image_scalar, pool
from route3_v2data_optics import linear_reference, observed_background
from route3_v2data_prior_ablation import adapted, read
from route3_v2data_stage1 import complete_optical
from route3_v2data_stage1_evaluate import p2_focus
from route3_v2data_stage1_visualize import display, largest_error_crop, rgb_image
from route3_v2data_stage2_eval import f2_for, oracle_hidden, peeled_truth
from route3_v2data_stage2_train import b_optical_cases
from src.aperture_renderer import aperture_disk
from src.layered_aperture import merge_layers,pixel_layer
from src.ovg_optics import fixed_visible_surfels,raster


OUT=a1.ROOT/'outputs/route3-v2data-query-A-gates-2026-12-04'
RECORD=a1.ROOT/'03_实验记录/records'/(OUT.name+'.json')
EVALUATION='evaluation-exact'
ARMS=('F2','Query','N1','N2')
EFFECTS=('used','observed_used','missing_expected','missing_observed','unobservable_expected',
         'unmatched_content','matched_content','blocked_contribution')
RAY_FIELDS=20
GATE_FIELDS=17
STEPS=3000
SEED=20261204
WEIGHT=.001
TRAIN_RAYS=16


def initialize(memory_gib=12):
    metrics.gpu_setup(dict(training=dict(max_process_gpu_gib=memory_gib)))
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    backbone=a1.load_net(a1.PAIR,'A').requires_grad_(False)
    return backbone,query_net().requires_grad_(False).eval()


def read_per_source(views,sources,packed,audit):
    weights=audit['weights']
    q=audit['query_indices']
    slots=packed['source_slots'][q]
    sx,sy=np.clip(np.floor(packed['source_xy'][q]+.5).astype(int),0,511).transpose(2,0,1)
    active=weights>0
    edge=np.zeros_like(weights)
    mix=np.zeros_like(weights)
    rgb=np.zeros((*weights.shape,3),np.float32)
    for slot,view in enumerate(views):
        i,j=np.nonzero((slots==slot)&active)
        row,col=sy[i,j],sx[i,j]
        edge[i,j]=view['edge_distance'][row,col]
        rgb[i,j]=view['rgb_linear'][row,col]
        if sources is not None:
            alpha=sources[slot]['foreground_alpha'][row,col].astype(np.float32)
            mix[i,j]=2*np.minimum(alpha,1-alpha)
    mean=(rgb*weights[...,None]).sum(1)
    dispersion=(np.abs(rgb-mean[:,None])*weights[...,None]).sum(1).mean(-1)
    return np.column_stack(((edge.clip(0,16)*weights).sum(1)/16.,dispersion,
                            (weights**2).sum(1),(mix*weights).sum(1)))


def tags(visible,hidden,matched,metadata):
    if hidden is None:
        return visible
    cloud=merge_layers(visible,hidden)
    fields=cloud.colors.new_zeros((len(cloud.means),7))
    n=len(visible.means)
    fields[n:,0]=1.
    fields[n:,1]=torch.as_tensor(matched,device=fields.device)
    fields[n:,2:6]=torch.as_tensor(metadata,device=fields.device)
    fields[n:,6]=hidden.means[:,2].clamp_min(.1).log().clamp(-3,5)/5
    return replace(cloud,colors=torch.cat((cloud.colors,fields),dim=1))


def ray_features(before,after,fill,visible_alpha,signal,focus,stop):
    mass=signal[...,0:1]
    metadata=signal[...,2:5]/mass.clamp_min(1e-7)
    log_z=signal[...,6:7]/mass.clamp_min(1e-7)
    # Channel 1 holds surface truth. Channel 5 measures GT mixing for the
    # audit. Neither is allowed to enter a gate.
    return torch.cat((before,after,after-before,fill,1-visible_alpha[...,None],
                      mass,metadata,log_z,mass.new_full(mass.shape,np.log(focus)/5),
                      mass.new_full(mass.shape,1.4/stop)),-1)


def trace(visible,hidden,K,focus,stop,offsets,fill):
    for i in range(0,len(offsets),4):
        sl=slice(i,i+4)
        rgb,av=raster(visible,K,focus,offsets[sl],512,512,return_alpha=True)
        base=(rgb+(1-av[...,None])*fill[sl]).clamp(0,1)
        if hidden is None:
            old=base
            signal=base.new_zeros((*base.shape[:-1],7))
        else:
            out,aq=raster(hidden,K,focus,offsets[sl],512,512,return_alpha=True)
            old=(out[...,:3]+(1-aq[...,None])*fill[sl]).clamp(0,1)
            signal=out[...,3:]
        yield sl,base,old,signal,ray_features(base,old,fill[sl],av,signal,focus,stop)


def ray_truth(world,frame,focus,offset,indices,*, need_observed=True):
    camera=world.cameras[frame-1]
    shift=np.r_[offset,0.]
    origin=camera[:3,3]+camera[:3,:3]@shift
    point,tri=world.cast(frame,origin,(world.rays[indices]*focus-shift)@camera[:3,:3].T)
    good=tri>=0
    oid=np.zeros(len(tri),np.int32)
    oid[good]=world.tri_obj[tri[good]]
    visible,inside,center_first,_=world.visible(frame,point,oid)
    known=inside&good&np.isfinite(center_first).all(-1)
    hidden=known&~visible
    blocked=known&visible&np.isin(oid,world.fg)
    observed=np.zeros(len(tri),bool)
    if need_observed:
        for other in sorted((f for f in TRAIN_FRAMES if f!=frame),key=lambda f:abs(f-frame)):
            todo=np.flatnonzero(hidden&~observed)
            if not len(todo):
                break
            found,*_=world.visible(other,point[todo],oid[todo])
            observed[todo[found]]=True
    return known,hidden,blocked,observed


def inputs(network,geometry,x,frame,ref,peel,sources,views,cases,*,actual_gt=False):
    K=x['K'][0]
    if actual_gt:
        z=K.new_tensor(np.where(ref['valid']&(ref['gt']>0),ref['gt'],1e4))
        visible=pixel_layer(x['rgb'][0].permute(1,2,0),z,K,torch.eye(4,device=K.device))
    else:
        z=geometry['depth1'][0]
        visible=fixed_visible_surfels(geometry,x)
    zn=z.cpu().numpy()
    bands={(focus,stop):query.optical_band(zn,K,focus,stop) for focus,stop in cases}
    packed=query.pack_frame(views,frame,zn,list(bands.values()))
    store=query.FrameQueries(views,packed)

    def hidden(focus,stop):
        band=bands[focus,stop]
        used=store.active('native',focus,stop)
        audit={}
        layer=query.hidden_cloud(network,store,dict(frame=frame,input='native',
                                 case=dict(focus_m=focus,fstop=stop)),K,z,band,indices=used,
                                 placement_depth=z,audit=audit)
        match,_,_=diagnostic.corresponding(layer,audit,packed,sources,views,frame,ref,peel,K)
        metadata=read_per_source(views,sources,packed,audit) if layer is not None else np.zeros((0,4),np.float32)
        return layer,match,metadata,len(used)
    return K,visible,hidden,z


def scene_inputs(unit):
    views,_=diagnostic.gallery.scene_views(dict(unit=unit))
    sources=[a1.supervision(unit,frame,('depth_axial_m','center_visible','object_id','foreground_alpha'))
             for frame in TRAIN_FRAMES]
    return views,sources,StaticWorld(unit/'labels/scene-geometry.npz',512)


def train_scene(inv,net,network,scene,frame,specs,dest,*,f2_version):
    views,sources,world=scene_inputs(inv.b[scene])
    unit=inv.b[scene]
    item=('B',scene,TRAIN_FRAMES.index(frame))
    observed=inv.load(item,'cuda')[0]
    x=adapted(observed,item,'R5',a1.ABLATION)
    geom=net(x,protect_residual=True,render_heads=False)
    ref=reference_labels(unit,frame)
    peel=peeled_truth(unit,scene,frame)
    K,visible,hidden,_=inputs(network,geom,observed,frame,ref,peel,sources,views,
                              [(s['focus'],s['fstop']) for s in specs])
    for spec in specs:
        label=spec['truth'].stem.removesuffix('-optics')
        path=dest/(label+'.npz')
        if path.is_file():
            continue
        timing=monotonic()
        focus,stop=spec['focus'],spec['fstop']
        near='focus0' in label
        offsets=aperture_disk(TRAIN_RAYS,.05/(2*stop),device=K.device,dtype=K.dtype)
        fill=observed_background(spec,observed,focus,offsets,version=f2_version)
        layer,match,metadata,queries=hidden(focus,stop)
        tagged=tags(visible,layer,match,metadata) if layer is not None else None
        target=linear_reference(spec)
        base_sum=K.new_zeros((512,512,3))
        samples=[]
        rng=np.random.default_rng([SEED,frame,int(focus*1e6)])
        for sl,base,old,signal,features in trace(visible,tagged,K,focus,stop,offsets,fill):
            base_sum+=base.sum(0)
            for j,offset in enumerate(offsets[sl].cpu().numpy()):
                mass=signal[j,:,:,0].flatten()
                changed=(old[j]-base[j]).flatten(0,1)
                supported=((mass>=WEIGHT)&(changed.abs().amax(1)>1e-7)).nonzero(as_tuple=True)[0].cpu().numpy()
                if len(supported)>1024:
                    supported=rng.choice(supported,1024,replace=False)
                if not len(supported):
                    continue
                ix=K.new_tensor(supported,dtype=torch.long)
                known,expected,blocked,observed_here=ray_truth(world,frame,focus,offset,supported)
                matched=(signal[j,:,:,1].flatten()[ix]>=.5*mass[ix]).cpu().numpy()
                samples.append(dict(ix=supported,
                    feature=features[j].reshape(-1,features.shape[-1])[ix].cpu().numpy(),
                    delta=changed[ix].cpu().numpy()/len(offsets),
                    observed=observed_here,known=known,expected=expected,blocked=blocked,matched=matched))
        base_np=(base_sum/len(offsets)).cpu().numpy().reshape(-1,3)
        target=target.reshape(-1,3)
        arrays=defaultdict(list)
        for s in samples:
            rgb=base_np[s['ix']]
            d=s['delta']
            # Exact counterfactual in linear RGB: switch this aperture ray
            # only and compare the integrated pixel to Cycles.
            gain=-(d*(2*(rgb-target[s['ix']])+d)).sum(-1)
            for field,value in dict(x=s['feature'],gain=gain,observed=s['observed'],expected=s['expected'],
                 blocked=s['blocked'],surface=s['matched'],known=s['known']).items():
                arrays[field].append(value)
        record={k:np.concatenate(v) for k,v in arrays.items()}
        if not record:
            record=dict(x=np.empty((0,RAY_FIELDS),np.float32),gain=np.empty(0,np.float32),
                        **{k:np.empty(0,bool) for k in ('observed','expected','blocked','surface','known')})
        save_npz(path,**record,near=np.full(len(record['x']),near,bool))
        save_json(path.with_suffix('.json'),dict(queries=queries,rays=len(record['x']),
                   sampled_observed_rays=int(record['observed'].sum()),
                   sampled_expected_rays=int(record['expected'].sum()),seconds=monotonic()-timing,
                   sample_source_columns=['observed_edge_distance_div16','RGB_disagreement','squared_mixture_mass'],
                   sampled_source_p10_p50_p90=np.quantile(record['x'][:,14:17],[.1,.5,.9],axis=0).tolist()
                        if len(record['x']) else [],
                   source_purity_quantiles=(np.quantile(metadata,[.1,.5,.9],axis=0).tolist() if len(match) else [])))
        print('QGATE_DATA',scene,label,len(record['x']),round(monotonic()-timing,2),flush=True)


@torch.inference_mode()
def prepare():
    net,network=initialize()
    inv=a1.data_for('A')
    cfg=OUT/'config.json'
    if not cfg.is_file():
        rng=np.random.default_rng(SEED)
        enabled=sorted(complete_optical(inv))
        roster=rng.permutation(enabled).tolist()
        groups={'heldout':roster[:24],'train':roster[24:]}
        save_json(cfg,dict(A_sha256=sha256(a1.checkpoint(a1.PAIR,'A')),
                          Query_sha256=sha256(optical_replay.QUERY),
                          scene_split=groups,seed=SEED,steps=STEPS,rays=TRAIN_RAYS,
                          geometry='frozen A 1b 30k EMA',query='registered 11-23 step-020000, frozen',
                          training='Two new ray-gate heads; isolate position and RGB changes',
                          training_stop_cycle=[1.4,2.0],target_frames=[1,30,60]))
    groups=read(cfg)['scene_split']
    for group,scenes in groups.items():
        for i,scene in enumerate(scenes):
            n=(1,30,60)[i%3]
            stop=(1.4,2.)[i%2]
            specs=[s for s in b_optical_cases(inv.b[scene]) if s['frame']==n and s['fstop']==stop]
            dest=OUT/'data'/group/scene
            if len(specs)!=2:
                raise ValueError(f'Missing paired optical cases {scene}/{n}/{stop}')
            if all((dest/(s['truth'].stem.removesuffix('-optics')+'.npz')).is_file() for s in specs):
                continue
            try:
                train_scene(inv,net,network,scene,n,specs,dest,f2_version="v1")
            except (OSError,KeyError,ValueError) as exc:
                save_json(dest/'failed.json',dict(error=str(exc)))
                print('QGATE_SKIPPED',scene,str(exc),flush=True)


class Gate(nn.Module):
    def __init__(self,dual=False):
        super().__init__()
        self.benefit=nn.Sequential(nn.Linear(GATE_FIELDS,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
        self.surface=nn.Sequential(nn.Linear(GATE_FIELDS,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1)) if dual else None

    def forward(self,x):
        # Edge distance, RGB mixing and mixture concentration are logged
        # alongside the ray features and kept outside the learned heads.
        x=torch.cat((x[...,:14],x[...,17:]),dim=-1)
        b=self.benefit(x)[...,0]
        return (b,self.surface(x)[...,0]) if self.surface is not None else (b,)


def load_bank(group):
    parts=defaultdict(list)
    for path in sorted((OUT/'data'/group).glob('*/*.npz')):
        with np.load(path) as rows:
            for k in rows:
                parts[k].append(rows[k])
    return {k:torch.from_numpy(np.concatenate(v)) for k,v in parts.items()}


def targets(bank):
    # Unobservable or nonbackground rays are negative evidence. A positive
    # recall/benefit label requires an observed GT surface and a measured gain.
    return (bank['observed'] & (bank['gain']>0),bank['observed']&bank['surface'])


def weighted_bce(logit,target):
    steps=nn.functional.binary_cross_entropy_with_logits(logit,target.float(),reduction='none')
    return (steps[target].sum()/target.sum().clamp_min(1)
            +steps[~target].sum()/(~target).sum().clamp_min(1))*.5


@torch.no_grad()
def calibrate_gate(net,valid,device):
    probs=np.column_stack([torch.cat(p).sigmoid().cpu().numpy() for p in zip(
           *(net(rows.to(device)) for rows in valid['x'].split(65536)),strict=True)])
    gain=valid['gain'].numpy()
    near=valid['near'].numpy()
    observed=valid['observed'].numpy()
    if probs.shape[1]==1:
        # A one-dimensional sweep is cheap exactly, including a high-confidence
        # tail that a percentile grid could miss.
        p=probs[:,0]
        order=np.argsort(-p,kind='stable')
        unique_ends=np.r_[np.flatnonzero(np.diff(p[order])!=0),len(p)-1]
        near_gain=np.cumsum(np.where(near[order],gain[order],0.),dtype=np.float64)[unique_ends]
        far_gain=np.cumsum(np.where(near[order],0.,gain[order]),dtype=np.float64)[unique_ends]
        observed_cumulative=np.cumsum(observed[order])[unique_ends]
        feasible=np.flatnonzero((near_gain>=0)&(far_gain>=0))
        best=feasible[np.lexsort((-unique_ends[feasible],-far_gain[feasible]))][:10]
        scored=[dict(benefit=float(p[order[unique_ends[i]]]),surface=0.,
                     accepted=int(unique_ends[i])+1,observed_used=int(observed_cumulative[i]),
                     near_gain=float(near_gain[i]),far_gain=float(far_gain[i]))
                for i in best]
        selected=scored[0] if scored else None
        points=len(unique_ends)
        passing_points=len(feasible)
    else:
        grid=np.unique(np.r_[np.linspace(0,1,21),np.quantile(probs[:,0],[.95,.98,.99,.995,.999]),1.001])
        scanned=[]
        for s in grid:
            for b in grid:
                chosen=(probs[:,0]>=b)&(probs[:,1]>=s)
                nd=float(gain[chosen&near].sum())
                fd=float(gain[chosen&~near].sum())
                scanned.append(dict(benefit=float(b),surface=float(s),accepted=int(chosen.sum()),
                    observed_used=int((chosen&observed).sum()),near_gain=nd,far_gain=fd,
                    observed_far_gain=float(gain[chosen&~near&observed].sum())))
        good=[r for r in scanned if r['near_gain']>=0 and r['far_gain']>=0 and r['accepted']>0]
        selected=max(good,key=lambda r:(r['observed_far_gain'],r['far_gain'],r['accepted']),default=None)
        scored=sorted(scanned,key=lambda r:-r['far_gain'])[:10]
        points=len(scanned)
        passing_points=len(good)
    if selected is None:
        selected=dict(benefit=1.001,surface=1.001,accepted=0,observed_used=0,near_gain=0.,far_gain=0.)

    def measured(prediction,target):
        tp=int((prediction&target).sum())
        fp=int((prediction&~target).sum())
        fn=int((~prediction&target).sum())
        return dict(tp=tp,fp=fp,fn=fn,precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1))

    kept=probs[:,0]>=selected['benefit']
    truth=targets(valid)
    classification={'benefit':measured(kept,truth[0].numpy())}
    if probs.shape[1]==2:
        surface=probs[:,1]>=selected['surface']
        classification['surface']=measured(surface,truth[1].numpy())
        classification['joint']=measured(kept&surface,(truth[0]&truth[1]).numpy())
    return dict(selected=selected,threshold_points=points,passing_points=passing_points,heldout_samples=len(gain),
                heldout_observed=int(observed.sum()),heldout_classification=classification,top_by_far=scored)


def train():
    train=load_bank('train')
    valid=load_bank('heldout')
    device=torch.device('cuda')
    start=monotonic()
    y=targets(train)
    if not all(t.any() and (~t).any() for t in y):
        raise ValueError('Training gate bank lacks a positive or negative class')
    proportions=np.quantile(train['x'][::17,14:17].numpy(),[.1,.5,.9],axis=0).tolist()
    paired_benefit=None
    for name,dual in (('N1',False),('N2',True)):
        torch.manual_seed(SEED)
        torch.cuda.reset_peak_memory_stats()
        net=Gate(dual).to(device)
        optim=torch.optim.AdamW(net.parameters(),lr=.001)
        rng=torch.Generator().manual_seed(SEED+1)
        curve=[]
        for step in range(1,STEPS+1):
            pick=torch.randint(len(y[0]),(2048,),generator=rng)
            probability=net(train['x'][pick].to(device))
            loss=[weighted_bce(p,label[pick].to(device)) for p,label in zip(probability,y)]
            total=sum(loss)
            if not torch.isfinite(total):
                raise FloatingPointError(f'{name} nonfinite at step {step}')
            optim.zero_grad(set_to_none=True)
            total.backward()
            optim.step()
            if step==1 or step%500==0:
                curves=dict(step=step,loss=[float(v.detach()) for v in loss],seconds=monotonic()-start)
                curve.append(curves)
                print('QGATE_TRAIN',name,curves,flush=True)
        if paired_benefit is None:
            paired_benefit={k:v.detach().cpu().clone() for k,v in net.benefit.state_dict().items()}
        elif max(float((v.detach().cpu()-paired_benefit[k]).abs().max())
                 for k,v in net.benefit.state_dict().items())>1e-6:
            raise ValueError('N2 changed the paired N1 benefit scorer')
        result=calibrate_gate(net,valid,device)
        result.update(curve=curve,train_samples=len(y[0]),benefit_positive=int(y[0].sum()),
                      surface_positive=int(y[1].sum()),peak_gib=torch.cuda.max_memory_reserved()/2**30,
                      training_feature_p10_p50_p90=proportions,benefit_weights_matched=True,
                      learnable_parameters=sum(p.numel() for p in net.parameters()))
        torch.save(net.state_dict(),OUT/(name+'.pt'))
        save_json(OUT/(name+'.json'),result)


def exact_n1_calibration():
    model=Gate(False).cuda()
    model.load_state_dict(torch.load(OUT/'N1.pt',weights_only=True))
    archived=read(OUT/'N1.json')
    revised=calibrate_gate(model,load_bank('heldout'),torch.device('cuda'))
    revised['previous_grid_selection']=archived['selected']
    save_json(OUT/'N1-exact.json',dict(archived,**revised))
    print('QGATE_EXACT_N1',revised['selected'],revised['threshold_points'],flush=True)


def gate_receipt(name):
    exact=OUT/(name+'-exact.json')
    return read(exact if exact.is_file() else OUT/(name+'.json'))


def load_gates():
    found={}
    for name in ('N1','N2'):
        net=Gate(name=='N2').cuda()
        net.load_state_dict(torch.load(OUT/(name+'.pt'),weights_only=True))
        found[name]=(net.eval(),gate_receipt(name)['selected'])
    return found


def choose(net,threshold,feat,valid):
    ans=valid.clone()
    if not valid.any():
        return ans
    out=net(feat[valid])
    passed=out[0].sigmoid()>=threshold['benefit']
    if len(out)==2:
        passed &= out[1].sigmoid()>=threshold['surface']
    ans[valid]=passed
    return ans


def gated_render(visible,tagged,K,focus,stop,rays,fill,world,frame,truth,mask,gates,*,
                 qualification=False,executor=None,proof=None):
    mask_t=torch.as_tensor(mask,device=K.device)
    ix=np.flatnonzero(mask)
    names=(*ARMS,'gate0','gate1') if qualification else ARMS
    sums={arm:K.new_zeros((512,512,3)) for arm in names}
    orders={name:dict(counts=np.zeros((len(EFFECTS),4),np.float64),
                      effect=np.zeros((len(EFFECTS),len(ix),3),np.float32))
            for name in ARMS if name!='F2'}
    if executor is not None and proof is None:
        args=rays.cpu().numpy()
        # Materialize the same native mesh once before sharing the read-only
        # Embree scene across workers with independent ray arrays.
        world.geometry(frame)
        proof=[executor.submit(ray_truth,world,frame,focus,offset,ix) for offset in args]
    for sl,base,old,signal,feat in trace(visible,tagged,K,focus,stop,rays,fill):
        represented=(signal[...,0]>=WEIGHT)
        # One network invocation only for rays carrying measurable Query mass.
        admitted={name:choose(net,t,feat,represented) for name,(net,t) in gates.items()}
        visible_only,original=torch.zeros_like(represented),torch.ones_like(represented)
        filtered={'F2':base,'Query':old}
        filtered.update({a:torch.where(v[...,None],old,base) for a,v in admitted.items()})
        if qualification:
            filtered.update(gate0=torch.where(visible_only[...,None],old,base),
                            gate1=torch.where(original[...,None],old,base))
        for arm,img in filtered.items():
            sums[arm]+=img.sum(0)
        if qualification:
            continue
        mass=signal[...,0][:,mask_t].cpu().numpy()
        paired=signal[...,1][:,mask_t].cpu().numpy()
        gate_masks={'Query':represented[:,mask_t].cpu().numpy(),
                    **{a:v[:,mask_t].cpu().numpy() for a,v in admitted.items()}}
        differences={a:(im-base)[:,mask_t].cpu().numpy() for a,im in filtered.items() if a!='F2'}
        for j,offs in enumerate(rays[sl].cpu().numpy()):
            known,expect,blocked,seen=(proof[sl.start+j].result() if proof is not None
                                      else ray_truth(world,frame,focus,offs,ix))
            for name,v in orders.items():
                use=gate_masks[name][j]
                delta=differences[name][j]
                flags=np.asarray([use,use&seen,expect&~use,seen&~use,expect&~seen,
                                  use&((mass[j]-paired[j])>=WEIGHT),use&(paired[j]>=WEIGHT),blocked&use])
                v['counts'][:,0]+=flags.sum(1)
                v['counts'][:,1]+=flags@(mass[j]*use)
                v['counts'][:,2]+=flags@known
                v['counts'][:,3]+=flags@seen
                v['effect']+=flags[...,None]*delta[None]
    linear={k:(v/len(rays)).cpu().numpy() for k,v in sums.items()}
    rgb={k:display(v) for k,v in linear.items()}
    if qualification:
        return rgb,{k:float(np.max(np.abs(linear[k]-linear[v]))) for k,v in (('gate0','F2'),('gate1','Query'))},None
    stats={}
    for arm,state in orders.items():
        dlinear=linear[arm][mask]-linear['F2'][mask]
        ddisplay=rgb[arm][mask]-rgb['F2'][mask]
        transfer=np.divide(ddisplay,dlinear,out=np.zeros_like(dlinear),where=np.abs(dlinear)>1e-8)
        coefficient=(rgb[arm][mask]+rgb['F2'][mask]-2*truth[mask])*transfer/len(rays)
        effect=(state['effect']*coefficient).sum((1,2),dtype=np.float64)
        stats[arm]={name:dict(rays=int(row[0]),effective_alpha=float(row[1]),known=int(row[2]),
                             observed=int(row[3]),query_minus_f2_sse=float(val))
                     for name,row,val in zip(EFFECTS,state['counts'],effect,strict=True)}
    return rgb,stats,proof


@torch.inference_mode()
def evaluate(*,smoke=False,qualify_full=False,shard=0,shards=1):
    net,network=initialize(7 if shards>1 else 12)
    gates={} if smoke else ({name:(Gate(name=='N2').cuda().eval(),dict(benefit=1.001,surface=1.001))
                              for name in ('N1','N2')} if qualify_full else load_gates())
    previous=None
    executor=ThreadPoolExecutor(max_workers=4 if shards>1 else 8) if not smoke else None
    for job in metrics.jobs():
        cohort,scene,frame,unit,entry,_=job
        if unit is None or ((smoke or qualify_full) and ('-005-' not in scene or frame!=30)):
            continue
        if int(scene.split('-')[1])%shards != shard:
            continue
        dest=OUT/('smoke' if smoke else 'qualification-full' if qualify_full else EVALUATION)/scene/f'f{frame:03d}'
        if dest.with_suffix('.json').is_file():
            continue
        start=monotonic()
        torch.cuda.reset_peak_memory_stats()
        if scene!=previous:
            views,sources,world=scene_inputs(unit)
            previous=scene
        item,obs,k,ref,_,_,cases,skips=metrics.area_data(job,a1.PAIR)
        gt_ref=reference_labels(unit,frame)
        peel=peeled_truth(unit,scene,frame)
        geom=net(adapted(obs,item,'R5',a1.ABLATION),protect_residual=True,render_heads=False)
        rows=[]
        images={}
        paired_truth={}
        for arm in (('A',) if smoke else ('A','GT')):
            requested=[]
            for case,subject,truth,mask,region,gt in cases:
                if smoke and (case['focus_index']!=1 or case['fstop']!=1.4):
                    continue
                own=p2_focus(geom['depth1'][0].cpu().numpy(),subject) if arm=='A' else gt
                for mode,focus in (('G',gt),('P',own)):
                    if not smoke or mode=='P':
                        requested.append((focus,case['fstop']))
            K,vis,hidden,depth=inputs(network,geom,obs,frame,gt_ref,peel,sources,views,
                                       requested,actual_gt=arm=='GT')
            for case,subject,truth,mask,region,gt in cases:
                stop=case['fstop']
                if smoke and (case['focus_index']!=1 or stop!=1.4):
                    continue
                if not mask.any():
                    skips.append(dict(case=case['id'],reason='empty score support'))
                    continue
                own=gt if arm=='GT' else p2_focus(depth.cpu().numpy(),subject)
                if stop==1.4 and region=='far_recoverable':
                    checked_truth,checked_masks=cached_case(scene,frame,case['id'])
                    if not np.array_equal(mask,checked_masks['far_recoverable']) or not np.array_equal(truth,checked_truth):
                        raise ValueError(f'Diagnostic and DA3 evaluation support mismatch {scene}/{case["id"]}')
                results={}
                for mode,focus in (('P',own),('G',gt)):
                    if smoke and mode!='P':
                        continue
                    if focus in results:
                        rgb,stats,queries,quality=results[focus]
                    else:
                        rays=aperture_disk(64,.05/(2*stop),device=K.device,dtype=K.dtype)
                        fill=f2_for(unit,entry,frame,obs,focus,rays, version="v1")
                        layer,match,info,queries=hidden(focus,stop)
                        tagged=tags(vis,layer,match,info) if layer is not None else None
                        audit_key=(case['id'],focus)
                        rgb,stats,proof=gated_render(vis,tagged,K,focus,stop,rays,fill,world,frame,truth,mask,gates,
                                                     qualification=smoke,executor=executor,
                                                     proof=paired_truth.get(audit_key))
                        if focus==gt and proof is not None:
                            paired_truth[audit_key]=proof
                        quality=dict(surfels=len(match),matched=int(match.sum()),
                                     quantile_columns=['distance_to_observed_edge_div16','source_rgb_disagreement',
                                                       'sum_squared_mixture_weights','GT_mixture'],
                                     p10_p50_p90=np.quantile(info,[.1,.5,.9],axis=0).tolist() if len(info) else [])
                        if smoke:
                            if any(v!=0 for v in stats.values()):
                                raise ValueError(f'Forced gate mismatch {stats}')
                            for name,cloud in (('F2',None),('Query',layer)):
                                baseline=render(vis,cloud,K,focus,rays,fill)[0]
                                delta=float(np.max(np.abs(baseline-rgb[name])))
                                stats['ordinary_'+name]=delta
                                if delta>2e-6:
                                    raise ValueError(f'Ordinary RGB raster mismatch {name}: {delta}')
                            rgb={a:rgb[a] for a in ('F2','Query')}
                        if arm=='GT' and stop==1.4 and region=='far_recoverable':
                            if mode=='G' or focus==gt:
                                source=diagnostic.OUT/'frames'/scene/f'f{frame:03d}.npz'
                                with np.load(source) as old:
                                    rgb['Peeled']=old['Peeled']
                                    for name in ('F2','Query'):
                                        if not np.array_equal(rgb[name],old[name]):
                                            delta=float(np.max(np.abs(rgb[name]-old[name])))
                                            if delta>2e-6:
                                                raise ValueError(f'Fixed-GT replay RGB mismatch {scene}/{frame}/{name}: {delta}')
                        elif arm=='GT':
                            peeled,_=oracle_hidden(peel,gt_ref,depth,K,focus,stop)
                            rgb['Peeled']=render(vis,peeled,K,focus,rays,fill)[0]
                        results[focus]=(rgb,stats,queries,quality)
                    rows.append(dict(geometry=arm,mode=mode,focus_m=focus,gt_focus=gt,case=case['id'],
                                     stop=stop,region=region,queries=queries,sources=quality,
                                     total_rays=int(mask.sum())*64,scores={a:metrics.region_sse(im,truth,mask) for a,im in rgb.items()},
                                     ray_groups=stats))
                    if not smoke and arm=='A' and mode=='P' and stop==1.4 and region=='far_recoverable' and frame==30:
                        images=dict(rgb,truth=truth,mask=mask)
            del vis,hidden
        torch.cuda.synchronize()
        save_json(dest.with_suffix('.json'),dict(scene=scene,frame=frame,rows=rows,skips=skips,
                  seconds=monotonic()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
        if images:
            save_npz(dest.with_suffix('.npz'),**images)
        print('QGATE_SMOKE' if smoke else 'QGATE_EVAL',scene,frame,len(rows),round(monotonic()-start,2),
              round(torch.cuda.max_memory_reserved()/2**30,2),flush=True)
    if executor is not None:
        executor.shutdown()


def evaluate_parallel():
    state=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                                  text=True)
    free_mib=int(state.splitlines()[0].strip())
    workers=min(3,max(1,(free_mib-2500)//7168))
    print('QGATE_EVAL_SCHEDULE',free_mib,workers,flush=True)
    if workers==1:
        evaluate()
        return
    jobs=[subprocess.Popen([sys.executable,'-u',__file__,'evaluate-shard','--shard',str(i),'--shards',str(workers)])
          for i in range(workers)]
    failures=[i for i,job in enumerate(jobs) if job.wait()!=0]
    if failures:
        raise RuntimeError(f'Query evaluation worker failed: {failures}')


def summarized(rows):
    by_cell=defaultdict(list)
    for scene,frame,row in rows:
        key=f'{row["geometry"]} f/{row["stop"]:g} {row["mode"]} {row["region"]}'
        by_cell[key].append((scene,frame,row))
    tables={}
    for key,group in by_cell.items():
        kinds={arm for _,_,r in group for arm in r['scores']}
        scores={arm:{(s,str(f)+r['case']):r['scores'][arm]
                 for s,f,r in group if arm in r['scores']} for arm in kinds}
        base=scores['F2']
        full={}
        for arm,values in scores.items():
            per_scene=defaultdict(list)
            for (s,_),r in values.items():
                per_scene[s].append(r)
            full[arm]=dict(pooled=pool(values.values()),paired=contrast(values,base),
                           scenes={s:pool(v) for s,v in per_scene.items()})
        usage={}
        for arm in ARMS[1:]:
            groups=defaultdict(lambda:defaultdict(float))
            for _,_,r in group:
                for name,sub in r['ray_groups'][arm].items():
                    for k,v in sub.items():
                        groups[name][k]+=v
            total=sum(r['total_rays'] for _,_,r in group)
            observable=groups['observed_used']['rays']+groups['missing_observed']['rays']
            usage[arm]=dict(ray_groups=groups,used_fraction=groups['used']['rays']/total,
                observable_used_fraction=groups['observed_used']['rays']/total,
                observable_recall=groups['observed_used']['rays']/max(observable,1),
                unobservable_fraction_within_hidden=groups['unobservable_expected']['rays']/
                    max(observable+groups['unobservable_expected']['rays'],1),
                total_rays=total,net_sse_change=full[arm]['pooled']['sse']-full['F2']['pooled']['sse'])
        tables[key]=dict(arms=full,usage=usage)
    return tables


def panels(tables):
    cell=tables['A f/1.4 P far_recoverable']['arms']
    diff={k:v['psnr']-cell['F2']['scenes'][k]['psnr'] for k,v in cell['Query']['scenes'].items()}
    ordered=sorted(diff,key=diff.get)
    reference=next(s for s in diff if '-005-' in s)
    scene_ids=list(dict.fromkeys((ordered[0],ordered[-1],reference)))
    if len(scene_ids)<3:
        scene_ids.append(next(s for s in ordered if s not in scene_ids))
    observations={
        '000':'旧 Query 在岩石下缘的误差带更宽，N2 的边缘和误差图接近 F2。',
        '008':'旧 Query 降低船下装饰物和右侧竖边的误差，N2 在这两处接近 F2。',
        '005':'三种渲染都保留红色横块下缘的亮误差带，N2 与 F2 的差异很小。',
    }
    found=[]
    for scene in scene_ids:
        path=OUT/EVALUATION/scene/'f030.npz'
        if not path.is_file():
            continue
        with np.load(path) as a:
            q_err=np.square(a['Query']-a['truth']).sum(-1)
            f_err=np.square(a['F2']-a['truth']).sum(-1)
            local=q_err-f_err
            delta=np.maximum(-local if diff[scene]>0 else local,0.)
            domain=np.repeat(np.sqrt(delta[...,None]/3),3,axis=-1)
            crop=largest_error_crop(domain,np.zeros_like(domain),a['mask'])
            order=('truth','F2','Query','N2')
            panel=OUT/'panels'/f'dev{scene.split("-")[1]}-f030-far.png'
            rows=[('远焦成片',[rgb_image(a[k]).crop(crop) for k in order]),
                  ('RGB 误差 0–0.25',[image_scalar(np.abs(a[k]-a['truth']).mean(-1),.25,
                                             cv2.COLORMAP_INFERNO).crop(crop) for k in order])]
            captions=('Cycles',*(f'{name}  {pool([metrics.region_sse(a[key],a["truth"],a["mask"])])["psnr"]:.2f} dB'
                       for key,name in (('F2','F2'),('Query','旧 Query'),('N2','N2'))))
            draw_grid(panel,scene,captions,rows)
            found.append(dict(path=str(panel.relative_to(OUT)),scene=scene,
                 query_minus_f2_scene_db=diff[scene],observation=observations.get(scene.split('-')[1])))
    return found


def reference_parity(receipts):
    maximum=0.
    cases=0
    for r in receipts:
        anchor=read(a1.PAIR/'evaluation/A'/r['scene']/f"f{r['frame']:03d}"/'report.json')
        old={(item['case'],item['focus_mode']):item for item in anchor['rows']}
        for current in r['rows']:
            if current['geometry']!='A':
                continue
            archived=old[current['case'],current['mode']]
            row=current['scores']['F2']
            if row['pixels']!=archived['pixels'] or current['focus_m']!=archived['focus_m']:
                raise ValueError(f'Frozen-A F2 support or focus changed in {r["scene"]}/{current["case"]}')
            if row['pixels']:
                maximum=max(maximum,abs(pool([row])['psnr']-archived['psnr']))
                cases+=1
    if maximum>1e-5:
        raise ValueError(f'Frozen-A F2 error {maximum} dB')
    return dict(scored_cases=cases,max_psnr_delta_db=maximum)


def report():
    receipts_paths=sorted((OUT/EVALUATION).glob('*/f*.json'))
    receipts=[read(p) for p in receipts_paths]
    if len(receipts)!=45:
        raise ValueError(f'Expected 45 developed frames, got {len(receipts)}')
    rows=[(r['scene'],r['frame'],item) for r in receipts for item in r['rows']]
    gt_pairs=defaultdict(dict)
    for scene,frame,row in rows:
        if row['geometry']=='GT':
            gt_pairs[scene,frame,row['case']][row['mode']]=(row['focus_m'],row['scores'])
    if any(pair.get('P')!=pair.get('G') for pair in gt_pairs.values()):
        raise ValueError('True-visible-geometry P and G must share focus and scores')
    tables=summarized(rows)
    figures=panels(tables)
    paired={a:{s:{k:row['arms'][a]['scenes'][s]['psnr']-row['arms']['F2']['scenes'][s]['psnr']
                      for k,row in tables.items() if a in row['arms'] and s in row['arms'][a]['scenes']}
                   for s in {r['scene'] for r in receipts}} for a in ARMS[1:]}
    n1={}
    for key,row in tables.items():
        if not key.startswith('A '):
            continue
        margin=row['arms']['N1']['pooled']['psnr']-row['arms']['F2']['pooled']['psnr']
        n1[key]=margin
    primary={key:tables[key] for key in ('A f/1.4 P near_in_focus','A f/1.4 P far_recoverable')}
    far=primary['A f/1.4 P far_recoverable']
    n1_pass=all(n1[key]>=-1e-8 for key in primary) and far['usage']['N1']['used_fraction']>0
    n2_observed=far['usage']['N2']['ray_groups']['observed_used']
    n2_gain=n2_observed['query_minus_f2_sse']<0 and n2_observed['rays']>0
    qualification=next((OUT/'smoke').glob('*/f*.json'))
    config=read(OUT/'config.json')
    sample_paths=list((OUT/'data').glob('*/*/*.json'))
    samples=[read(p) for p in sample_paths]
    clock_file=OUT/'evaluation-exact.pid'
    eval_wall=max(p.stat().st_mtime for p in receipts_paths)-clock_file.stat().st_mtime if clock_file.exists() else None
    prepare_wall=max(p.stat().st_mtime for p in sample_paths)-(OUT/'config.json').stat().st_mtime
    result=dict(config=config,qualification=read(qualification),gates={a:gate_receipt(a) for a in ('N1','N2')},
                tables=tables,per_scene_deltas_db=paired,N1_pooled_change=n1,panels=figures,
                frozen_A_F2_parity=reference_parity(receipts),fixed_GT_far_archived_cases=45,GT_shared_P_G_cases=len(gt_pairs),
                GT_focus_note='True geometry P/G use the same reference target depth. dev014 f060 was resumed after fixing duplicate focus lookup.',
                integration='A remains the visible geometry. N1 is non-inferior on A with low usage; N2 is judged on observed far-focus rays.',
                fixed_GT_far_max_allowed_RGB_abs_delta=2e-6,
                N1_no_harm_primary_and_nonzero_use=n1_pass,
                N1_noninferior_all_A_cells=all(v>=-1e-8 for v in n1.values()) and n1_pass,
                N2_observed_ray_gain=n2_gain,
                evaluated_frames=len(receipts),training_data_statistics=dict(
                    cases=len([x for x in samples if 'rays' in x]),failed=[x['error'] for x in samples if 'error' in x],
                    seconds=sum(x.get('seconds',0.) for x in samples)),skips=[s for r in receipts for s in r['skips']],
                runtime=dict(evaluation_worker_seconds=sum(r['seconds'] for r in receipts),
                             evaluation_wall_seconds_including_calibration=eval_wall,
                             label_preparation_wall_seconds=prepare_wall,
                             max_peak_gib_per_worker=max(r['peak_reserved_gib'] for r in receipts)),
                GT_far_anchors=dict(F2=32.51,Query=31.97,Peeled=35.18),
                gate_unit='aperture ray, over the original Query composition; N2 uses the audit source-point labels and at least half of ray-contributed weight',
                recall='The positive label requires visibility of the actual target surface in at least one of the 12 non-target observations in the 13-frame input. Inference uses observations only. Unobservable ray usage is audited by GT.',
                training_loss='Class-balanced BCE, N1/N2 identical on benefit; N2 adds independent same-surface BCE. Rendered Query and geometry weights frozen.',
                purity_measurement='Source edge distance, RGB disagreement, GT foreground mixing and Query mixture weights are logged only. None enters the gate input or an auxiliary loss.',
                matching='Existing peeled-object and transformed source-depth test (within 5%, majority Query source weight)',
                calibration_scope='Scene-disjoint B training split. Linear one-ray SSE gain on held-out Cycles pixels with K16, no development threshold tuning.')
    save_json(OUT/'summary.json',result)
    save_json(RECORD,result)
    lines=['# 怎么读','',
           'A 和 GT 分别指冻结 DA3 A 与真值中心可见几何。P 用各自深度对焦，G 用真值焦距。',
           'F2 是只用可见层的底图。N1 学习替换收益；N2 同时检查表面对应。使用率分母为评分区的 K64 光线。',
           '合并 PSNR 用 SSE/(3×像素数)。括号内依次是相对 F2 的逐场景中位和变好/变差场景数。',
           '', '| 几何 / 光圈 / 对焦 / 区域 | F2 dB | 旧 Query dB | N1 dB | N2 dB | 真值剥离 dB | N1/N2 使用率 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for key,v in sorted(tables.items()):
        cells=[]
        for a in (*ARMS,'Peeled'):
            x=v['arms'].get(a)
            if not x:
                cells.append('—')
                continue
            q=x['paired']
            cells.append(f'{x["pooled"]["psnr"]:.3f} ({q["median_db"]:+.3f}, {q["positive"]}/{q["negative"]})')
        lines.append(f'| {key} | '+' | '.join(cells)+
                     f' | {v["usage"]["N1"]["used_fraction"]:.2%}/{v["usage"]["N2"]["used_fraction"]:.2%} |')
    lines+=['','## 主口径判读','',
            f'- N1 在 f/1.4 P 的近焦不退化、远焦不退化且有使用量三项联合检查中{"通过" if n1_pass else "未通过"}。',
            f'- N2 远焦有观测光线使用 {int(n2_observed["rays"]):,} 条，Query − F2 的 SSE 为 {n2_observed["query_minus_f2_sse"]:+.4f}。',
            '', '## 面板','',
            *[f'- {v["observation"] or ""} 旧 Query − F2 为 {v["query_minus_f2_scene_db"]:+.3f} dB。 [{v["scene"]}]({v["path"]})'
              for v in figures]]
    (OUT/'汇总.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('smoke','qualify-eval','prepare','train','exact-n1','evaluate','evaluate-shard','report'))
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--shards',type=int,default=1)
    args=parser.parse_args()
    cmd={'smoke':lambda:evaluate(smoke=True),'qualify-eval':lambda:evaluate(qualify_full=True),'prepare':prepare,'train':train,'exact-n1':exact_n1_calibration,'evaluate':evaluate_parallel,
         'evaluate-shard':lambda:evaluate(shard=args.shard,shards=args.shards),'report':report}
    cmd[args.action]()
