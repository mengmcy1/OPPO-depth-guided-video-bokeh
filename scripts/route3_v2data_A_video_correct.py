"""Read-only correction of the continuous evaluation: native SHARP, GT depth, and protection."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

import route3_v2data_A_video as video
from route3_v2data_A_video_report import quantiles
from route3_v2data_A_modules import A_SHA,FROZEN
from route3_v2data_A_video import (PREVIOUS,FRAMES,plan,array,read,temporal_truth,reference,rod_band,
    cameras,observed_rgb,display,save_json,save_npz,ROOT,gpu_setup,render,p2_focus,region_sse,pool,
    GaussianScene,aperture_disk,observed_background,STAGE1,load_net,PAIR,sha256)
from route3_v2data_module2_labels import align,classify,PROTOCOL
from route3_v2data_hidden_color_sources import SceneEvidence,substitute_variants
from route3_v2data_optics import hidden_parents
from route3_ovg_1b_optical_data import place
from route3_v2data_E0_rerender import make_visible
from src.ovg_net import residual_attenuation

OLD=video.OUT
OUT=ROOT/'outputs/route3-v2data-A-video-correction-2026-12-08'
ARMS=('SHARP-P','SHARP-aligned','g','g-tear','g-S2','g-tear-S2','h')
RECORD=ROOT/'03_实验记录/records/route3-v2data-A-video-correction-2026-12-08.json'


def prepare_scene(name):
    cv2.setNumThreads(1)
    unit=video.unit_for(name); evidence=SceneEvidence(unit,name)
    world=evidence.world
    start=time.monotonic()
    for frame in FRAMES:
        dest=OUT/'geometry-reference'/name/f'f{frame:03d}.npz'
        if dest.is_file() and dest.with_suffix('.json').is_file():continue
        t=temporal_truth(name,frame)
        ref=dict(gt=t['z'],valid=t['valid'],object_id=t['oid'],foreground=world.fg)
        gt=dict(depth_axial_m=t['z'],object_id=t['oid'],center_visible=t['valid'],
                K=world.K,camera_c2w=world.cameras[frame-1])
        alignment=align(world,frame,gt)
        status,counts=classify(world,frame,gt)
        focus=plan()['scenes'][name]['trajectory'][str(frame)]['tracking']
        rays,_=world.aperture(frame,16,1.4,focus,track=True)
        raw=dict(rays,depth=rays['depth_axial_m'],ids=rays['object_id'])
        spec=dict(tiers='B',unit=unit,frame=frame,focus=focus,fstop=1.4,label=None)
        p=hidden_parents(spec,raw,ref)
        fields=dict(tear=status)
        counts0=dict(parents=0,qualified=0)
        if p is not None and len(p['depth']):
            case=dict(id=f'f{frame:03d}-tracking-N1.4',focus_m=focus,fstop=1.4,focus_index=1)
            # The frozen colour rule accepts precomputed parents and exact
            # K16 rays, so arbitrary target frames require no new definition.
            parents,variants,_,_,_,_=substitute_variants(evidence,unit,name,frame,case,parents=p,rays=raw)
            color,keep=variants['S2@0.90']
            fields.update(uv=parents['uv'],depth=parents['depth'],colors_linear=color,recoverable=keep)
            counts0=dict(parents=len(keep),qualified=int(keep.sum()))
        save_npz(dest,**fields)
        save_json(dest.with_suffix('.json'),dict(frame=frame,focus_m=focus,
                    alignment=alignment,tear_counts=counts,witness=counts0))
        print('A_VIDEO_CORRECT_LABEL',name,frame,counts0,flush=True)
    return dict(scene=name,seconds=time.monotonic()-start)


def prepare():
    begin=time.monotonic()
    with ProcessPoolExecutor(max_workers=3) as p:
        rows=list(p.map(prepare_scene,plan()['scenes']))
    save_json(OUT/'geometry-receipt.json',dict(frames=33,scenes=rows,seconds=time.monotonic()-begin,
      labels=PROTOCOL,S2='exact previous substitute_variants, 16 pupil rays and 4x4 witness coverage >=0.90, median linear RGB, absent witness uses F2 fallback'))


def inputs_for(unit,frame):
    import route3_ovg_data as ovg
    from route3_v2data_prior_ablation import DA3_SLOT
    K,poses=cameras(unit)
    da=array(PREVIOUS/'da3'/unit.name/f'f{frame:03d}.npz')
    rows=[]
    for f,z,q in zip(da['frames'],da['depth'],da['confidence']):
        d=np.zeros((3,512,512),np.float32);c=np.zeros_like(d)
        d[DA3_SLOT]=z;c[DA3_SLOT]=q
        rows.append(dict(rgb=observed_rgb(unit,int(f)),K=K,pose=poses[int(f)-1],depth=d,confidence=c))
    record=ovg.input_record(rows[0],rows[1:])
    return {k:torch.from_numpy(np.ascontiguousarray(v[None])).cuda() for k,v in record.items()}


def distribution(x):
    x=np.asarray(x)
    if not x.size:return dict(n=0,p10=None,p50=None,p90=None,abs_p50=None,abs_p95=None)
    if not np.isfinite(x).all():raise ValueError('Nonfinite diagnostic')
    return dict(n=len(x),p10=float(np.quantile(x,.1)),p50=float(np.median(x)),p90=float(np.quantile(x,.9)),
                abs_p50=float(np.median(abs(x))),abs_p95=float(np.quantile(abs(x),.95)))


@torch.inference_mode()
def protection():
    gpu_setup(dict(training=dict(max_process_gpu_gib=6)))
    name=next(n for n in plan()['scenes'] if '-010-' in n); unit=video.unit_for(name)
    model=load_net(PAIR,'A').requires_grad_(False)
    if sha256(FROZEN)!=A_SHA:raise ValueError('A checkpoint differs')
    with np.load(unit/'labels/scene-geometry.npz') as a:
        ids={str(n):int(i) for n,i in zip(a['object_names'],a['object_ids'])}
    rows=[]; joined=defaultdict(lambda:defaultdict(list))
    for frame in FRAMES:
        t=temporal_truth(name,frame)
        x=inputs_for(unit,frame)
        p=model(x,protect_residual=True,render_heads=False,return_depth_candidates=True)
        u=model(x,protect_residual=False,render_heads=False,return_depth_candidates=True)
        z=p['depth1'][0].cpu().numpy()
        old=array(PREVIOUS/'predictions'/name/f'f{frame:03d}.npz')['A']
        diff=float(np.max(abs(z-old)))
        if diff>1e-4:raise ValueError('Protected depth replay differs')
        conf=x['prior_conf'][0,1].cpu().numpy()
        zd=x['prior_depth'][0,1].cpu().numpy()
        valid=(conf>0)&(zd>0)&np.isfinite(zd)&t['valid']
        atten=residual_attenuation(x['prior_depth'],x['prior_conf'])[0].cpu().numpy()
        rho=p['inverse1'][0].cpu().numpy(); no=u['inverse1'][0].cpu().numpy()
        drho=np.divide(1.,zd,out=np.zeros_like(zd),where=valid)
        gt=np.divide(1.,t['z'],out=np.zeros_like(t['z']),where=t['valid']&(t['z']>0))
        delta=rho-drho; ndelta=no-drho
        expected=p['depth_candidates']['fused']+torch.as_tensor(atten,device='cuda')[None]*(u['inverse1']-p['depth_candidates']['fused'])
        if not torch.allclose(expected,p['inverse1'],atol=1e-6,rtol=1e-6):raise ValueError('Unexpected residual path')
        groups={}
        for group,identity in [('wall/valid',ids['background_wall']),('floor/valid',ids['background_floor'])]:
            m=valid&t['subject'][1]&(t['oid']==identity)
            fields=dict(confidence=conf[m],attenuation=atten[m],protected_delta=delta[m],unprotected_delta=ndelta[m],
                        DA3_inverse_error=drho[m]-gt[m],A_inverse_error=rho[m]-gt[m],unprotected_inverse_error=no[m]-gt[m])
            for k,v in fields.items():joined[group][k].append(v)
            groups[group]=group_stats(fields)
        wall=t['valid']&t['subject'][1]&(t['oid']==ids['background_wall'])
        near=t['valid']&(t['z']<1.5)&(t['z']>0)
        films=array(OLD/'films'/name/f'f{frame:03d}.npz');gtimage=films['GT_tracking']
        scores={arm:{reg:region_sse(films[arm],gtimage,m) for reg,m in [('subject_wall',wall),('near_objects',near)]} for arm in ('b','d')}
        rows.append(dict(frame=frame,center_replay_m=diff,groups=groups,psnr=scores))
        save_npz(OUT/'protection-arrays'/f'f{frame:03d}.npz',A=z,no_protection=u['depth1'][0].cpu().numpy(),
                 conf=conf,attenuation=atten)
        print('A_VIDEO_PROTECT',frame,flush=True)
    pooled={g:group_stats({k:np.concatenate(v) for k,v in fields.items()}) for g,fields in joined.items()}
    save_json(OUT/'protection.json',dict(scene=name,rows=rows,pooled=pooled,score_region_definition='GT wall within P2 subject; all valid GT axial depth <1.5 m. Scores from original b/d. Signed deltas and errors in inverse meters.'))


def group_stats(fields):
    a=fields['attenuation']; prev=fields['DA3_inverse_error']; new=fields['unprotected_inverse_error']; old=fields['A_inverse_error']
    n=len(a)
    return dict(pixels=n,**{k:distribution(v) for k,v in fields.items()},
            confidence_ge_06=float((fields['confidence']>=.6).mean()) if n else None,
            attenuation_fractions={str(t):float(np.isclose(a,t,atol=1e-6).mean()) if n else None for t in (.05,.2,1.)},
            protected_better_fraction=float((abs(old)<abs(prev)).mean()) if n else None,
            unprotected_better_fraction=float((abs(new)<abs(prev)).mean()) if n else None,
            unprotected_better_than_protected=float((abs(new)<abs(old)).mean()) if n else None)


@torch.inference_mode()
def films():
    dependency=ROOT.parent/'route3-bokehme-attribution-20261201/logs/bokehme-dependencies'
    sys.path.insert(0,str(dependency));os.environ.setdefault('CUDA_HOME','/usr/local/cuda-12.8')
    os.environ['PATH']=os.environ['CUDA_HOME']+'/bin:'+os.environ.get('PATH','')
    from route3_v2data_bokehme_cards import adapter,bokeh
    gpu_setup(dict(training=dict(max_process_gpu_gib=15)))
    model=adapter();start=time.monotonic()
    for name,spec in plan()['scenes'].items():
        unit=Path(spec['unit']);K,poses=cameras(unit);k=torch.as_tensor(K,device='cuda')
        offsets=aperture_disk(64,.05/2.8,device='cuda',dtype=k.dtype)
        for frame in FRAMES:
            target=OUT/'films'/name/f'f{frame:03d}.npz'
            if target.is_file() and target.with_suffix('.json').is_file():continue
            t=temporal_truth(name,frame)
            old=array(PREVIOUS/'predictions'/name/f'f{frame:03d}.npz')
            gt=spec['trajectory'][str(frame)]['tracking']
            sharp_focus=p2_focus(old['SHARP'],t['subject'][1]&old['SHARP_valid'])
            if sharp_focus is None:raise ValueError('No SHARP subject depth')
            scale=gt/sharp_focus
            cloud=GaussianScene(**torch.load(PREVIOUS/'sharp-clouds'/name/f'f{frame:03d}/cloud.pt',map_location='cuda',weights_only=True))
            aligned=replace(cloud,means=cloud.means*scale,scales=cloud.scales*scale)
            rgb=observed_rgb(unit,frame)
            x=dict(rgb=torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1)[None])).cuda(),K=k[None])
            storage=STAGE1/'development-F2' if frame==30 else OLD/'F2'
            def fill(f):return observed_background(dict(tiers='B',unit=unit,frame=frame,f2_root=storage),x,f,offsets, version="v1")
            ptruth=reference(name,frame,'tracking')
            gt_fill=fill(gt)
            images={'SHARP-P':render(cloud,None,k,sharp_focus,offsets,fill(sharp_focus))[0],
                    'SHARP-aligned':render(aligned,None,k,gt,offsets,gt_fill)[0]}
            del cloud,aligned
            # Match the registered static GT_F2/BokehMe convention: invalid
            # center depths at 10 km; explicitly report their number.
            z=np.where(t['valid']&np.isfinite(t['z'])&(t['z']>0),t['z'],1e4).astype(np.float32)
            zt=k.new_tensor(z); color=k.new_tensor(rgb)
            label=array(OUT/'geometry-reference'/name/f'f{frame:03d}.npz')
            meta=read(OUT/'geometry-reference'/name/f'f{frame:03d}.json')
            if meta['focus_m']!=gt:raise ValueError('Witness focus metadata mismatch')
            fg=array(unit/'labels/scene-geometry.npz')['foreground_object_ids']
            native=dict(gt=t['z'],valid=t['valid'],object_id=t['oid'],foreground=fg)
            placement={}
            for arm,field in [('g',None),('g-tear',label['tear']!=0)]:
                visible,maximum=make_visible(color,zt,k,field)
                images[arm]=render(visible,None,k,gt,offsets,gt_fill)[0]
                if 'uv' in label and label['recoverable'].any():
                    parents={key:label[key] for key in ('uv','depth','colors_linear','recoverable')}
                    hidden,audit=place(parents,native['gt'],native['valid']&~np.isin(native['object_id'],native['foreground']),zt,k,512,order_depth=maximum)
                    placement[arm]=audit
                    images[arm+'-S2']=render(visible,hidden,k,gt,offsets,gt_fill)[0] if hidden is not None else images[arm]
                else:
                    images[arm+'-S2']=images[arm]
                    placement[arm]=dict(eligible=0,placed=0)
                del visible
            images['h']=bokeh(model,display(rgb),z,K,gt,1.4)
            sup=array(OLD/'supports'/name/f'f{frame:03d}.npz')
            scores={a:{reg:region_sse(im,ptruth,m) for reg,m in [('full',sup['full']),('far',sup['tracking'])]} for a,im in images.items()}
            save_npz(target,**images)
            save_json(target.with_suffix('.json'),dict(scene=name,frame=frame,gt_focus=gt,SHARP_focus=sharp_focus,
                    SHARP_subject_ratio=sharp_focus/gt,SHARP_subject_pixels=int((t['subject'][1]&old['SHARP_valid']).sum()),
                    GT_subject_pixels=int(t['subject'][1].sum()),aligned_scale=scale,invalid_gt_pixels=int((z==1e4).sum()),
                    witness=meta['witness'],placement=placement,scores=scores))
            print('A_VIDEO_CORRECT_FILM',name,frame,flush=True)
            torch.cuda.empty_cache()
    save_json(OUT/'films-receipt.json',dict(frames=33,arms=list(ARMS),seconds=time.monotonic()-start))


if __name__=='__main__':
    {'prepare':prepare,'protection':protection,'films':films}[sys.argv[1]]()
