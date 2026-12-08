"""Only missing continuous observed-input F2 caches, using the registered A-color recipe."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import cv2

from route3_v2data_A_video_plan import OUT, PREVIOUS, FRAMES
from route3_v2data_B_inputs import cameras, observed_rgb, observation, to_srgb8, calculate_depths
from route3_v2data_B_f2 import build_frame
from route3_ovg_subpixel import ROOT, save_json, save_npz
from route3_v2data_A_temporal import windows


def plan():
    return json.loads((OUT/'plan.json').read_text())


def prior_path(unit,frame):
    return OUT/'F2-priors'/unit.name/f'f{frame:03d}.npz'


def priors(*,profile=False):
    from route3_depthsplat_depth import network
    from route3_ovg_r2_priors import MODEL, support_map
    from route3_ovg_1c import fit
    from route3_v2data_G_priors import sharp_prior
    from route3_v2data_ffgs import sharp_model
    from route3_v2data_stage3a import gpu_setup
    gpu_setup(dict(training=dict(max_process_gpu_gib=22)))
    start=time.monotonic()
    net,_=network(ROOT.parent/'depthsplat-r13-20261117',ROOT.parent/'dinov2-depthsplat-r13',ROOT/'models/DepthSplat'/MODEL)
    net=net.cuda().eval()
    # DepthSplat five-view windows are exact cached inputs; repeated sets
    # across the nearby target windows share one computation.
    from route3_ovg_r2_priors import stack_depth
    for name, spec in plan()['scenes'].items():
        unit=Path(spec['unit'])
        K,poses=cameras(unit)
        photos={}
        cache={}
        for frame in FRAMES:
            if frame==30 or (unit/'observations/priors'/f'f{frame:03d}.npz').is_file():
                continue
            dest=prior_path(unit,frame)
            if dest.is_file(): continue
            began=time.monotonic()
            ids,_=windows(frame)
            for f in ids:
                if f not in photos: photos[f]=to_srgb8(observed_rgb(unit,f))
            mat=np.repeat(K[None],len(ids),axis=0); pose=poses[np.asarray(ids)-1]
            depths=[]
            for i,f in enumerate(ids):
                low=min(max(0,i-2),len(ids)-5)
                key=tuple(ids[low:low+5])
                if key not in cache:
                    sl=slice(low,low+5)
                    cache[key]=stack_depth(net,np.stack([photos[j] for j in key]),mat[sl],pose[sl])
                depths.append(cache[key][i-low])
            d=np.stack(depths)
            i=ids.index(frame)
            sup=support_map(d,mat,pose,i)
            valid=np.isfinite(d[i])&(d[i]>=.05)&(d[i]<=200)&(sup>=2)
            save_npz(dest,ds=np.where(valid,d[i],0).astype(np.float32),
                     ds_q=np.where(valid,np.minimum(sup/7.,1.),0.).astype(np.float32),frames=ids,
                     **({'ds_seconds':np.asarray(time.monotonic()-began)} if profile else {}))
            print('A_VIDEO_DS',name,frame,flush=True)
    del net
    torch.cuda.empty_cache()
    sharp=sharp_model()
    for name,spec in plan()['scenes'].items():
        unit=Path(spec['unit'])
        K,_=cameras(unit)
        seed=json.loads((unit/'scene-spec.json').read_text())['seed']
        for frame in FRAMES:
            if frame==30 or (unit/'observations/priors'/f'f{frame:03d}.npz').is_file(): continue
            dest=prior_path(unit,frame)
            if dest.with_suffix('.json').is_file(): continue
            with np.load(dest) as a:
                ds,q,ids=a['ds'],a['ds_q'],a['frames']
                ds_seconds=float(a['ds_seconds']) if 'ds_seconds' in a.files else None
            began=time.monotonic()
            z,conf=sharp_prior(sharp,to_srgb8(observed_rgb(unit,frame)),K,reference=True)
            depth=np.stack([z,ds,np.zeros_like(ds)])
            confidence=np.stack([conf,q,np.zeros_like(q)])
            aligned,report=fit(name,frame,dict(depth=depth,confidence=confidence),scene_seed=seed)
            # Match registered formal B prior cache quantization before F2 reads it.
            save_npz(dest,ds=ds,ds_q=q,frames=ids,depth=depth.astype(np.float16),
                     confidence=confidence.astype(np.float16),aligned_sharp=aligned.astype(np.float16))
            if profile:report['profile']=dict(depthsplat_support_seconds=ds_seconds,sharp_prior_fit_seconds=time.monotonic()-began)
            save_json(dest.with_suffix('.json'),report)
            torch.cuda.empty_cache()
            print('A_VIDEO_SHARP_PRIOR',name,frame,flush=True)
    save_json(OUT/'F2-priors-receipt.json',dict(seconds=time.monotonic()-start))


def f2():
    start=time.monotonic()
    torch.set_num_threads(2);cv2.setNumThreads(1)
    for name,spec in plan()['scenes'].items():
        unit=Path(spec['unit'])
        meta=json.loads((unit/'scene-spec.json').read_text())
        k,poses=cameras(unit)
        nominal=meta['near_anchor_m']
        cases=[(f,n) for f in (nominal,nominal*meta['depth_ratio']) for n in (1.4,2.)]
        old=json.loads((unit/'observations/priors/summary.json').read_text())
        for frame in FRAMES:
            if frame==30: continue
            if (unit/'observations/priors'/f'f{frame:03d}.npz').is_file():
                row=observation(unit,frame,aligned=True)
                alignment=next(r for r in old['rows'] if r['frame']==frame)
            else:
                p=prior_path(unit,frame)
                with np.load(p) as a:
                    depth=a['depth'].astype(np.float32); depth[0]=a['aligned_sharp']
                    row=dict(depth=depth,confidence=a['confidence'].astype(np.float32),rgb=observed_rgb(unit,frame),K=k,pose=poses[frame-1])
                alignment=json.loads(p.with_suffix('.json').read_text())
            # All targets use the same observed-input-only nominal focus/aperture
            # union as the registered f030 F2, independent of evaluated focus.
            result=build_frame(unit,frame,cases,OUT/'F2',observed=row,alignment=alignment)
            print('A_VIDEO_F2',name,frame,result['seconds'],flush=True)
    save_json(OUT/'F2-receipt.json',dict(frames=30,seconds=time.monotonic()-start))


if __name__=='__main__':
    {'priors':priors,'f2':f2}[sys.argv[1]]()
