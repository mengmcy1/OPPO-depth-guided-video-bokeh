"""Conditional three-sequence F2/S2 evaluation for admitted thin-match arms."""
from collections import defaultdict
import time

import numpy as np
import torch

import route3_v2data_F2_v2_geometry_hidden as previous
from route3_v2data_A_video_correct import inputs_for
from route3_v2data_thin_match_train import OUT, THRESHOLDS, setup, frozen, read
from route3_v2data_thin_match_eval import load_arm
from route3_v2data_F2_guard import OLD, CORRECTION, FRAMES, PREVIOUS, plan, array, video
from route3_v2data_A_video import head, reference, temporal_truth, region_sse, pool, render, aperture_disk, cameras
from route3_v2data_A_video_report import quantiles
from route3_v2data_E0_rerender import make_visible
from route3_v2data_optics import observed_background
from route3_ovg_subpixel import save_json, save_npz
from src.ovg_tear_head import tear_features
from src.ovg_thin_match import search_mask


@torch.no_grad()
def extra(candidates):
    setup(14.)
    net=frozen();tear=head();mods={a:load_arm(a,10000) for a in candidates}
    dest=OUT/'extra-F2-S2';t0=time.monotonic();skips=[]
    for name,spec in plan()['scenes'].items():
        unit=video.unit_for(name);K,_=cameras(unit);K=torch.as_tensor(K,device='cuda')
        offsets=aperture_disk(64,.05/2.8,device='cuda',dtype=K.dtype)
        fg=array(unit/'labels/scene-geometry.npz')['foreground_object_ids']
        for frame in FRAMES:
            p=dest/'frames'/name/f'f{frame:03d}.npz'
            if p.exists() and p.with_suffix('.json').exists():continue
            t=temporal_truth(name,frame);support=array(OLD/'supports'/name/f'f{frame:03d}.npz');mask=support['tracking']
            truth=reference(name,frame,'tracking');focus=spec['trajectory'][str(frame)]['tracking']
            label=array(CORRECTION/'geometry-reference'/name/f'f{frame:03d}.npz')
            meta=read(CORRECTION/'geometry-reference'/name/f'f{frame:03d}.json')
            if meta['focus_m']!=focus:raise ValueError('S2 evidence focus mismatch')
            parents={k:label[k] for k in ('uv','depth','colors_linear','recoverable')} if 'uv' in label else None
            x=inputs_for(unit,frame);a=net(x,protect_residual=True,render_heads=False,return_features=True)
            m,_,_=search_mask(x,a,THRESHOLDS)
            fill=observed_background(dict(tiers='B',unit=unit,frame=frame),x,focus,offsets,version='v2')
            rgb=x['rgb'][0].permute(1,2,0);imgs={};scores={};counts={}
            for arm in candidates:
                pred,_=mods[arm](x,a,m,read(OUT/'window.json')['selected'],arm)
                z=pred['depth1'][0]
                field=(tear(tear_features(a['features'],x['rgb'],z[None].reciprocal()).half().float()).sigmoid()[0]>.5).cpu().numpy()
                visible,maximum=make_visible(rgb,z,K,field)
                hidden,c=previous.place_s2(parents,t,fg,z,maximum,K)
                f2=render(visible,None,K,focus,offsets,fill)[0]
                s2,weights=previous.tagged_render(visible,hidden,K,focus,offsets,fill,mask)
                imgs[arm+'/F2']=f2;imgs[arm+'/S2']=s2
                counts[arm]=dict(**c,ray_contribution=weights)
                for key,im in ((arm+'/F2',f2),(arm+'/S2',s2)):
                    scores[key]={k:region_sse(im,truth,area) for k,area in [('far',mask),('full',support['full'])]}
                del visible,maximum,hidden,pred
            save_npz(p,**imgs)
            save_json(p.with_suffix('.json'),dict(scene=name,frame=frame,focus=focus,placement=counts,scores=scores))
            print('MATCH_EXTRA',name,frame,round(time.monotonic()-t0,1),flush=True)
            del x,a,fill
            torch.cuda.empty_cache()
    overall_points=defaultdict(list);overall_temporal=defaultdict(list);overall_denoms=defaultdict(int);scenes={}
    keys=[f'{a}/{m}' for a in candidates for m in ('F2','S2')]
    for name in plan()['scenes']:
        rows=[read(dest/'frames'/name/f'f{f:03d}.json') for f in FRAMES]
        masks=[array(OLD/'supports'/name/f'f{f:03d}.npz') for f in FRAMES]
        truth=[reference(name,f,'tracking') for f in FRAMES]
        geom=[array(PREVIOUS/'truth'/name/f'pair-{a:03d}-{b:03d}.npz') for a,b in zip(FRAMES[:-1],FRAMES[1:])]
        scenes[name]={}
        for arm in keys:
            images=[array(dest/'frames'/name/f'f{f:03d}.npz')[arm] for f in FRAMES]
            errors=[x-y for x,y in zip(images,truth)]
            vals=defaultdict(list);denoms=defaultdict(int)
            for i,p in enumerate(geom):
                src,tar,w=p['source'],p['target'],p['weights']
                v=np.abs((errors[i+1].reshape(-1,3)[tar]*w[...,None]).sum(1)-errors[i].reshape(-1,3)[src]).mean(-1)
                for k,m in [('far','tracking'),('rod_edge','rod_edge')]:
                    support=masks[i][m].ravel()
                    vals[k].append(v[support[src]&np.isfinite(v)]);denoms[k]+=int(support.sum())
            for k,v in vals.items():overall_temporal[arm,k].extend(v);overall_denoms[arm,k]+=denoms[k]
            for k in ('far','full'):overall_points[arm,k].extend(r['scores'][arm][k] for r in rows)
            scenes[name][arm]=dict(optical={k:pool([r['scores'][arm][k] for r in rows]) for k in ('far','full')},
                                    temporal={k:quantiles(np.concatenate(v),denoms[k]) for k,v in vals.items()})
    overall={a:dict(optical={k:pool(overall_points[a,k]) for k in ('far','full')},
                    temporal={k:quantiles(np.concatenate(overall_temporal[a,k]),overall_denoms[a,k]) for k in ('far','rod_edge')}) for a in keys}
    prior=read(previous.OUT/'summary.json')
    summary=dict(candidates=candidates,overall=overall,scenes=scenes,baseline=prior['overall'],
                 baseline_ref=str(previous.OUT.relative_to(previous.ROOT)),seconds=time.monotonic()-t0,skips=skips)
    save_json(dest/'summary.json',summary)
    return summary
