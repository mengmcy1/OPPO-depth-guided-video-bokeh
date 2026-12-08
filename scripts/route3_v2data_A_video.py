"""Independent A mainline continuous-film evaluation and tear error replacements."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

from route3_v2data_A_video_plan import OUT, PREVIOUS, FRAMES, RECORD
from route3_v2data_A_video_F2 import plan
from route3_v2data_A_modules import (OUT as MODULES, A_SHA, FROZEN, evaluation_data,
    fill_entry, native_path, mapped, tear_label, jobs)
from route3_v2data_A_modules import pool, contrast
from route3_v2data_B_batch import sha256
from route3_v2data_B_inputs import cameras, observed_rgb
from route3_v2data_B_labels import StaticWorld
from route3_v2data_E_labels import stats
from route3_v2data_ffgs_report import draw_grid, image_scalar
from route3_v2data_stage1_visualize import rgb_image, largest_error_crop
from route3_v2data_prior_metrics import regions
from route3_v2data_stage1_evaluate import p2_focus
from route3_v2data_stage2_eval import f2_for
from route3_v2data_stage2_train import STAGE1
from route3_v2data_stage3a import gpu_setup, thin_surface_ids
from route3_v2data_optics import observed_background
from route3_v2data_E0_v4_optics import render
from route3_v2data_stage1_da3_farhyp_eval import load_net
from route3_v2data_stage1_da3_farhyp import OUT as PAIR
from route3_ovg_subpixel import ROOT, save_json, save_npz
from route3_upper_bound_evaluate import display
from src.aperture_renderer import GaussianScene, aperture_disk
from src.dual_layer import depth_band
from src.layered_aperture import pixel_layer
from src.ovg_connected_depth import subdivide
from src.ovg_tear_head import TearHead, tear_features
from src.c1_bokehme import region_sse

ARMS=('a','b','c','d','e','SHARP-d','SHARP-e','BokehMe-d','BokehMe-e')
CORRECTIONS=('GT','correct_false_tear','correct_false_link')


def read(p):
    return json.loads(p.read_text())


def array(p):
    with np.load(p) as a: return {k:a[k] for k in a.files}


def unit_for(name):
    return Path(plan()['scenes'][name]['unit'])


def temporal_truth(name,frame):
    return array(PREVIOUS/'truth'/name/f'f{frame:03d}.npz')


def reference(name,frame,mode):
    root=OUT/'references'/mode/name/f'f{frame:03d}'
    conf=plan()['scenes'][name]
    meta=read(root/'metadata.json')
    expected=dict(frame=frame,focus_m=conf['trajectory'][str(frame)][mode],
                  trajectory=mode,scene=name,fstop=1.4,subviews=64,
                  samples=conf['samples'],seed=conf['seed']+frame)
    if any(meta[k]!=v for k,v in expected.items()):
        raise ValueError(f'Reference metadata mismatch {name}/{frame}/{mode}')
    return display(array(root/'labels/reference-optics.npz')['rgb_linear'].astype(np.float32))


def rod_band(unit,oid,valid):
    if unit is None: return np.zeros_like(valid)
    ids=thin_surface_ids(unit)
    if not ids: return np.zeros_like(valid)
    rod=np.isin(oid,ids).astype(np.uint8)
    kernel=np.ones((5,5),np.uint8)
    return valid & (cv2.dilate(rod,kernel)>cv2.erode(rod,kernel))


def support_scene(name):
    cv2.setNumThreads(1)
    spec=plan()['scenes'][name]; unit=Path(spec['unit'])
    world=StaticWorld(unit/'labels/scene-geometry.npz',512)
    for frame in FRAMES:
        dest=OUT/'supports'/name/f'f{frame:03d}.npz'
        if dest.is_file():continue
        t=temporal_truth(name,frame)
        values={'full':np.ones_like(t['valid']), 'rod_edge':rod_band(unit,t['oid'],t['valid'])}
        for mode in ('fixed','tracking'):
            f=spec['trajectory'][str(frame)][mode]
            if mode=='tracking' and frame==30:
                values[mode]=values['fixed'];continue
            rays,_=world.aperture(frame,16,1.4,f,track=True)
            band=depth_band(np.where(t['valid'],t['z'],1e4),float(world.K[0,0]),f,.05/2.8)[0]
            values[mode]=band&rays['recoverable'].any(0)
            del rays
        save_npz(dest,**values)
        print('A_VIDEO_SUPPORT',name,frame,int(values['fixed'].sum()),int(values['tracking'].sum()),flush=True)
    return name


def supports():
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=3) as p:
        list(p.map(support_scene,plan()['scenes']))
    save_json(OUT/'supports-receipt.json',dict(frames=33,seconds=time.monotonic()-start,
        far='registered depth_band & any recoverable K16 ray, recomputed at exact trajectory focus',
        rod='GT designated rod silhouette morphological 5x5 boundary; dev010 unavailable'))


def depth_stats(x):
    x=np.asarray(x)
    x=x[np.isfinite(x)&(x>0)]
    return dict(n=len(x),p10=float(np.quantile(x,.1)),p50=float(np.median(x)),p90=float(np.quantile(x,.9))) if len(x) else dict(n=0,p10=None,p50=None,p90=None)


def dev010():
    name=next(n for n in plan()['scenes'] if '-010-' in n)
    unit=unit_for(name)
    with np.load(unit/'labels/scene-geometry.npz') as a:
        objects={str(n):int(i) for n,i in zip(a['object_names'],a['object_ids'])}
    print('dev010 objects',objects,flush=True)
    wall=[v for k,v in objects.items() if k=='background_wall']
    floor=[v for k,v in objects.items() if 'floor' in k.lower()]
    if not wall or not floor: raise ValueError('Missing wall/floor object IDs')
    groups=('wall/valid','wall/missing','floor/valid','floor/missing','other/valid','other/missing')
    rows=[]; arrays=[]; data=[]
    for f in FRAMES:
        t=temporal_truth(name,f); p=array(PREVIOUS/'predictions'/name/f'f{f:03d}.npz')
        da=array(PREVIOUS/'da3'/name/f'f{f:03d}.npz')
        if int(da['frames'][0])!=f: raise ValueError('DA3 target differs')
        z=da['depth'][0].astype(np.float32); valid=(da['confidence'][0]>0)&np.isfinite(z)&(z>0)
        subject=t['subject'][1]; w=np.isin(t['oid'],wall); fl=np.isin(t['oid'],floor)
        masks=[subject&m&v for m in (w,fl,~(w|fl)) for v in (valid,~valid)]
        n=int(subject.sum())
        if sum(int(m.sum()) for m in masks)!=n:raise ValueError('Subject group partition mismatch')
        a=p['A']; fgt=float(np.median(t['z'][subject])); fp=float(np.median(a[subject]))
        s={g:dict(pixels=int(m.sum()),fraction=float(m.sum()/n),gt=depth_stats(t['z'][m]),DA3=depth_stats(z[m&valid]),
                  A=depth_stats(a[m])) for g,m in zip(groups,masks)}
        # Which group contains the middle-ranked A-depth pixel(s)?
        ordered=np.flatnonzero(subject)[np.argsort(a[subject],kind='stable')]
        middle=ordered[(len(ordered)-1)//2:len(ordered)//2+1]
        middle_group=[next(g for g,m in zip(groups,masks) if m.ravel()[i]) for i in middle]
        rows.append(dict(frame=f,subject_pixels=n,gt_focus=fgt,A_focus=fp,ratio=fp/fgt,
                         groups=s,median_rank_groups=middle_group,near_subject_pixels=int(t['subject'][0].sum())))
        arrays.append([a[m] for m in masks])
        color=np.zeros((*subject.shape,3),np.float32)
        for m,c in zip(masks,((.2,.8,.2),(1,.4,.1),(.1,.6,1.),(.9,.1,.8),(.6,.6,.6),(.9,.9,.9))):color[m]=c
        maxrho=1.0
        data.append((f,[rgb_image(display(observed_rgb(unit,f))),image_scalar(np.where(subject,1/np.maximum(t['z'],1e-6),0),maxrho,cv2.COLORMAP_VIRIDIS),
                     image_scalar(np.where(subject&valid,1/np.maximum(z,1e-6),0),maxrho,cv2.COLORMAP_VIRIDIS),
                     image_scalar(np.where(subject,1/np.maximum(a,1e-6),0),maxrho,cv2.COLORMAP_VIRIDIS),rgb_image(color)]))
    # Substitute just one group's f030 empirical depth distribution, retaining
    # each actual frame's group population. Quantifies sensitivity, not causality.
    actual=np.array([r['ratio'] for r in rows])
    counter={}
    for j,g in enumerate(groups):
        fixed=np.sort(arrays[5][j])
        if not len(fixed):counter[g]=None;continue
        result=[]
        for row,values in zip(rows,arrays):
            n=len(values[j])
            replacement=np.quantile(fixed,(np.arange(n)+.5)/n) if n else np.empty(0)
            depth=np.concatenate([replacement if i==j else v for i,v in enumerate(values)])
            result.append(float(np.median(depth)/row['gt_focus']))
        counter[g]=dict(ratios=result,total_adjacent_variation=float(np.abs(np.diff(result)).sum()),
                        max_adjacent=float(np.max(np.abs(np.diff(result)))))
    result=dict(scene=name,objects=objects,groups=groups,rows=rows,
       original_total_adjacent_variation=float(np.abs(np.diff(actual)).sum()),
       original_max_adjacent=float(np.max(np.abs(np.diff(actual)))),frozen_group_sensitivity=counter,
       interpretation='Median-group and one-group empirical distribution replacement are diagnostic only; near subject invalid, keep far.')
    save_json(OUT/'dev010.json',result)
    for f,images in data:
        draw_grid(OUT/'dev010'/f'f{f:03d}.png',f'dev010 f{f:03d} | wall valid green / missing orange; floor valid blue / missing magenta',
            ('RGB','GT subject inverse','DA3 valid inverse','A inverse','Subject groups'), [('same inverse color range [0,1]',images)])
    print('A_VIDEO_DEV010',result['original_max_adjacent'],flush=True)


def head():
    path=MODULES/'tear/step-018000.pt'
    ck=torch.load(path,map_location='cuda',weights_only=True)
    if ck['geometry_sha256']!=A_SHA:raise ValueError('Tear A identity mismatch')
    h=TearHead(75).cuda().eval();h.load_state_dict(ck['ema'])
    return h


def cloud(rgb,z,K,field=None):
    options={}
    if field is not None:
        rho=z.reciprocal().cpu().numpy()
        sub,_,_=subdivide(rho,field)
        if not np.array_equal(sub[...,2,2],rho):raise ValueError('Center depth changed by subdivision')
        depth=1/sub
        depth[...,2,2]=z.cpu().numpy()
        options={'subpixel_depth':K.new_tensor(depth.transpose(0,2,1,3).reshape(2560,2560))}
    return pixel_layer(rgb,z,K,torch.eye(4,device=K.device,dtype=K.dtype),**options)


def verification(truth,pred,mask):
    return region_sse(pred,truth,mask)


@torch.inference_mode()
def corrections():
    gpu_setup(dict(training=dict(max_process_gpu_gib=8)))
    h=head(); start=time.monotonic()
    for job in jobs():
        cohort,name,frame,unit,entry,_=job
        target=OUT/'corrections'/name/f'f{frame:03d}.json'
        if target.is_file():continue
        _,x,k,ref,valid,zones,cases,skips=evaluation_data(job)
        entry=fill_entry(unit,entry,frame)
        K=x['K'].new_tensor(k)
        z=K.new_tensor(mapped(native_path(name,frame),'depth1'))
        feat=K.new_tensor(np.ascontiguousarray(mapped(native_path(name,frame),'features').transpose(2,0,1)))[None]
        field=(h(feat).sigmoid()[0]>.5).cpu().numpy()
        status=array(tear_label(name,frame))['status']
        tear_error=(status==0)&field; link_error=(status==1)&~field
        fields={'tear':field,'GT':status!=0,
                'correct_false_tear':field&~tear_error,'correct_false_link':field|link_error}
        # Invalid labels remain conservatively disconnected in GT reference;
        # the isolated corrections keep all invalid/out-of-frame predictions.
        rgb=x['rgb'][0].permute(1,2,0)
        layers={a:cloud(rgb,z,K,v) for a,v in fields.items()}
        edge=rod_band(unit,ref['object_id'],valid)
        gap=zones['gap']&~edge
        parts={'rod_edge':edge,'gap':gap,'other':~(edge|gap)}
        old=read(MODULES/'tear/evaluation'/name/f'f{frame:03d}.json')
        prior={(r['case'],r['mode']):r for r in old['rows']}
        rows=[]; pictures={}
        for case,subject,truth,support,region,gt in cases:
            focusP=p2_focus(z.cpu().numpy(),subject)
            offsets=aperture_disk(64,.05/(2*case['fstop']),device=K.device,dtype=K.dtype)
            masks={region:support,'boundary_2px':ref['edge2']}
            for mode,focus in [('P',focusP),('G',gt)]:
                before=prior[case['id'],mode]
                if focus!=before['new_focus']:raise ValueError('P/G focus mismatch')
                fill=f2_for(unit,entry,frame,x,focus,offsets, version="v1")
                r={a:render(layer,None,K,focus,offsets,fill)[0] for a,layer in layers.items()}
                scores={a:{m:region_sse(image,truth,s) for m,s in masks.items()} for a,image in r.items()}
                scores['A']={m:before['scores']['A'][m] for m in masks}
                for m in masks:
                    old_score=before['scores']['tear'][m]
                    new_score=scores['tear'][m]
                    if old_score['pixels']!=new_score['pixels'] or (old_score['pixels'] and abs(old_score['psnr']-new_score['psnr'])>.01):
                        raise ValueError(f'Tear baseline replay differs {name}/{frame}/{case["id"]}/{mode}/{m}')
                delta={}
                for arm in CORRECTIONS[1:]:
                    delta[arm]={}
                    for m,s in parts.items():
                        a=region_sse(r[arm],truth,s);b=region_sse(r['tear'],truth,s)
                        delta[arm][m]=dict(pixels=a['pixels'],delta_sse=a['sse']-b['sse'],baseline_sse=b['sse'])
                rows.append(dict(case=case['id'],focus_index=case['focus_index'],mode=mode,stop=case['fstop'],
                                 scores=scores,delta=delta))
                if frame==30 and name.split('-')[1] in ('003','004','005','008') and case['fstop']==1.4 and mode=='G':
                    key=str(case['focus_index'])
                    pictures.update({key+'/'+a:v for a,v in r.items()})
                    pictures[key+'/truth']=truth;pictures[key+'/support']=support
        save_json(target,dict(scene=name,cohort=cohort,frame=frame,rows=rows,skips=skips,
                   false_tears=int(tear_error.sum()),false_links=int(link_error.sum()),seconds=time.monotonic()-start))
        if pictures:save_npz(target.with_suffix('.npz'),**pictures)
        print('A_VIDEO_CORRECTION',name,frame,flush=True)
        del layers
        torch.cuda.empty_cache()
    save_json(OUT/'corrections-receipt.json',dict(frames=54,seconds=time.monotonic()-start))


@torch.inference_mode()
def films(only=None):
    import os
    # Reuse the isolated, previously qualified CuPy dependency overlay rather
    # than modifying the shared route3 environment.
    dependency=ROOT.parent/'route3-bokehme-attribution-20261201/logs/bokehme-dependencies'
    if not (dependency/'cupy').exists():raise FileNotFoundError(dependency)
    sys.path.insert(0,str(dependency))
    os.environ.setdefault('CUDA_HOME','/usr/local/cuda-12.8')
    os.environ['PATH']=os.environ['CUDA_HOME']+'/bin:'+os.environ.get('PATH','')
    import route3_ovg_data as ovg
    from route3_v2data_prior_ablation import DA3_SLOT
    from route3_v2data_bokehme_cards import adapter,bokeh
    gpu_setup(dict(training=dict(max_process_gpu_gib=15)))
    if sha256(FROZEN)!=A_SHA:raise ValueError('A checkpoint hash differs')
    model=load_net(PAIR,'A').requires_grad_(False)
    h=head(); bm=adapter();start=time.monotonic()
    for name,spec in plan()['scenes'].items():
        if only is not None and name.split('-')[1]!=only[0]:continue
        unit=Path(spec['unit']);K,poses=cameras(unit);Kgpu=torch.as_tensor(K,device='cuda')
        offsets=aperture_disk(64,.05/2.8,device='cuda',dtype=Kgpu.dtype)
        p_foci=[]
        for frame in FRAMES:
            t=temporal_truth(name,frame)
            pred=array(PREVIOUS/'predictions'/name/f'f{frame:03d}.npz')['A']
            p_foci.append(p2_focus(pred,t['subject'][1]))
        for i,frame in enumerate(FRAMES):
            if only is not None and frame!=only[1]:continue
            dest=OUT/'films'/name/f'f{frame:03d}.npz'
            if dest.is_file() and dest.with_suffix('.json').is_file():continue
            t=temporal_truth(name,frame)
            da=array(PREVIOUS/'da3'/name/f'f{frame:03d}.npz')
            inputs=[]
            for f,z,q in zip(da['frames'],da['depth'],da['confidence']):
                d=np.zeros((3,512,512),np.float32);c=np.zeros_like(d)
                d[DA3_SLOT]=z;c[DA3_SLOT]=q
                inputs.append(dict(rgb=observed_rgb(unit,int(f)),K=K,pose=poses[int(f)-1],depth=d,confidence=c))
            record=ovg.input_record(inputs[0],inputs[1:])
            x={k:torch.from_numpy(np.ascontiguousarray(v[None])).cuda() for k,v in record.items()}
            value=model(x,protect_residual=True,render_heads=False,return_features=True)
            z=value['depth1'][0];old=array(PREVIOUS/'predictions'/name/f'f{frame:03d}.npz')['A']
            err=float(np.max(abs(z.cpu().numpy()-old)))
            # Same frozen A inputs/weights; exact foci and center depths are
            # the archived temporal prediction. Retain the feature replay audit.
            if err>1e-4:raise ValueError(f'A temporal feature replay changed {name}/{frame}: {err}')
            z=Kgpu.new_tensor(old)
            feat=tear_features(value['features'],x['rgb'],z[None].reciprocal()).half().float()
            field=(h(feat).sigmoid()[0]>.5).cpu().numpy()
            rgb=x['rgb'][0].permute(1,2,0)
            a=cloud(rgb,z,Kgpu);b=cloud(rgb,z,Kgpu,field)
            sharp=GaussianScene(**torch.load(PREVIOUS/'sharp-clouds'/name/f'f{frame:03d}/cloud.pt',map_location='cuda',weights_only=True))
            gt=spec['trajectory'][str(frame)]['tracking']; fixed=spec['trajectory'][str(frame)]['fixed']
            p=p_foci[i]
            # causal three inverse-focus samples, replicate first frame
            history=[p_foci[max(0,i-j)] for j in (2,1,0)]
            smooth=float(1/np.median(1/np.asarray(history)))
            foci={'a':p,'b':p,'c':smooth,'d':gt,'e':fixed,'SHARP-d':gt,'SHARP-e':fixed,'BokehMe-d':gt,'BokehMe-e':fixed}
            storage=STAGE1/'development-F2' if frame==30 else OUT/'F2'
            images={}
            for focus, keys in [(v,[a for a,f in foci.items() if f==v]) for v in dict.fromkeys(foci.values())]:
                if frame==30: storage=STAGE1/'development-F2'
                fill=observed_background(dict(tiers='B',unit=unit,frame=frame,f2_root=storage),x,focus,offsets, version="v1")
                for key in keys:
                    if key.startswith('BokehMe'):
                        images[key]=bokeh(bm,display(inputs[0]['rgb']),old,K,focus,1.4)
                    else:
                        layer=a if key=='a' else sharp if key.startswith('SHARP') else b
                        images[key]=render(layer,None,Kgpu,focus,offsets,fill)[0]
                del fill
            sup=array(OUT/'supports'/name/f'f{frame:03d}.npz')
            truth={mode:reference(name,frame,mode) for mode in ('fixed','tracking')}
            scores={}
            for arm,image in images.items():
                mode='fixed' if arm in ('e','SHARP-e','BokehMe-e') else 'tracking'
                scores[arm]={k:region_sse(image,truth[mode],s) for k,s in [('full',sup['full']),('far',sup[mode])]}
            save_npz(dest,**images,**{'GT_'+m:v for m,v in truth.items()})
            save_json(dest.with_suffix('.json'),dict(frame=frame,scene=name,focus=foci,gt_focus=gt,fixed_focus=fixed,
                        center_replay_max_m=err,scores=scores,tear_pixels=int(field.any(0).sum())))
            print('A_VIDEO_FILM',name,frame,flush=True)
            del value,feat,a,b,sharp
            torch.cuda.empty_cache()
    if only is not None:return
    save_json(OUT/'films-receipt.json',dict(frames=33,seconds=time.monotonic()-start,
          reference_mode='a,b,c,d,SHARP-d,BokehMe-d tracking; e,SHARP-e,BokehMe-e fixed',
          SHARP='complete native cloud, same F2 and K64',BokehMe='registered 576/1024 adapter, A depth, own renderer/no F2'))


if __name__=='__main__':
    if sys.argv[1]=='film-one':films((sys.argv[2],int(sys.argv[3])))
    else:{'supports':supports,'dev010':dev010,'corrections':corrections,'films':films}[sys.argv[1]]()
