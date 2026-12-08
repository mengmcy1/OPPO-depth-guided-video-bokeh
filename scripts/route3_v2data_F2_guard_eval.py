"""Re-evaluate only changed F2 frames and a 33-frame F2-A diagnostic."""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import sys,time
import numpy as np
import torch

from route3_v2data_F2_guard import OUT,OLD,CORRECTION,FRAMES,PREVIOUS,plan,array,read,video,ROOT,save_json,save_npz,STAGE1,PAIR
from route3_v2data_A_video import (head,cloud,render,reference,temporal_truth,region_sse,observed_background,aperture_disk,
    GaussianScene,gpu_setup,cameras,observed_rgb,p2_focus,load_net)
from route3_v2data_A_video_correct import inputs_for
from route3_v2data_optics import diagnostic_background
from route3_v2data_A_modules import (native_path,mapped,OUT as MODULES,evaluation_data,jobs)
from route3_v2data_E0_rerender import make_visible
from route3_ovg_1b_optical_data import place
from src.ovg_tear_head import tear_features
from route3_v2data_bokehme_attribution import cached_case, reference_labels
STATIC_GT=ROOT.parent/'route3-bokehme-attribution-20261201/outputs/route3-v2data-bokehme-attribution-2026-12-01'

ALL=('a','b','c','d','e','SHARP-P','SHARP-aligned','g','g-tear','g-S2','g-tear-S2','BokehMe-d','BokehMe-e','h')
CHANGED=ALL[:-3]
DIAG=('b','d','g')


def changed_set(kind):
    return {(r['scene'],r['frame']) for r in read(OUT/(kind+'-audit.json'))['summary']['changed_rows']}


@torch.inference_mode()
def continuous(only=None):
    gpu_setup(dict(training=dict(max_process_gpu_gib=12)))
    model=load_net(PAIR,'A').requires_grad_(False);tear=head()
    changed=changed_set('continuous')
    start=time.monotonic()
    for name,spec in plan()['scenes'].items():
        if only is not None and name.split('-')[1]!=only[0]:continue
        unit=video.unit_for(name);K,_=cameras(unit);K=torch.as_tensor(K,device='cuda')
        offsets=aperture_disk(64,.05/2.8,device='cuda',dtype=K.dtype)
        foreground=array(unit/'labels/scene-geometry.npz')['foreground_object_ids']
        for f in FRAMES:
            if only is not None and f!=only[1]:continue
            dest=OUT/'continuous'/name/f'f{f:03d}.npz'
            if dest.is_file() and dest.with_suffix('.json').is_file():continue
            t=temporal_truth(name,f)
            old=array(PREVIOUS/'predictions'/name/f'f{f:03d}.npz')
            oldfilm=read(OLD/'films'/name/f'f{f:03d}.json')
            correction=read(CORRECTION/'films'/name/f'f{f:03d}.json')
            x=inputs_for(unit,f)
            pred=model(x,protect_residual=True,render_heads=False,return_features=True)
            err=float(np.max(abs(pred['depth1'][0].cpu().numpy()-old['A'])))
            if err>1e-4:raise ValueError('Frozen A replay differs')
            z=K.new_tensor(old['A'])
            rgb=x['rgb'][0].permute(1,2,0)
            feature=tear_features(pred['features'],x['rgb'],z[None].reciprocal()).half().float()
            field=(tear(feature).sigmoid()[0]>.5).cpu().numpy()
            vb=cloud(rgb,z,K,field)
            gt=K.new_tensor(np.where(t['valid']&np.isfinite(t['z'])&(t['z']>0),t['z'],1e4).astype(np.float32))
            vg,maximum=make_visible(rgb,gt,K,None)
            orig_focus=oldfilm['focus'];foci={a:orig_focus[a] for a in ('a','b','c','d','e')}
            foci.update({'SHARP-P':correction['SHARP_focus'],'SHARP-aligned':correction['gt_focus'],
                         'g':correction['gt_focus'],'g-tear':correction['gt_focus'],
                         'g-S2':correction['gt_focus'],'g-tear-S2':correction['gt_focus']})
            truth={mode:reference(name,f,mode) for mode in ('tracking','fixed')}
            support=array(OLD/'supports'/name/f'f{f:03d}.npz')
            images={}; scores={}
            def fill(root,focus):
                if root==OUT/'F2-A':
                    return diagnostic_background(dict(tiers='B',unit=unit,frame=f,f2_root=root),x,focus,offsets)
                return observed_background(dict(tiers='B',unit=unit,frame=f),x,focus,offsets,version='v2')
            def add(prefix,arm,layer,hidden,background):
                focus=foci[arm];mode='fixed' if arm=='e' else 'tracking'
                im=render(layer,hidden,K,focus,offsets,background)[0]
                key=prefix+'/'+arm
                images[key]=im
                scores[key]={k:region_sse(im,truth[mode],m) for k,m in [('far',support[mode]),('full',support['full'])]}
            ad=OUT/'F2-A'
            fillA=fill(ad,foci['b']);add('A','b',vb,None,fillA);del fillA
            fillG=fill(ad,foci['d']);add('A','d',vb,None,fillG);add('A','g',vg,None,fillG);del fillG
            if (name,f) in changed:
                root=OUT/'F2-guard'
                va=cloud(rgb,z,K)
                for foc,names in [(v,[a for a in ('a','b','c','d','e') if foci[a]==v]) for v in dict.fromkeys(foci[a] for a in ('a','b','c','d','e'))]:
                    background=fill(root,foc)
                    for a in names:add('guard',a,va if a=='a' else vb,None,background)
                    del background
                del va
                sharp=GaussianScene(**torch.load(PREVIOUS/'sharp-clouds'/name/f'f{f:03d}/cloud.pt',map_location='cuda',weights_only=True))
                native=fill(root,foci['SHARP-P']);add('guard','SHARP-P',sharp,None,native);del native
                gfill=fill(root,foci['g'])
                aligned=replace(sharp,means=sharp.means*correction['aligned_scale'],scales=sharp.scales*correction['aligned_scale'])
                add('guard','SHARP-aligned',aligned,None,gfill)
                del aligned,sharp
                label=array(CORRECTION/'geometry-reference'/name/f'f{f:03d}.npz')
                vt,maximum_t=make_visible(rgb,gt,K,label['tear']!=0)
                for arm,vis,order in [('g',vg,maximum),('g-tear',vt,maximum_t)]:
                    add('guard',arm,vis,None,gfill)
                    hidden=None
                    if 'uv' in label and label['recoverable'].any():
                        parents={k:label[k] for k in ('uv','depth','colors_linear','recoverable')}
                        hidden,_=place(parents,t['z'],t['valid']&~np.isin(t['oid'],foreground),gt,K,512,order_depth=order)
                    add('guard',arm+'-S2',vis,hidden,gfill)
                    del hidden
                del vt,gfill
            save_npz(dest,**images)
            save_json(dest.with_suffix('.json'),dict(scene=name,frame=f,changed=(name,f) in changed,
                      depth_replay_max_m=err,scores=scores))
            print('F2_GUARD_CONT_EVAL',name,f,(name,f) in changed,flush=True)
            del vb,vg, pred,feature,x
            torch.cuda.empty_cache()
    if only is not None:return
    save_json(OUT/'continuous-eval-receipt.json',dict(frames=33,changed=len(changed),seconds=time.monotonic()-start))


@torch.inference_mode()
def static():
    gpu_setup(dict(training=dict(max_process_gpu_gib=8)))
    model=head();changed=changed_set('dev');start=time.monotonic()
    for job in jobs():
        cohort,name,f,unit,entry,_=job
        if cohort!='development' or (name,f) not in changed:continue
        dest=OUT/'static'/name/f'f{f:03d}.json'
        if dest.is_file():continue
        _,x,k,ref,valid,zones,cases,skips=evaluation_data(job)
        K=x['K'].new_tensor(k);z=K.new_tensor(mapped(native_path(name,f),'depth1'))
        rgb=x['rgb'][0].permute(1,2,0)
        feat=K.new_tensor(np.ascontiguousarray(mapped(native_path(name,f),'features').transpose(2,0,1)))[None]
        field=(model(feat).sigmoid()[0]>.5).cpu().numpy()
        visible=cloud(rgb,z,K,field)
        stored=read(MODULES/'tear/evaluation'/name/f'f{f:03d}.json')
        prior={(r['case'],r['mode']):r for r in stored['rows']}
        rows=[];pics={}
        for case,subject,truth,mask,region,gt in cases:
            focusP=p2_focus(z.cpu().numpy(),subject)
            rays=aperture_disk(64,.05/(2*case['fstop']),device=K.device,dtype=K.dtype)
            for mode,focus in [('P',focusP),('G',gt)]:
                r=prior[case['id'],mode]
                if r['new_focus']!=focus:raise ValueError('Static mainline focus changed')
                background=observed_background(dict(tiers='B',unit=unit,frame=f),x,focus,rays,version='v2')
                image=render(visible,None,K,focus,rays,background)[0]
                scores={k:region_sse(image,truth,m) for k,m in [(region,mask),('boundary_2px',ref['edge2'])]}
                if any(scores[k]['pixels']!=r['scores']['tear'][k]['pixels'] for k in scores):raise ValueError('Static support mismatch')
                rows.append(dict(case=case['id'],stop=case['fstop'],focus_index=case['focus_index'],mode=mode,old=r['scores']['tear'],new=scores))
                pics[case['id']+'/'+mode]=image
        # Static GT_F2 uses the original attribution scoring and its exact GT focus.
        archive=read(STATIC_GT/'frames'/name/f'f{f:03d}.json')
        row=next(r for r in archive['rows'] if r['focus_index']==1 and r['fstop']==1.4)
        key=row['case'];focus=row['G_m'];truth,masks=cached_case(name,f,key)
        ref0=reference_labels(unit,f)
        gt=K.new_tensor(np.where(ref0['valid']&(ref0['gt']>0),ref0['gt'],1e4).astype(np.float32))
        abs_cloud=cloud(rgb,gt,K)
        rays=aperture_disk(64,.05/2.8,device=K.device,dtype=K.dtype)
        fill=observed_background(dict(tiers='B',unit=unit,frame=f),x,focus,rays,version='v2')
        image=render(abs_cloud,None,K,focus,rays,fill)[0]
        with np.load(STATIC_GT/'frames'/name/f'f{f:03d}.npz') as raw:
            old=region_sse(raw[key+'/GT_F2'],truth,masks['far_recoverable'])
        new=region_sse(image,truth,masks['far_recoverable'])
        if old['pixels']!=new['pixels']:raise ValueError('Static GT support differs')
        save_npz(dest.with_suffix('.npz'),**pics,GT=image)
        save_json(dest,dict(scene=name,frame=f,rows=rows,GT=dict(case=key,focus=focus,old=old,new=new),skips=skips))
        print('F2_GUARD_STATIC_EVAL',name,f,flush=True)
        del visible,abs_cloud
        torch.cuda.empty_cache()
    save_json(OUT/'static-eval-receipt.json',dict(frames=len(changed),seconds=time.monotonic()-start))


if __name__=='__main__':
    if sys.argv[1]=='one':continuous((sys.argv[2],int(sys.argv[3])))
    else:{'continuous':continuous,'static':static}[sys.argv[1]]()
