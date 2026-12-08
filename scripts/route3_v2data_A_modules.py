"""Independent module-two and E-H2 experiments on frozen DA3 A."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import hashlib
import os
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch

import route3_ovg_data as ovg
import route3_v2data_module2_labels as midpoint
import route3_v2data_module2_d_train as tear_train
from route3_ovg_1c import aligned_sample
from route3_ovg_subpixel import save_json, save_npz
from route3_v2data_a1 import ABLATION, PAIR, ROOT
from route3_v2data_B_batch import sha256
from route3_v2data_B_inputs import library_unit_paths
from route3_v2data_E0_data import mapped
from route3_v2data_E_cache import write_arrays
from route3_v2data_E_labels import RUN as OLD_E_DATA, core_labels, stats
from route3_v2data_ffgs_report import contrast, draw_grid, image_scalar, pool
from route3_v2data_module2_d_labels import CACHE as TRAIN_LABELS
from route3_v2data_prior_ablation import adapted, read, cache_dir, load_da3, da3_observation
from route3_v2data_prior_metrics import area_data, jobs, regions, focus_support, reference, legacy_camera
from route3_v2data_stage1_da3_farhyp_eval import checkpoint, load_net, paired_rods
from route3_v2data_stage1_evaluate import p2_focus
from route3_v2data_stage1_visualize import display, largest_error_crop, rgb_image
from route3_v2data_stage2_eval import f2_for
from route3_v2data_stage3a import gpu_setup
from route3_v2data_stage3a_prior_diagnostic import gt_regions
from src.aperture_renderer import aperture_disk
from src.c1_bokehme import region_sse
from src.layered_aperture import pixel_layer
from src.ovg_connected_depth import subdivide
from src.ovg_optics import raster
from src.ovg_tear_head import TearHead, tear_features


OUT = ROOT / 'outputs/route3-v2data-A-modules-2026-12-07'
RECORDS = ROOT/'03_实验记录/records'
CONFIG = RECORDS/(OUT.name+'-config.json')
FRAMES = (1,30,60)
FROZEN = checkpoint(PAIR,'A')
A_SHA = '659f926a53955a2937fe34f287d981ded6f2f248059c0d147d7b077111c7326d'
LEGACY = midpoint.LEGACY
MAX_BYTES = 250_000_000_000


def inventory():
    return read(OLD_E_DATA/'inventory.json')


def units():
    return {p.name:p for role in ('train','dev') for p in library_unit_paths(role)}


def all_frames(include_legacy=True):
    data=inventory()
    return [(name,frame) for name in (*data['geometry'],*data['development'],*(LEGACY if include_legacy else ()))
            for frame in FRAMES]


def native_path(name,frame):
    return OUT/'native'/name/f'f{frame:03d}.npz'


def tear_label(name,frame):
    bases=(TRAIN_LABELS,midpoint.CACHE,OUT/'tear-labels')
    for base in bases:
        p=base/name/f'f{frame:03d}.npz'
        if p.is_file() and p.with_suffix('.json').is_file():
            return p
    return None


def label_job(payload):
    unit,frames=payload
    midpoint.CACHE=OUT/'tear-labels'
    midpoint.OUT=OUT/'tear-label-audit'
    try:
        return midpoint.scene(('training',unit.name,unit/'labels/scene-geometry.npz',unit),frames,False)
    except ValueError as exc:
        if 'Saved center labels disagree with mesh first hits' in str(exc):
            return dict(scene=unit.name,excluded=str(exc))
        raise


def labels():
    start=monotonic()
    data=inventory()
    lookup=units()
    previous=read(RECORDS/'route3-v2data-module2-tear-d-config-2026-11-25.json')
    excluded={k:v['reason'] for k,v in previous['data']['excluded_after_alignment'].items()}
    missing=[]
    reused=0
    for name in data['geometry']:
        if name in excluded:
            continue
        frames=[]
        for frame in FRAMES:
            label=tear_label(name,frame)
            if label is None:
                frames.append(frame)
            elif not label.is_relative_to(OUT):
                reused+=1
        if frames:
            missing.append((lookup[name],frames))
    with ProcessPoolExecutor(max_workers=8) as pool0:
        new=list(pool0.map(label_job,missing))
    # The development and legacy labels already have a separately registered protocol.
    excluded.update({row['scene']:row['excluded'] for row in new if 'excluded' in row})
    expected=[(n,f) for n,f in all_frames() if n not in excluded]
    absent=[(name,frame) for name,frame in expected if tear_label(name,frame) is None]
    if absent:
        raise FileNotFoundError(f'Missing required edge labels: {absent[:10]}')
    reused=sum(tear_label(n,f) is not None and not tear_label(n,f).is_relative_to(OUT)
               for n,f in expected if n in data['geometry'])
    generated=sum(tear_label(n,f).is_relative_to(OUT) for n,f in expected if n in data['geometry'])
    save_json(OUT/'tear-labels.json',dict(training_reused=reused,training_generated=generated,
                  dev_legacy_reused=54,training_frames=reused+generated,excluded=excluded,
                  total=len(expected),seconds=monotonic()-start))


def legacy_rgb(name,frame):
    from route3_upper_bound_evaluate import exr
    return exr(ovg.b_folder(name)/'inputs'/f'f{frame:03d}.exr').clip(0,1)


def legacy_inputs(name,frame):
    index=ovg.TRAIN_FRAMES.index(frame)
    data=load_da3(cache_dir(ABLATION,'B',name)/'provided.npz')
    ids=[index,*ovg.neighbors(index,len(ovg.TRAIN_FRAMES))]
    rows=[]
    for i in ids:
        f=ovg.TRAIN_FRAMES[i]
        K,pose=legacy_camera(name,f)
        rgb=legacy_rgb(name,f)
        shape=(3,*rgb.shape[:2])
        row=dict(rgb=rgb,K=K,pose=pose,depth=np.zeros(shape,np.float32),confidence=np.zeros(shape,np.float32))
        rows.append(da3_observation(row,data,i,'provided'))
    output=ovg.input_record(rows[0],rows[1:])
    return {k:torch.from_numpy(np.ascontiguousarray(v[None])).cuda() for k,v in output.items()}


def evaluation_data(job):
    cohort,name,frame,unit,entry,cases=job
    if unit:
        return area_data(job,PAIR)
    x=legacy_inputs(name,frame)
    K=legacy_camera(name,frame)[0]
    ref=reference(unit,name,frame,K)
    valid=ref['valid']&np.isfinite(ref['gt'])&(ref['gt']>0)
    zone=regions(name,unit,ref,valid)
    saved=PAIR/'optical-support'/name/f'f{frame:03d}.npz'
    rows,skips=focus_support(saved,unit,name,cases,K,ref)
    return ('B',name,ovg.TRAIN_FRAMES.index(frame)),x,K,ref,valid,zone,rows,skips


def restore_legacy_background():
    """Recreate the removed derived F2 data from the archived explicit layer."""
    from src.dual_layer import depth_band
    from src.aperture_renderer import GaussianScene
    from src.visible_depth_interface import visible_depth_interface
    gpu_setup(dict(training=dict(max_process_gpu_gib=4.5)))
    entries=[]
    for job in jobs():
        cohort,name,frame,unit,entry,cases=job
        if unit is not None:
            continue
        path=OUT/'legacy-F2'/name/f'f{frame:03d}'/'inputs.npz'
        if not path.is_file():
            cloud=ovg.b_folder(name)/'visible'/f'f{frame:03d}.pt'
            data=torch.load(cloud,map_location='cuda',weights_only=True)
            K=legacy_camera(name,frame)[0]
            with torch.inference_mode():
                maps=visible_depth_interface(GaussianScene(**data),torch.as_tensor(K,device='cuda'),np.ones((512,512),bool))
            depth=maps['cluster_depth']
            z=np.where(np.isfinite(depth)&(depth>0),depth,1e4).astype(np.float32)
            union=np.zeros((512,512),bool)
            radius=0.
            for c in entry['cases']:
                focus,stop=c['focus_m'],c['fstop']
                band,_,R=depth_band(z,K[0,0],focus,.05/(2*stop))
                if int(band.sum())!=c['band_pixels']:
                    raise ValueError(f'Recovered legacy F2 band differs from registration {name}/{c["id"]}')
                union|=band
                radius=max(radius,float(R.max()))
            mask=cv2.dilate(union.astype(np.uint8),np.ones((5,5),np.uint8),iterations=2)>0
            extension=int(np.ceil(2*radius))+4
            bg=cv2.dilate(z,np.ones((2*extension+1,2*extension+1),np.uint8))
            rgb=legacy_rgb(name,frame)
            save_npz(path,depth=z,background_depth=bg,fill_mask=mask,rgb_srgb=display(rgb),rgb_linear=rgb,K=K)
        entries.append(dict(id=name+f'-f{frame:03d}',input_npz=str(path)))
    save_json(OUT/'legacy-F2'/'manifest.json',dict(items=entries))


def fill_entry(unit,entry,frame):
    if unit is not None:
        return entry
    name=entry['scene']
    return dict(entry,input_npz=str(OUT/'legacy-F2'/name/f'f{frame:03d}'/'inputs.npz'),
                fill=str(OUT/'legacy-F2'/'filled'/(name+f'-f{frame:03d}')/'fill.npz'))


@torch.inference_mode()
def native():
    gpu_setup(dict(training=dict(max_process_gpu_gib=5.5)))
    if sha256(FROZEN)!=A_SHA:
        raise ValueError('Registered frozen A changed')
    net=load_net(PAIR,'A').requires_grad_(False)
    started=monotonic()
    for i,(name,frame) in enumerate(all_frames(),1):
        path=native_path(name,frame)
        if not path.is_file():
            item=('B',name,ovg.TRAIN_FRAMES.index(frame))
            if name in LEGACY:
                a=legacy_inputs(name,frame)
            else:
                x,_=aligned_sample(item,'cuda')
                a=adapted(x,item,'R5',ABLATION)
            result=net(a,protect_residual=True,render_heads=False,return_features=True)
            feat=tear_features(result['features'],a['rgb'],result['depth1'].reciprocal())
            rho=result['inverse1'][0]
            values=dict(features=feat[0].half().permute(1,2,0).contiguous().cpu().numpy(),
                        depth1=result['depth1'][0].cpu().numpy(),inverse1=rho.cpu().numpy(),
                        inverse2=result['inverse2'][0].cpu().numpy(),rgb=a['rgb'][0].cpu().numpy(),
                        prior_depth=a['prior_depth'][0].cpu().numpy(),prior_conf=a['prior_conf'][0].cpu().numpy())
            if feat.shape[1]!=75 or not all(np.isfinite(v).all() for v in values.values()):
                raise ValueError(f'Nonfinite or invalid frozen A feature {name}/{frame}')
            write_arrays(path,values)
        if i%25==0 or i==len(all_frames()):
            print('A_NATIVE',i,len(all_frames()),round(monotonic()-started,1),flush=True)
    save_json(OUT/'native-receipt.json',dict(geometry_sha256=A_SHA,frames=len(all_frames()),
                  bytes=sum(p.stat().st_size for p in (OUT/'native').glob('*/*.npz')),seconds=monotonic()-started))


def edge_groups():
    start=monotonic()
    data=inventory()
    excluded=read(OUT/'tear-labels.json')['excluded']
    for name,frame in all_frames():
        if name in excluded:
            continue
        path=OUT/'edge-groups'/name/f'f{frame:03d}.npz'
        if path.is_file():
            continue
        ref=ovg.b_foreground_reference(name,frame)
        if name in data['metadata']:
            zones,_=gt_regions(ref,data['metadata'][name]['thin'])
        else:
            zones={'foreground':np.zeros_like(ref['valid']),'gap_background':np.zeros_like(ref['valid'])}
        with np.load(tear_label(name,frame)) as truth:
            status=truth['status']
        rho=1/mapped(native_path(name,frame),'depth1')
        groups,zone=tear_train.frame_masks(status,rho,zones)
        save_npz(path,groups=groups,regions=zone)
    save_json(OUT/'edge-groups.json',dict(frames=len(all_frames()),seconds=monotonic()-start))


@lru_cache(maxsize=64)
def tear_inputs(name,frame):
    # The first 64 of these same cached features also feed E-H2.
    feat=mapped(native_path(name,frame),'features')
    with np.load(OUT/'edge-groups'/name/f'f{frame:03d}.npz') as a:
        groups,region=a['groups'],a['regions']
    return feat,groups,region


@lru_cache(maxsize=64)
def tear_training_frame(name,frame):
    feat,groups,_=tear_inputs(name,frame)
    yy,xx=np.nonzero((groups==1)|(groups==4))[1:]
    return feat,groups,(yy.astype(np.int16),xx.astype(np.int16))


def train_tear():
    config=read(CONFIG)['tear']['training']
    path=OUT/'tear'
    if (path/'training.json').is_file():
        return
    data=inventory()
    held=set(data['holdout'])
    excluded=set(read(OUT/'tear-labels.json')['excluded'])
    train=[(n,f) for n in data['geometry'] if n not in held|excluded for f in FRAMES]
    hold=[(n,f) for n in data['holdout'] if n not in excluded for f in FRAMES]
    gpu_setup(dict(training=dict(max_process_gpu_gib=4.5)))
    # Reproduce the d-full v2a initialization and the crop/edge sampling policy.
    from route3_ovg_r2_train import model as constructor
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config['seed'])
        constructor('cpu')
        head=TearHead(75).cuda().to(memory_format=torch.channels_last)
    ema=deepcopy(head).eval().requires_grad_(False)
    optimizer=torch.optim.Adam(head.parameters(),lr=config['lr_start'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,config['steps'],eta_min=config['lr_end'])
    rng=np.random.default_rng(config['seed'])
    monitor_rng=np.random.default_rng(config['seed']+1)
    monitor=[train[i] for i in monitor_rng.choice(len(train),config['train_monitor_frames'],replace=False)]
    size=config['crop_size']
    batch=config['crops_per_step']
    host=torch.empty((batch,size,size,75),dtype=torch.float16,pin_memory=True)
    weights=(1.,1.,1.,2.)
    steps=config['steps']
    path.mkdir(parents=True,exist_ok=True)
    curve=[]
    start=monotonic()
    first=0
    if (path/'resume.pt').is_file():
        ck=torch.load(path/'resume.pt',map_location='cpu',weights_only=False)
        first=ck['step']
        head.load_state_dict(ck['head'])
        ema.load_state_dict(ck['ema'])
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        rng.bit_generator.state=ck['rng']
        curve=ck['curve']
    loss_sum=0.
    for step in range(first+1,steps+1):
        uses=[[] for _ in range(4)]
        for j in range(batch):
            name,frame=train[int(rng.integers(len(train)))]
            features,groups,torn=tear_training_frame(name,frame)
            bounds,edges=tear_train.sample_crop(groups,size,config['max_edges_per_group'],
                                                  (step+j)%2==0,rng,torn_pixels=torn)
            host.numpy()[j]=features[bounds]
            for group,indices in zip(uses,edges):
                group.append(indices+j*4*size*size)
        image=host.to(device='cuda',dtype=torch.float16).permute(0,3,1,2).float()
        selected=[torch.as_tensor(np.concatenate(v),device='cuda') for v in uses]
        optimizer.zero_grad(set_to_none=True)
        loss=tear_train.apply_loss(head,image,selected,weights)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'A tear loss nonfinite at {step}')
        loss.backward()
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            for a,b in zip(ema.parameters(),head.parameters()):
                a.lerp_(b,1-config['ema'])
        loss_sum+=float(loss)
        if step%100==0:
            interval=step-max(first,((step-1)//config['report_every'])*config['report_every'])
            print('A_TEAR_STEP',step,loss_sum/max(1,interval),round((monotonic()-start)/(step-first),4),flush=True)
            save_json(path/'progress.json',dict(step=step,total=steps,seconds=monotonic()-start))
        if step%config['report_every']:
            continue
        # Report on held-out TRAINING scenes, not the development scenes.
        train_metrics,_=tear_train.evaluate({'tear':ema},monitor,'training',load_frame=tear_inputs,gpu_check=lambda:0.)
        hold_metrics,_=tear_train.evaluate({'tear':ema},hold,'heldout',load_frame=tear_inputs,gpu_check=lambda:0.)
        h=hold_metrics['tear']
        row=dict(step=step,training=train_metrics['tear'],holdout=h,loss=loss_sum/(config['report_every']),seconds=monotonic()-start)
        loss_sum=0.
        curve.append(row)
        ck=path/f'step-{step:06d}.pt'
        tear_train.snapshot(dict(step=step,ema={k:v.contiguous() for k,v in ema.state_dict().items()},
                                  geometry_sha256=A_SHA),ck)
        tear_train.snapshot(dict(step=step,head=head.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),
              scheduler=scheduler.state_dict(),rng=rng.bit_generator.state,curve=curve),path/'resume.pt')
        save_json(path/'curve.json',curve)
        print('A_TEAR_HOLDOUT',step,h['at_half']['weighted_error'],flush=True)
    winner=min(curve,key=lambda x:(x['holdout']['at_half']['weighted_error'],x['step']))
    save_json(path/'training.json',dict(curve=curve,selected=winner['step'],
                  selected_holdout=winner['holdout'],geometry_sha256=A_SHA,training_frames=len(train),holdout_frames=len(hold),
                  seconds=monotonic()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


def score_edges(name,frame,field):
    _,groups,zone=tear_inputs(name,frame)
    result={}
    for i,word in enumerate(('rod','gap','other')):
        mask=zone==i
        false=(groups==2)&mask
        torn=((groups==1)|(groups==4))&mask
        result[word]=dict(false_step_edges=int(false.sum()),falsely_torn=int((false&field).sum()),
                     torn_edges=int(torn.sum()),falsely_connected=int((torn&~field).sum()))
    return result


def zero_scores(cloud,K,focus,unit,entry,frame,x,pinhole):
    center=K.new_zeros((1,2))
    fill=f2_for(unit,entry,frame,x,focus,center, version="v1")
    visible=display(raster(cloud,K,focus,center,512,512)[0].cpu().numpy())
    combined=display(raster(cloud,K,focus,center,512,512,fill)[0].cpu().numpy())
    domain=np.ones((512,512),bool)
    return dict(visible=region_sse(visible,pinhole,domain),combined=region_sse(combined,pinhole,domain))


@torch.inference_mode()
def optics(kind):
    from route3_v2data_E0_v4_optics import render
    path=OUT/kind/'evaluation'
    gpu_setup(dict(training=dict(max_process_gpu_gib=7)))
    if kind=='tear':
        step=read(OUT/'tear/training.json')['selected']
        module=TearHead(75).cuda().eval()
        module.load_state_dict(torch.load(OUT/'tear'/f'step-{step:06d}.pt',weights_only=True)['ema'])
    else:
        from route3_v2data_A_E import load_selected, native_batch, routed_prediction
        module=load_selected()
    for job in jobs():
        cohort,name,frame,unit,entry,_=job
        target=path/name/f'f{frame:03d}.json'
        if target.is_file():
            continue
        start=monotonic()
        _,x,k,ref,valid,zone,cases,skips=evaluation_data(job)
        entry=fill_entry(unit,entry,frame)
        K=x['K'].new_tensor(k)
        native=native_path(name,frame)
        z=K.new_tensor(mapped(native,'depth1'))
        rho=K.new_tensor(mapped(native,'inverse1'))
        pinhole=display(x['rgb'][0].permute(1,2,0).cpu().numpy())
        rgb=x['rgb'][0].permute(1,2,0)
        if kind=='tear':
            f=K.new_tensor(np.ascontiguousarray(mapped(native,'features').transpose(2,0,1)))[None]
            field=(module(f).sigmoid()[0]>.5).cpu().numpy()
            sub,_,_=subdivide(z.reciprocal().cpu().numpy(),field)
            if not np.array_equal(sub[...,2,2],z.reciprocal().cpu().numpy()):
                raise ValueError('Tear center inverse changed before depth conversion')
            depths=1/sub
            depths[...,2,2]=z.cpu().numpy()
            if not np.array_equal(depths[...,2,2],z.cpu().numpy()):
                raise ValueError('Tear center axial depth changed')
            options={'subpixel_depth':K.new_tensor(depths.transpose(0,2,1,3).reshape(2560,2560))}
            revised=z
            geometry=dict(edge_errors=score_edges(name,frame,field),center_exact=True)
            panel_extra=dict(tear=field.any(0))
        else:
            batch=native_batch(name,frame)
            result=routed_prediction(module,batch)
            revised=result['depth1'][0,0]
            field=None
            options={}
            from route3_v2data_A_E import measure_frame
            geometry,panel_extra=measure_frame(name,frame,unit,ref,zone,batch,result)
        eyes=torch.eye(4,device=K.device,dtype=K.dtype)
        cloud_a=pixel_layer(rgb,z,K,eyes)
        cloud_new=pixel_layer(rgb,revised,K,eyes,**options)
        rows=[]
        pictures={}
        anchor=read(PAIR/'evaluation/A'/name/f'f{frame:03d}'/'report.json')
        baseline={(r['case'],r['focus_mode']):r for r in anchor['rows']}
        parity=[]
        for case,subject,truth,support,region,gt in cases:
            za=p2_focus(z.cpu().numpy(),subject)
            zp=p2_focus(revised.cpu().numpy(),subject)
            if kind=='tear' and za!=zp:
                raise ValueError('Tear changed P focus')
            stop=case['fstop']
            offsets=aperture_disk(64,.05/(2*stop),device=K.device,dtype=K.dtype)
            optics_masks={region:support,'boundary_2px':ref['edge2']}
            for mode in ('P','G'):
                images={}
                scores={}
                focus_a=za if mode=='P' else gt
                focus_new=zp if mode=='P' else gt
                for arm,cloud,focus in (('A',cloud_a,focus_a),(kind,cloud_new,focus_new)):
                    fill=f2_for(unit,entry,frame,x,focus,offsets, version="v1")
                    image=render(cloud,None,K,focus,offsets,fill)[0]
                    scores[arm]={k:region_sse(image,truth,v) for k,v in optics_masks.items()}
                    scores[arm]['zero']=zero_scores(cloud,K,focus,unit,entry,frame,x,pinhole)
                    images[arm]=image
                archived=baseline[case['id'],mode]
                a_score=scores['A'][region]
                if a_score['pixels']!=archived['pixels'] or focus_a!=archived['focus_m']:
                    raise ValueError(f'Frozen A comparison support/focus mismatch {name}/{case["id"]}/{mode}')
                if a_score['pixels']:
                    delta=abs(pool([a_score])['psnr']-archived['psnr'])
                    if delta>.01:
                        raise ValueError(f'Frozen A optical archive differs by {delta} dB {name}/{case["id"]}/{mode}')
                    parity.append(delta)
                rows.append(dict(case=case['id'],stop=stop,focus_index=case['focus_index'],mode=mode,
                          A_focus=focus_a,new_focus=focus_new,gt_focus=gt,scores=scores))
                if frame==30 and stop==1.4 and name.split('-')[1] in ('003','004','005','008'):
                    key=('near' if case['focus_index']==0 else 'far')+'/'+mode
                    pictures.update({key+'/A':images['A'],key+'/new':images[kind],key+'/truth':truth,
                                     key+'/support':support})
        if pictures:
            save_npz(target.with_suffix('.npz'),**pictures,**panel_extra,A=z.cpu().numpy(),
                     new=revised.cpu().numpy(),gt=ref['gt'])
        save_json(target,dict(scene=name,frame=frame,cohort=cohort,rows=rows,geometry=geometry,skips=skips,
                        baseline_parity=dict(scored_cases=len(parity),max_delta_db=max(parity,default=0.)),
                        seconds=monotonic()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
        print('A_MODULE_EVAL',kind,name,frame,round(monotonic()-start,2),flush=True)


def make_panels(kind):
    root=OUT/kind
    files=sorted((root/'evaluation').glob('development-*/f030.npz'))
    files.sort(key=lambda p:(p.parent.name.split('-')[1]!='005',p.parent.name))
    result=[]
    for path in files:
        name=path.parent.name
        slug=name.split('-')[1]
        with np.load(path) as a:
            crop=largest_error_crop(a['far/G/new'],a['far/G/truth'],a['far/G/support'])
            maximum=float(np.quantile(1/a['gt'][np.isfinite(a['gt'])&(a['gt']>0)],.99))
            dep=[image_scalar(1/np.maximum(a[k],1e-6),maximum,cv2.COLORMAP_VIRIDIS)
                 for k in ('gt','A','new')]
            color=np.zeros((512,512,3),np.float32)
            if kind=='E':
                color[a['mask']]=[.22,.22,.22]
                color[a['wall_rescued']]=[.1,.9,.1]
                color[a['rod_harmed']]=[1.,.1,.1]
                overlay=rgb_image(color)
            else:
                overlay=image_scalar(a['tear'].astype(np.float32),1.,cv2.COLORMAP_VIRIDIS)
            rows=[('原生逆深度与全图修正标记',[*dep,overlay]),
                  ('同一放大框的逆深度与修正标记',[v.crop(crop) for v in (*dep,overlay)])]
            for focus in ('P','G'):
                images=[rgb_image(a[f'far/{focus}/{k}']).crop(crop) for k in ('truth','A','new')]
                errors=[image_scalar(np.abs(a[f'far/{focus}/{k}']-a[f'far/{focus}/truth']).mean(-1),
                           .25,cv2.COLORMAP_INFERNO).crop(crop) for k in ('truth','A','new')]
                rows.append((f'{focus} 远焦',images+[overlay.crop(crop)]))
                rows.append((f'{focus} RGB误差 0–0.25',errors+[None]))
            target=root/'panels'/f'dev{slug}-f030.png'
            draw_grid(target,name,('GT','A',kind,'绿救回墙 / 红误改杆' if kind=='E' else '撕裂预测'),rows)
            result.append(str(target.relative_to(root)))
    return result


def report(kind):
    path=OUT/kind
    files=[read(p) for p in sorted((path/'evaluation').glob('*/*.json'))]
    if len(files)!=54:
        raise RuntimeError(f'Expected 54 evaluation frames {kind}, got {len(files)}')
    bins=defaultdict(lambda:defaultdict(dict))
    zeros=defaultdict(lambda:defaultdict(list))
    edges=defaultdict(Counter)
    zero_modes=defaultdict(lambda:defaultdict(list))
    frames={}
    severe=defaultdict(set)
    for f in files:
        s=f['scene']
        frames[s+'/'+str(f['frame'])]=f['geometry']
        for k,v in f['geometry'].get('edge_errors',{}).items():
            edges[(f['cohort'],k)].update(v)
        for row in f['rows']:
            identity=(s,row['case'])
            for arm,scores in row['scores'].items():
                for reg,score in scores.items():
                    if reg=='zero':
                        for unit,v in score.items():
                            zeros[f['cohort']][arm+'/'+unit].append(v)
                            zero_modes[f"{f['cohort']} f/{row['stop']:g} {row['mode']}"][arm+'/'+unit].append(v)
                        continue
                    key=(f['cohort'],f"f/{row['stop']:g}",row['mode'],row['focus_index'],reg)
                    bins[key][arm][identity]=score
            if row['mode']=='P' and row['stop']==1.4 and f['cohort']=='development':
                for arm,focus in (('A',row['A_focus']),(kind,row['new_focus'])):
                    if abs(focus/row['gt_focus']-1)>.25:
                        severe[arm].add('/'.join(identity))
    tables={' '.join(map(str,k)):dict(A=pool(v['A'].values()),new=pool(v[kind].values()),
                                  pair=contrast(v[kind],v['A'])) for k,v in bins.items()}
    floors={c:{k:dict(pool(v),passed=sum(pool([r])['psnr']>=(50 if k.endswith('/visible') else 60) for r in v),
                      evaluated=len(v)) for k,v in q.items()} for c,q in zeros.items()}
    for cohort in ('development','legacy'):
        total=Counter()
        for (c,zone),value in list(edges.items()):
            if c==cohort:
                total.update(value)
        if total:
            edges[cohort,'all_edges']=total
    edge_summary={' '.join(k):dict(v,false_step_error=v['falsely_torn']/max(1,v['false_step_edges']),
                         false_link_error=v['falsely_connected']/max(1,v['torn_edges'])) for k,v in edges.items()}
    zero_table={c:{k:dict(pool(v),passed=sum(pool([r])['psnr']>=(50 if k.endswith('/visible') else 60) for r in v),
                      evaluated=len(v)) for k,v in q.items()} for c,q in zero_modes.items()}
    result=dict(geometry_sha256=A_SHA,arm=kind,training=read(path/'training.json') if kind=='tear' else read(path/'E-H2/training.json'),
                tables=tables,zero=floors,zero_by_mode=zero_table,edge_errors=edge_summary,frame_geometry=frames,
                panels=make_panels(kind),
                frozen_A_parity=dict(scored_cases=sum(f['baseline_parity']['scored_cases'] for f in files),
                    max_delta_db=max(f['baseline_parity']['max_delta_db'] for f in files)),
                label_reuse=read(OUT/'tear-labels.json'),
                storage=dict(shared_native_bytes=read(OUT/'native-receipt.json')['bytes']),
                severe=dict(new=sorted(severe[kind]-severe['A']),rescued=sorted(severe['A']-severe[kind])),
                frames=len(files),skipped=[x for r in files for x in r['skips']],
                evaluation_seconds=sum(r['seconds'] for r in files))
    if kind=='E':
        from route3_v2data_A_E import aggregate_depth
        result['depth']=aggregate_depth(files)
        result['storage'].update(local_window_bytes=read(OUT/'E/windows-receipt.json')['bytes'],
                                 logical_new_bytes_before_cleanup=sum(x.stat().st_size for x in OUT.rglob('*') if x.is_file()))
        pair_rows=result['depth']['rod_gap_pairs']
        improved_pairs=any(v['E']['correct_rate']>v['A']['correct_rate'] for v in pair_rows.values())
        p=tables['development f/1.4 P 1 far_recoverable']
        g=tables['development f/1.4 G 1 far_recoverable']
        result['interpretation']=dict(only_focus_improvement=p['new']['psnr']>p['A']['psnr'] and
                  g['new']['psnr']<=g['A']['psnr'] and not improved_pairs,rod_gap_pair_improved=improved_pairs)
        result['edge_note']='Module one retains V0 without learned tear predictions; edge-depth separation is recorded separately.'
    save_json(RECORDS/f'route3-v2data-A-{kind}-2026-12-07.json',result)
    lines=['# 怎么读','','A 为冻结几何加 F2。新臂独立与 A 比较，PSNR 合并使用共同像素的 SSE。配对列为逐场景中位和正负数。',
           '', '| 数据 / 光圈 / 对焦 / 区域 | A | 新臂 | 中位差 / 正负数 |','|---|---:|---:|---:|']
    for k,v in sorted(tables.items()):
        q=v['pair']
        lines.append(f'| {k} | {v["A"]["psnr"]:.3f} | {v["new"]["psnr"]:.3f} | {q["median_db"]:+.3f} / {q["positive"]}/{q["negative"]} |')
    lines+=['','## 图像','',*[f'- [{p}]({p})' for p in result['panels']]]
    if kind=='E' and result['interpretation']['only_focus_improvement']:
        lines+=['','判读为改善了对焦。G 远焦和杆缝配对未提高。']
    (path/'汇总.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save_json(path/'summary.json',result)


def main():
    import sys
    actions={'labels':labels,'native':native,'edge-groups':edge_groups,'train-tear':train_tear,
             'eval-tear':lambda:optics('tear'),'report-tear':lambda:report('tear'),'legacy-background':restore_legacy_background,
             'eval-E':lambda:optics('E'),'report-E':lambda:report('E')}
    actions[sys.argv[1]]()


if __name__=='__main__':
    main()
