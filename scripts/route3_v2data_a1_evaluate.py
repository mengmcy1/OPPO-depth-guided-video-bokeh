"""Run A1's locked A/B comparison with common masks and F2/S2 references."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch

import route3_v2data_prior_metrics as metrics
import route3_v2data_stage1_visualize as gallery
from route3_ovg_subpixel import save_json, save_npz
from route3_v2data_a1 import (CandidateScorer, OUT, STEPS, candidates, neighboring, raw_candidate, routed_indices)
from route3_v2data_B_inputs import library_unit_paths, supervision
from route3_v2data_B_batch import sha256
from route3_v2data_da3_pose_audit import OUT as BLIND_OUT, PAIR
from route3_v2data_da3_pose_correction import set_scale
from route3_v2data_E_labels import inverse, stats
from route3_v2data_E0_v4_optics import render
from route3_v2data_ffgs_report import contrast, draw_grid, image_scalar, pool
from route3_v2data_hidden_color_purity import placed
from route3_v2data_hidden_color_sources import SceneEvidence, read_witnesses, substitute_variants, witness_path
from route3_v2data_optics import hidden_parents, ray_fields
from route3_v2data_prior_ablation import adapted, read
from route3_v2data_stage1_da3_farhyp import ABLATION, RECORD as PAIR_RECORD
from route3_v2data_stage1_da3_farhyp_eval import checkpoint, load_net, paired_rods
from route3_v2data_stage1_evaluate import p2_focus
from route3_v2data_stage2_eval import f2_for
from src.aperture_renderer import aperture_disk
from src.ovg_a1 import apply_candidates, routing
from src.ovg_optics import fixed_visible_surfels


RECORD=PAIR_RECORD.with_name(OUT.name+'.json')
ARMS=('A','A1')
EXCLUDE=('004','010','014')
PANEL=('003','004','005','006','008')


def derive_witness(task):
    unit,frame,case,evidence=task
    dest=OUT/'s2-witnesses'/unit.name/(case['id']+'.npz')
    if dest.is_file():
        return
    spec=dict(tiers='B',unit=unit,frame=frame,focus=case['focus_m'],fstop=case['fstop'],label=None)
    rays=ray_fields(spec)
    p=hidden_parents(spec,rays,{'gt':np.zeros((512,512),np.float32)})
    if p is None or not len(p['depth']):
        save_npz(dest,uv=np.empty((0,2),np.float32),depth=np.empty(0,np.float32),recoverable=np.empty(0,bool),
                 colors_linear=np.empty((0,3),np.float32),rgb=np.empty((0,3),np.float32),keep=np.empty(0,bool))
        return
    p,variants,*_=substitute_variants(evidence,unit,unit.name,frame,case,parents=p,rays=rays)
    rgb,keep=variants['S2@0.90']
    save_npz(dest,**p,rgb=rgb,keep=keep)


def prepare_scene_witness(scene):
    cv2.setNumThreads(1)
    jobs=[j for j in metrics.jobs() if j[1]==scene]
    unit=jobs[0][3]
    evidence=SceneEvidence(unit,scene)
    for _,_,frame,_,_,cases in jobs:
        for case in cases:
            if case['fstop']!=2.:
                continue
            # Preserve the historical case exclusions and shared scoring masks.
            support=PAIR/'optical-support'/scene/f'f{frame:03d}.npz'
            with np.load(support) as a:
                if case['id']+'/focus' not in a:
                    continue
            derive_witness((unit,frame,case,evidence))
    print('A1_S2',scene,flush=True)


def prepare_witnesses():
    scenes=[p.name for p in library_unit_paths('dev')]
    with ProcessPoolExecutor(max_workers=4) as worker:
        list(worker.map(prepare_scene_witness,scenes))


def witness(unit,scene,case):
    path=witness_path(scene,case)
    if path.is_file():
        p,v,*_=read_witnesses(scene,case)
        return p,*v['S2@0.90']
    if unit is None:
        companion=dict(case,id=case['id'].replace('-N2','-N1.4'))
        p,v,*_=read_witnesses(scene,companion)
        return p,*v['S2@0.90']
    with np.load(OUT/'s2-witnesses'/scene/(case['id']+'.npz')) as a:
        p={k:a[k] for k in ('uv','depth','recoverable','colors_linear')}
        return p,a['rgb'],a['keep']


def infer(scorer,net,x,item,config,mode,scale):
    core=net(x,protect_residual=True,render_heads=False)
    other=neighboring(item,x,mode=mode,scale=scale)
    raw=raw_candidate(item,x,mode=mode)
    routed,known=routing(x,config['routing'])
    idx=routed_indices(routed)
    accept=torch.zeros_like(routed).flatten()
    winner=torch.zeros_like(core['depth1']).flatten()
    if len(idx):
        v=candidates(scorer,x,other,core,raw,config['routing'],config['margins'],idx)
        changed,yes=apply_candidates(core,idx,v,enabled=True)
        accept[idx]=yes
        winner[idx]=v['z'].gather(1,v['winner'][:,None])[:,0]
    else:
        changed=core
    for field in ('depth1','inverse1'):
        if not torch.equal(core[field].flatten()[~accept],changed[field].flatten()[~accept]):
            raise ValueError('Trained A1 changed a rejected pixel')
    def array(a): return a.reshape(routed.shape[-2:]).cpu().numpy()
    return (core,changed),dict(routed=array(routed),known=array(known),accepted=array(accept),winner=array(winner),
                               raw_candidates=0 if raw is None else int((raw>0).sum()))


def depth_scores(unit,frame,ref,masks,predictions,route):
    gt=ref['gt']
    before,after=(p['depth1'][0].cpu().numpy() for p in predictions)
    finite=ref['valid'] & np.isfinite(gt) & (gt>0)
    error=[inverse(z)-inverse(gt) for z in (before,after)]
    corr=[(np.abs(z-gt)<=.10*gt)&finite for z in (before,after)]
    out={}
    for key,zone in (('rod',masks['rod']),('gap',masks['gap'])):
        for status,valid in (('valid',route['known']),('missing',~route['known'])):
            area=zone&valid
            routed=area&route['routed']
            accepted=area&route['accepted']
            out[key+'/'+status]=dict(pixels=int(area.sum()),routed=int(routed.sum()),
                  winner_correct=int((routed&(route['winner']>0)&(np.abs(route['winner']-gt)<=.1*gt)).sum()),
                  accepted=int(accepted.sum()),accepted_correct=int((accepted&corr[1]).sum()))
    scores=dict(branch=out,accepted=int(route['accepted'].sum()),routed=int(route['routed'].sum()),
                rejected_exact=True,raw_candidates=route['raw_candidates'])
    slug=unit.name.split('-')[1] if unit is not None else ''
    roi={}
    if unit is not None:
        labels=supervision(unit,frame,('alpha','valid_alpha','depth1','depth2','valid_dual'))
        mix=finite & labels['valid_alpha'] & (labels['alpha']>0) & (labels['alpha']<1) & route['accepted']
        scores['mixed']=dict(accepted=int(mix.sum()),corrected=int((mix&~corr[0]&corr[1]).sum()),
                             harmed=int((mix&corr[0]&~corr[1]).sum()))
        if slug=='003':
            roi['small_gap_dual']=finite&labels['valid_dual']&(labels['depth2']<=1.15*labels['depth1'])
        if slug=='008' and frame==30:
            z=np.zeros(gt.shape,bool)
            z[246:270,222:240]=True
            roi['lamp_corner_f030']=z&finite&np.isin(ref['object_id'],ref['foreground'])
        if slug in ('004','005'):
            scores['rod_gap_pairs']={a:paired_rods(ref,masks,inverse(z)) for a,z in zip(ARMS,(before,after),strict=True)}
    zones=dict(masks,**roi)
    scores['roi']={a:{k:stats([err[m]]) for k,m in roi.items()} for a,err in zip(ARMS,error,strict=True)}
    arrays={f'{a}/{k}':err[m] for a,err in zip(ARMS,error,strict=True) for k,m in zones.items()}
    wall=masks['gap']
    if unit is not None:
        with np.load(unit/'labels/scene-geometry.npz') as geometry:
            walls=geometry['object_ids'][geometry['object_names']=='background_wall']
        wall=wall & np.isin(ref['object_id'],walls)
    gained=finite & ~corr[0] & corr[1] & route['accepted'] & wall
    harmed=finite & corr[0] & ~corr[1] & route['accepted'] & masks['rod']
    pictures=dict(gt=gt,old=before,depth=after,valid=finite,accepted=route['accepted'],gained=gained,harmed=harmed)
    return scores,arrays,pictures


def f2_and_s2(scene,frame,unit,entry,work,K,x,ref,predictions,case_mask,*,arms=ARMS):
    case,subject,truth,support,region,gt_focus=work
    stop=case['fstop']
    offsets=aperture_disk(64,.05/(2*stop),device=K.device,dtype=K.dtype)
    p,rgb,keep=witness(unit,scene,case)
    rows=[]
    pictures={}
    for arm,pred in zip(arms,predictions,strict=True):
        z=pred['depth1'][0]
        cloud=fixed_visible_surfels(pred,dict(x,K=K[None]))
        hidden=placed(p,unit,scene,frame,ref,z,z,K,color=rgb,support=keep) if keep.any() else None
        own=p2_focus(z.cpu().numpy(),subject)
        for mode,focus in (('P',own),('G',gt_focus)):
            if focus is None:
                raise ValueError(f'No finite P focus on {scene}/{case["id"]}/{arm}')
            fill=f2_for(unit,entry,frame,dict(x,K=K[None]),focus,offsets, version="v1")
            base=render(cloud,None,K,focus,offsets,fill)[0]
            colored=base if hidden is None else render(cloud,hidden,K,focus,offsets,fill)[0]
            rows.append(dict(arm=arm,focus=mode,focus_m=focus,gt_focus=gt_focus,stop=stop,
                region=region,focus_index=case['focus_index'],case=case['id'],
                F2=metrics.region_sse(base,truth,support),S2=metrics.region_sse(colored,truth,support)))
            if case_mask:
                pictures[f'{arm}/{mode}/F2']=base
                pictures[f'{arm}/{mode}/S2']=colored
                pictures['truth']=truth
                pictures['mask']=support
    return rows,pictures


def eval_data(net,scorer,job,config,mode):
    cohort,scene,frame,unit,entry,_=job
    src=PAIR/'optical-support'/scene/f'f{frame:03d}.npz'
    if not src.is_file():
        raise FileNotFoundError(f'Missing immutable optical support for {scene}/{frame}')
    item,x,k,ref,valid,masks,cases,skip=metrics.area_data(job,PAIR)
    K=x['K'].new_tensor(k)
    scale=1.
    observed=x
    fmt='R5'
    if mode=='estimated':
        scale=read(BLIND_OUT/'blind-scales.json')[scene]['multiplier']
        fmt='R6'
    x=adapted(x,item,fmt,ABLATION)
    if mode=='estimated':
        x=set_scale(x,scale)
    predictions,route=infer(scorer,net,x,item,config,mode,scale)
    scores,arrays,pictures=depth_scores(unit,frame,ref,masks,predictions,route)
    rows=[]
    is_panel=(unit is not None and scene.split('-')[1] in PANEL and frame==30 and mode=='provided')
    timing=monotonic()
    for case in cases:
        if mode=='estimated':
            plan,subject,truth,support,region,gt_focus=case
            if plan['fstop']!=1.4:
                continue
            z=predictions[1]['depth1'][0]
            focus=p2_focus(z.cpu().numpy(),subject)
            offsets=aperture_disk(64,.05/(2*1.4),device=K.device,dtype=K.dtype)
            fill=f2_for(unit,entry,frame,observed,focus,offsets, version="v1")
            displayed=render(fixed_visible_surfels(predictions[1],observed),None,K,focus,offsets,fill)[0]
            rows.append(dict(arm='A1',focus='P',focus_m=focus,gt_focus=gt_focus,stop=1.4,
                             region=region,focus_index=plan['focus_index'],case=plan['id'],
                             F2=metrics.region_sse(displayed,truth,support)))
            continue
        detailed=is_panel and case[0]['fstop']==1.4 and case[0]['focus_index']==1
        evaluated,panel=f2_and_s2(scene,frame,unit,entry,case,K,observed,ref,predictions,detailed)
        rows.extend(evaluated)
        pictures.update(panel)
    folder=OUT/'evaluations'/mode/scene/f'f{frame:03d}'
    save_npz(folder/'errors.npz',**arrays)
    if is_panel:
        pictures['da3']=inverse(x['prior_depth'][0,1].cpu().numpy())
        save_npz(folder/'panel.npz',**pictures)
    save_json(folder/'results.json',dict(scene=scene,frame=frame,cohort=cohort,mode=mode,rows=rows,
                diagnostics=scores,skips=skip,render_seconds=monotonic()-timing))


@torch.inference_mode()
def evaluate(mode='both',only=()):
    metrics.gpu_setup(dict(training=dict(max_process_gpu_gib=12)))
    torch.set_num_threads(2)
    config=read(OUT/'config.json')
    checkpoint=OUT/'checkpoints'/f'step-{STEPS:06d}.pt'
    scorer=CandidateScorer().cuda().eval()
    scorer.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True)['ema'])
    net=load_net(PAIR,'A').requires_grad_(False)
    for which in (('provided','estimated') if mode=='both' else (mode,)):
        for job in metrics.jobs():
            _,scene,frame,unit,*_=job
            if (which=='estimated' and unit is None) or (only and f"{scene.split('-')[1]}/{frame}" not in only):
                continue
            folder=OUT/'evaluations'/which/scene/f'f{frame:03d}'
            if (folder/'results.json').is_file():
                continue
            torch.cuda.reset_peak_memory_stats()
            start=monotonic()
            eval_data(net,scorer,job,config,which)
            torch.cuda.synchronize()
            save_json(folder/'runtime.json',dict(seconds=monotonic()-start,
                       peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
            print('A1_EVAL',which,scene,frame,round(monotonic()-start,2),flush=True)


def pair_tables(receipts, include):
    groups=defaultdict(lambda:{'A':{},'A1':{}})
    for folder,data in receipts:
        if not include(data):
            continue
        scene=data['scene']
        for r in data['rows']:
            for kind in ('F2','S2'):
                key=f"f/{r['stop']:g} {r['focus']} {r['region']} {kind}"
                groups[key][r['arm']][scene,r['case']]=r[kind]
    result={}
    for key, value in groups.items():
        base,test=value['A'],value['A1']
        if base.keys()!=test.keys() or any(base[k]['pixels']!=test[k]['pixels'] for k in base):
            raise ValueError(f'A1 optical support mismatch in {key}')
        result[key]=dict(A=pool(base.values()),A1=pool(test.values()),paired=contrast(test,base))
    return result


def estimated_tables(receipts):
    test,base=(defaultdict(dict) for _ in range(2))
    for _,data in receipts:
        scene,frame=data['scene'],data['frame']
        old=read(BLIND_OUT/'evaluation/A_blind'/scene/f'f{frame:03d}'/'report.json')['rows']
        for r in old:
            if r['focus_mode']=='P' and r['fstop']==1.4:
                base[r['region']][scene,r['case']]=r
        for r in data['rows']:
            test[r['region']][scene,r['case']]=r['F2']
    result={}
    for region in base:
        a,b=base[region],test[region]
        if a.keys()!=b.keys() or any(a[k]['pixels']!=b[k]['pixels'] for k in a):
            raise ValueError('A1 blind result does not share the released A support')
        result[region]=dict(A=pool(a.values()),A1=pool(b.values()),paired=contrast(b,a))
    return result


def verify_archived_a(receipts):
    max_db,n=0.,0
    for _,data in receipts:
        old=read(PAIR/'evaluation/A'/data['scene']/f"f{data['frame']:03d}"/'report.json')
        anchor={(r['case'],r['focus_mode']):r for r in old['rows']}
        for row in data['rows']:
            if row['arm']!='A':
                continue
            base=anchor[row['case'],row['focus']]
            score=row['F2']
            if base['pixels']!=score['pixels'] or base['focus_m']!=row['focus_m']:
                raise ValueError(f"Frozen A support or focus changed for {data['scene']}/{row['case']}")
            if base['pixels']:
                max_db=max(max_db,abs(base['psnr']-score['psnr']))
                n+=1
    if max_db>1e-5:
        raise ValueError('The frozen A render changed under A1 qualification')
    return dict(scored_cases=n,maximum_absolute_delta_db=max_db)


def depth_summary(receipts):
    errors=defaultdict(list)
    by_scene=defaultdict(lambda:defaultdict(list))
    branch=defaultdict(Counter)
    mixed=Counter()
    pairs=defaultdict(lambda:defaultdict(Counter))
    severe=defaultdict(dict)
    rejected_exact=True
    for folder,data in receipts:
        if data['cohort']!='development':
            continue
        d=data['diagnostics']
        rejected_exact &= d['rejected_exact']
        mixed.update(d['mixed'])
        for key,counts in d['branch'].items():
            branch[key].update(counts)
        for a,v in d.get('rod_gap_pairs',{}).items():
            pairs[data['scene']][a].update(v)
        with np.load(folder/'errors.npz') as a:
            for key in a.files:
                errors[key].append(a[key])
                by_scene[data['scene']][key].append(a[key])
        for r in data['rows']:
            if r['focus']!='P' or r['stop']!=1.4:
                continue
            relative=abs(r['focus_m']/r['gt_focus']-1.)
            if relative>.25:
                severe[r['arm']][f"{data['scene']}/{r['case']}"]=dict(relative=relative,P_m=r['focus_m'],G_m=r['gt_focus'])
    return dict(regions={k:stats(v) for k,v in errors.items()},
                scene_regions={s:{k:stats(v) for k,v in c.items()} for s,c in by_scene.items()},
                branch={k:dict(v) for k,v in branch.items()},mixed=dict(mixed),
                rod_gap_pairs={s:{a:dict(v,correct_rate=v['correct']/max(1,v['pairs']),
                          rod_to_back_rate=v['rod_to_back']/max(1,v['pairs']),
                          gap_to_front_rate=v['gap_to_front']/max(1,v['pairs'])) for a,v in arms.items()} for s,arms in pairs.items()},
                severe=dict(severe),rescued_severe=sorted(severe['A'].keys()-severe['A1'].keys()),
                new_severe=sorted(severe['A1'].keys()-severe['A'].keys()), rejected_exact=rejected_exact)


def roi_image(z,depth_limit):
    return image_scalar(np.where(np.isfinite(z),z,0.),depth_limit,cv2.COLORMAP_VIRIDIS)


def make_panel(folder,scene):
    with np.load(folder/'panel.npz') as r:
        data={k:r[k] for k in r.files}
    worst=gallery.largest_error_crop(data['A1/G/S2'],data['truth'],data['mask'])
    if scene.startswith('development-005-') and data['gained'].any() and data['harmed'].any():
        from scipy.ndimage import distance_transform_edt
        d,nearest=distance_transform_edt(~data['gained'],return_indices=True)
        y,x=np.unravel_index(np.argmin(np.where(data['harmed'],d,np.inf)),d.shape)
        gy,gx=nearest[:,y,x]
        w=min(512,max(96,int(max(abs(x-gx),abs(y-gy))+24)))
        x0=int(np.clip((x+gx-w)//2,0,512-w))
        y0=int(np.clip((y+gy-w)//2,0,512-w))
        worst=(x0,y0,x0+w,y0+w)
    gt,base,depth=data['gt'],data['old'],data['depth']
    scale=float(np.quantile(inverse(gt)[data['valid']],.995))
    classification=np.zeros((*gt.shape,3),np.float32)
    classification[data['gained']]=[.12,1.,.25]
    classification[data['harmed']]=[1.,.10,.18]
    first=[roi_image(z,scale) for z in (inverse(gt),data['da3'],inverse(base),inverse(depth))]
    first += [image_scalar(data['accepted'].astype(np.float32),1.,cv2.COLORMAP_VIRIDIS),gallery.rgb_image(classification)]
    secondary=[None,None,*[image_scalar(np.abs(inverse(z)-inverse(gt)),.3,cv2.COLORMAP_INFERNO) for z in (base,depth)],None,None]
    sources=['truth','A/P/S2','A1/P/S2','A/G/S2','A1/G/S2','A1/P/F2']
    path=OUT/'panels'/f'dev{scene.split("-")[1]}-f030.png'
    draw_grid(path,f"dev{scene.split('-')[1]} f030 · 深度与采纳",('真值','DA3','A','A1','采纳','绿救回墙／红误改杆'),
              [('同一裁剪 · 原始逆深度', [im.crop(worst) for im in first]),
               ('逆深度误差 0–0.3',[im.crop(worst) if im is not None else None for im in secondary])])
    optical=path.with_name(path.stem+'-optics.png')
    images=[gallery.rgb_image(data[key]).crop(worst) for key in sources]
    errors=[image_scalar(np.abs(data[key]-data['truth']).mean(-1),.25,cv2.COLORMAP_INFERNO).crop(worst) for key in sources]
    draw_grid(optical,f"dev{scene.split('-')[1]} f030 · 远焦成片",('真值','A P S2','A1 P S2','A G S2','A1 G S2','A1 P F2'),
              [('同一裁剪',images),('RGB 误差 0–0.25',errors)])
    paths=[path,optical]
    if scene.startswith('development-005-'):
        from PIL import Image
        joint=path.with_name(path.stem+'-wall-rod-overview.png')
        with Image.open(path) as top, Image.open(optical) as bottom:
            canvas=Image.new('RGB',(top.width,top.height+bottom.height))
            canvas.paste(top,(0,0))
            canvas.paste(bottom,(0,top.height))
            canvas.save(joint)
        paths.insert(0,joint)
    return [str(p.relative_to(OUT)) for p in paths]


def training_report():
    with (OUT/'train-steps.jsonl').open() as f:
        rows=[json.loads(line) for line in f]
    # On resume use the final receipt for any batch between checkpoints.
    unique={r['step']:r for r in rows}
    if set(unique)!=set(range(1,STEPS+1)):
        raise ValueError('A1 training receipts do not cover the complete 10k')
    curve=[]
    for end in range(500,STEPS+1,500):
        part=[unique[i] for i in range(end-499,end+1)]
        scored=sum(r['scored'] for r in part)
        curve.append(dict(through=end,scored=scored,accepted=sum(r['adopted'] for r in part),
                          acceptance=sum(r['adopted'] for r in part)/max(1,scored),
                          mean_loss=float(np.mean([r['loss'] for r in part]))))
    run=read(OUT/'progress.json')
    return dict(**run,acceptance_curve=curve)


def plot_acceptance(train):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=train['acceptance_curve']
    fig,ax=plt.subplots(figsize=(8,3.5),layout='constrained')
    ax.plot([r['through'] for r in rows],[100*r['acceptance'] for r in rows],marker='o')
    ax.set(xlabel='Training step',ylabel='Accepted / scored (%)',ylim=(0,100))
    ax.grid(alpha=.25)
    path=OUT/'acceptance-curve.png'
    fig.savefig(path,dpi=150)
    plt.close(fig)
    return path.name


def report():
    def receipts(mode):
        return [(p.parent,read(p)) for p in sorted((OUT/'evaluations'/mode).glob('*/*/results.json'))]
    given,estimated=receipts('provided'),receipts('estimated')
    if len(given)!=54 or len(estimated)!=45:
        raise ValueError(f'Incomplete A1 receipts: given {len(given)}, estimated {len(estimated)}')
    output={
        'development':pair_tables(given,lambda x:x['cohort']=='development'),
        'without_004_010_014':pair_tables(given,lambda x:x['cohort']=='development' and x['scene'].split('-')[1] not in EXCLUDE),
        'legacy':pair_tables(given,lambda x:x['cohort']=='legacy'),
        'estimated':estimated_tables(estimated),
    }
    parity=verify_archived_a(given)
    highlighted={slug:pair_tables(given,lambda x:x['cohort']=='development' and x['scene'].split('-')[1]==slug)
                 for slug in EXCLUDE}
    depth=depth_summary(given)
    panels=[p for folder,r in given if r['frame']==30 and (folder/'panel.npz').is_file()
            for p in make_panel(folder,r['scene'])]
    # Put the requested dev005 wall/rod replacement graphic first.
    panels.sort(key=lambda p:('wall-rod-overview' not in p,p.endswith('-optics.png'),p))
    timing=[read(folder/'runtime.json') for folder,_ in (*given,*estimated)]
    train=training_report()
    train['acceptance_plot']=plot_acceptance(train)
    qualification=read(OUT/'qualification.json')
    config=read(OUT/'config.json')
    # Keep runtime absolute paths in local artifacts only.
    public_config={k:v for k,v in config.items() if k!='calibration_items'}
    public_config['calibration_items']=[(t,k if t=='B' else Path(k).parent.name,f)
                                        for t,k,f in config['calibration_items']]
    public_config['fallback_sha256']=sha256(checkpoint(PAIR,'A'))
    public_config['a1_sha256']=sha256(OUT/'checkpoints'/f'step-{STEPS:06d}.pt')
    public_qual=dict(qualification,batches={t:{k:v for k,v in r.items() if k!='item'}
                                            for t,r in qualification['batches'].items()})
    result=dict(optics=output,highlighted=highlighted,baseline_parity=parity,depth=depth,
                training=train,config=public_config,smoke=public_qual,panels=panels,
                runtime=dict(total_seconds=sum(r['seconds'] for r in timing),
                    peak_reserved_gib=max(r['peak_reserved_gib'] for r in timing)))
    save_json(RECORD,result)
    save_json(OUT/'summary.json',result)
    lines=['# A1 冻结兜底与全分辨率候选', '', '## 怎么读', '',
           'A 是冻结的 1b 30k EMA，A1 在采纳像素覆盖最终可见深度。P 各自对焦，G 固定真值焦距，使用原始米制深度。'
           'F2 是固定背景回退，S2 用支持覆盖率 ≥0.90 的源视图线性 RGB 中位数换色，证据不足退回 F2。'
           'f/2 的 B 标签重新按保存网格追踪 K16，旧档沿用原场景的 S2 父点参照。'
           '比较列给出逐场景配对 PSNR 中位数和正负场景数。', '', '## 成片', '']
    for group in ('development','without_004_010_014','legacy','estimated'):
        lines.extend([f'### {group}', '', '| 配置 | A dB | A1 dB | 配对中位 dB | +／− |','|---|---:|---:|---:|---:|'])
        for tag,row in output[group].items():
            a,b,v=row['A']['psnr'],row['A1']['psnr'],row['paired']
            if a is not None and b is not None:
                lines.append(f"| {tag} | {a:.2f} | {b:.2f} | {v['median_db']:+.2f} | {v['positive']}／{v['negative']} |")
        lines.append('')
    lines+=['### 三个标注场景的远焦', '', '| 场景 | f/1.4 P F2 | f/1.4 P S2 | f/1.4 G F2 | f/1.4 G S2 |',
            '|---|---:|---:|---:|---:|']
    for slug,values in highlighted.items():
        cells=[]
        for mode in ('P','G'):
            for channel in ('F2','S2'):
                v=values[f'f/1.4 {mode} far_recoverable {channel}']
                cells.append(f"{v['A']['psnr']:.2f} → {v['A1']['psnr']:.2f}")
        lines.append(f'| dev{slug} | '+' | '.join(cells)+' |')
    lines+=['']
    lines += ['## 深度和采纳', '', '| 区域 | p50 逆深度误差 | p95 |','|---|---:|---:|']
    for k,v in depth['regions'].items():
        if v['n']:
            lines.append(f"| {k} | {v['p50']:.4f} | {v['p95']:.4f} |")
    lines += ['', '| 条件 | 像素 | 送入比例 | 第一候选正确／送入 | 采纳／送入 | 采纳正确／采纳 |',
              '|---|---:|---:|---:|---:|---:|']
    for k,v in depth['branch'].items():
        lines.append(f"| {k} | {v['pixels']:,} | {v['routed']/max(v['pixels'],1):.1%} | "
            f"{v['winner_correct']/max(v['routed'],1):.1%} | {v['accepted']/max(v['routed'],1):.1%} | "
            f"{v['accepted_correct']/max(v['accepted'],1):.1%} |")
    lines+=['',f"混合像素采纳 {depth['mixed']['accepted']:,}，改对 {depth['mixed']['corrected']:,}，改错 {depth['mixed']['harmed']:,}。"
                '正确按米制深度误差在真值 10% 内计。被拒绝像素的 depth1 和 inverse1 均逐元素等于 A。',
            '',f"救回的严重失焦条件 {depth['rescued_severe']}。",f"新增的严重失焦条件 {depth['new_severe']}。",'',
            'dev003 小间距双层采用真值 depth2／depth1 ≤1.15。dev008 灯角用 f030 的 [x222:240,y246:270] 及可见前景标签。',
            '', '| 指定区域 | A p50／p95 | A1 p50／p95 |', '|---|---:|---:|']
    for a in ('small_gap_dual','lamp_corner_f030'):
        x,y=depth['regions'][f'A/{a}'],depth['regions'][f'A1/{a}']
        if x['n']:
            lines.append(f"| {a} | {x['p50']:.4f}／{x['p95']:.4f} | {y['p50']:.4f}／{y['p95']:.4f} |")
    lines+=['', '| 场景 | 臂 | 同时正确 | 杆到墙 | 缝到杆 | 判定数 |', '|---|---|---:|---:|---:|---:|']
    for scene,group in depth['rod_gap_pairs'].items():
        for arm,r in group.items():
            lines.append(f"| dev{scene.split('-')[1]} | {arm} | {r['correct_rate']:.1%} | {r['rod_to_back_rate']:.1%} | "
                         f"{r['gap_to_front_rate']:.1%} | {r['pairs']} |")
    lines+=['', '## 运行', '',
            f"训练 {train['step']:,} 步，末段记录用时 {train['seconds']/60:.1f} 分钟，"
            f"峰值 CUDA 保留显存 {train['peak_reserved_gib']:.2f} GiB。"
            f"评价累计 {result['runtime']['total_seconds']/60:.1f} 分钟，峰值 {result['runtime']['peak_reserved_gib']:.2f} GiB。",
            f"[采纳率曲线]({train['acceptance_plot']})", '',*[f'- [{p}]({p})' for p in panels], '']
    (OUT/'汇总.md').write_text('\n'.join(lines))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--action',choices=('run','witnesses','report'),default='run')
    cli.add_argument('--mode',choices=('both','provided','estimated'),default='both')
    cli.add_argument('--only',nargs='*',default=[])
    a=cli.parse_args()
    if a.action=='witnesses':
        prepare_witnesses()
    elif a.action=='report':
        report()
    else:
        evaluate(a.mode,a.only)
        if a.mode=='both' and not a.only:
            report()
