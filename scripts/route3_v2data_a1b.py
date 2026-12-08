"""Replay frozen A1 proposals and calibrate acceptance on unseen training scenes."""
import argparse
from collections import Counter, defaultdict
from itertools import product
from time import monotonic

import cv2
import numpy as np
import torch

import route3_v2data_a1 as a1
import route3_v2data_a1_evaluate as evaluator
import route3_v2data_prior_metrics as metrics
from route3_ovg_data import TRAIN_FRAMES
from route3_ovg_subpixel import save_json, save_npz
from route3_v2data_E_labels import inverse
from route3_v2data_ffgs_report import draw_grid, image_scalar
from route3_v2data_prior_ablation import adapted, read
from route3_v2data_stage2_eval import f2_for
from src.aperture_renderer import aperture_disk
from src.ovg_a1 import LOG_INTERVAL, apply_candidates, peak_choice, routing
from src.ovg_optics import fixed_visible_surfels


OUT = a1.ROOT / 'outputs/route3-v2data-a1b-2026-12-04-02'
RECORD = evaluator.RECORD.with_name('route3-v2data-a1b-2026-12-04.json')
FIELDS = ('fallback_margin', 'second_peak', 'sharpness', 'worst_view_quality', 'same_side')
RULES = ('calibrated', 'sharpness', 'two_views', 'same_side', 'all')
TARGET = .90


def same_side(depth, rgb, proposed, eligible, thresholds):
    """Reach at most two 4-connected steps without traversing either edge."""
    h, w = depth.shape
    z = np.pad(depth, 2, constant_values=np.nan)
    colors = np.pad(rgb, ((2, 2), (2, 2), (0, 0)), constant_values=np.nan)

    def shift(values, offset):
        dy, dx = offset
        return values[2+dy:2+dy+h, 2+dx:2+dx+w]

    def linked(first, second):
        a, b = shift(z, first), shift(z, second)
        relative = np.abs(a-b)/np.maximum(a, b)
        color = np.abs(shift(colors, first)-shift(colors, second)).mean(-1)
        return (relative < thresholds['depth_edge']) & (color < thresholds['rgb_detail'])

    directions = ((0, 1), (1, 0), (0, -1), (-1, 0))
    reachable = {}
    for d in directions:
        edge = linked((0, 0), d)
        reachable[d] = edge
        for e in directions:
            end = (d[0]+e[0], d[1]+e[1])
            if end != (0, 0):
                reachable[end] = reachable.get(end, False) | (edge & linked(d, end))
    values = np.pad(np.log(np.where(eligible, proposed, np.nan)), 2, constant_values=np.nan)
    adjacent = 0
    agrees = 0
    for offset, connected in reachable.items():
        other = shift(values, offset)
        adjacent = adjacent + (connected & np.isfinite(other)).astype(np.int16)
        agrees = agrees + (connected & (np.abs(shift(values,(0,0))-other) <= LOG_INTERVAL*1.001)).astype(np.int16)
    return np.divide(agrees, adjacent, out=np.full((h,w),-1.,np.float32), where=adjacent>=2)


def proposal(net, scorer, x, item, config, mode, scale):
    core = net(x,protect_residual=True,render_heads=False)
    other = a1.neighboring(item,x,mode,scale)
    raw = a1.raw_candidate(item,x,mode)
    thresholds, ridge = config['routing'], config['margins']
    routed, known = routing(x, thresholds)
    indices = a1.routed_indices(routed)
    descriptor = scorer.encode(x,other,thresholds)
    rows = defaultdict(list)
    for ix in indices.split(a1.CHUNK_POINTS):
        if not len(ix):
            continue
        z = a1.depths_at(core,ix,raw)
        score, views = scorer.compare(descriptor,x,other,ix,z,thresholds,return_views=True)
        v = peak_choice(z,score,ridge)
        winner = v['winner'][:,None]
        order = z.argsort(1).argsort(1)
        neighbor = ((order-order.gather(1,winner)).abs()==1) & v['valid']
        best = score.gather(1,winner)[:,0]
        sharp = score.masked_fill(~neighbor,float('inf')).amin(1)-best
        sharp = torch.where(torch.isfinite(sharp),sharp,-torch.inf)
        per_view = views.gather(2,winner[None].expand(2,-1,-1))[:,:,0]
        for key,tensor in dict(proposed=v['proposed'],old=v['accepted'],
                best=z.gather(1,winner)[:,0],m1=v['ref_margin'],m2=v['peak_margin'],
                sharp=sharp,view1=per_view[0],view2=per_view[1],
                feasible=torch.isfinite(best)&v['valid'][:,0],
                changed=v['proposed']!=core['depth1'].flatten()[ix]).items():
            rows[key].append(tensor.cpu().numpy())
    result = {k:np.concatenate(v) for k,v in rows.items()}
    if not result:
        result = {k:np.empty(0, dtype=bool if k in ('old','feasible','changed') else np.float32)
                  for k in ('proposed','old','best','m1','m2','sharp','view1','view2','feasible','changed')}
    flat = indices.cpu().numpy()
    eligible = np.zeros(routed.shape[-2:],bool)
    eligible.ravel()[flat] = result['feasible']
    values = np.ones_like(eligible,dtype=np.float32)
    values.ravel()[flat] = result['proposed']
    result['spatial'] = same_side(core['inverse1'][0].cpu().numpy(),x['rgb'][0].permute(1,2,0).cpu().numpy(),
                                  values,eligible,thresholds).ravel()[flat]
    return core,indices,routed,known,result


def inputs(v, rule):
    m2 = v['m2']
    if rule in ('sharpness','all'):
        sharp = np.where(np.isposinf(m2),v['sharp'],np.inf)
    else:
        sharp = np.full(len(m2),np.inf)
    return np.column_stack((v['m1'],m2,sharp,
                            -v['view2'] if rule in ('two_views','all') else np.full(len(m2),np.inf),
                            v['spatial'] if rule in ('same_side','all') else np.full(len(m2),np.inf)))


def eligible(v):
    # At a zero numerical cutoff, a tie with A still supplies no evidence
    # in favor of changing A. Count only actual depth rewrites.
    return v['feasible'] & (v['m1']>0) & v['changed']


def acceptance(v, rule, thresholds):
    return eligible(v) & np.all(inputs(v,rule)>=np.asarray(thresholds),axis=1)


def scan(v, rule):
    features = inputs(v,rule)
    can_apply = eligible(v)
    base = [0.,0.,0.,-1e8,0.]
    grid = []
    for k,f in enumerate(features.T):
        data = f[np.isfinite(f)&can_apply]
        if k==4:
            data = data[data>=0]
        bounds = np.quantile(data,[.25,.5,.75,.90,.97,.995]) if len(data) else []
        grid.append(np.unique(np.r_[base[k],bounds]))
    index = tuple(np.searchsorted(g,f,side='right') for g,f in zip(grid,features.T,strict=True))
    shape = tuple(len(g)+1 for g in grid)
    packed = np.ravel_multi_index(index,shape)
    counts = np.bincount(packed[can_apply],minlength=np.prod(shape)).reshape(shape)
    correct = np.bincount(packed[can_apply&v['correct']],minlength=np.prod(shape)).reshape(shape)
    for axis in range(len(shape)):
        counts = np.flip(np.cumsum(np.flip(counts,axis),axis),axis)
        correct = np.flip(np.cumsum(np.flip(correct,axis),axis),axis)
    rows = []
    for ix in product(*(range(1,s) for s in shape)):
        n = int(counts[ix])
        if n:
            hits = int(correct[ix])
            rows.append(dict(thresholds=[float(g[i-1]) for g,i in zip(grid,ix,strict=True)],
                             accepted=n,correct=hits,accuracy=hits/n,coverage=n/len(v['correct'])))
    ordered = sorted(rows,key=lambda r:(-r['accepted'],-r['accuracy'],r['thresholds']))
    passing = next((r for r in ordered if r['accuracy']>=TARGET),None)
    # Keep a supported diagnostic point even if there is no operating point.
    diagnostic = max((r for r in rows if r['accepted']>=100),key=lambda r:(r['accuracy'],r['accepted']),default=None)
    curve = []
    best = -1.
    for row in ordered:
        if row['accuracy'] > best:
            best = row['accuracy']
            curve.append(row)
    return dict(passing=passing,diagnostic=diagnostic,pareto=curve,grid=[g.tolist() for g in grid])


def models():
    metrics.gpu_setup(dict(training=dict(max_process_gpu_gib=9)))
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    net=evaluator.load_net(evaluator.PAIR,'A').requires_grad_(False)
    scorer=a1.CandidateScorer().cuda().eval()
    scorer.load_state_dict(torch.load(a1.OUT/'checkpoints/step-010000.pt',map_location='cuda',weights_only=True)['ema'])
    return net,scorer,read(a1.OUT/'config.json')


@torch.inference_mode()
def calibrate():
    net,scorer,config=models()
    inv=a1.data_for('A')
    used={key for tier,key,_ in read(a1.OUT/'train-plan.json') if tier=='C'}
    # Synthetic C windows each have a separate registered scene. All B
    # training scenes were used by the scorer, so only C supplies unseen truth.
    unused=sorted({key for _,key,_ in inv.items['C']}-used)
    rng=np.random.default_rng(a1.SEED+29)
    keys=rng.choice(unused,48,replace=False).tolist()
    items={key:[] for key in keys}
    for item in inv.items['C']:
        if item[1] in items:
            items[item[1]].append(item)
    root=OUT/'calibration'
    start=monotonic()
    files=[]
    for i,key in enumerate(keys):
        item=items[key][i%len(items[key])]
        path=root/f'{i:03d}.npz'
        files.append(path)
        if path.is_file():
            continue
        batch=inv.load(item,'cuda')
        core,idx,_,_,v=proposal(net,scorer,batch[0],item,config,'provided',1.)
        center,qualified=a1.filter_labels(inv,item,batch,idx)
        choice=np.flatnonzero(qualified.cpu().numpy())
        if len(choice)>20000:
            choice=np.random.default_rng(a1.SEED+i).choice(choice,20000,replace=False)
        z=center.cpu().numpy()[choice]
        div={k:a[choice] for k,a in v.items()}
        div['correct']=np.abs(div['proposed']-z)<=.1*z
        save_npz(path,**div)
        print('A1B_CAL',i,len(z),round(monotonic()-start,2),flush=True)
    fields=defaultdict(list)
    for file in files:
        with np.load(file) as rows:
            for k in rows:
                fields[k].append(rows[k])
    v={k:np.concatenate(parts) for k,parts in fields.items()}
    scans={r:scan(v,r) for r in RULES}
    viable=[(r,s['passing']) for r,s in scans.items() if s['passing']]
    if viable:
        rule,selected=max(viable,key=lambda x:(x[1]['accepted'],x[1]['accuracy'],x[0]=='all'))
    else:
        choices=[(r,s['diagnostic']) for r,s in scans.items() if s['diagnostic']]
        rule,selected=max(choices,key=lambda x:(x[1]['accuracy'],x[1]['accepted'],x[0]=='all'),
                          default=('all',dict(thresholds=[1e8]*5,accuracy=None,accepted=0)))
    n=int(v['old'].sum())
    record=dict(scenes=[str(evaluator.read(k).get('window_id',k.split('/')[-2])) for k in keys],
                modality='C',calibration_points=len(v['correct']),accuracy_target=TARGET,scans=scans,
                original=dict(accepted=n,accuracy=float(v['correct'][v['old']].mean()) if n else None),
                rules=dict(zip(FIELDS,selected['thresholds'],strict=True)),selected_rule=rule,
                selected=selected,feasible_working_point=bool(viable),ridge_m2=config['margins']['m2'],
                calibration_seconds=monotonic()-start,eligible_strict_rewrites=int(eligible(v).sum()),
                initial_audit=dict(tied_count=45188,initial_accepted=140539,initial_tied_correct=43176,
                    correction='m1 strictly positive and effective depth different from A before eligibility'))
    save_json(OUT/'calibration.json',record)
    print('A1B_SELECTED',rule,selected,flush=True)


def effect(unit,frame,ref,masks,base,changed,accepted):
    gt=ref['gt']
    e0,e1=(np.abs(z-gt)/np.maximum(gt,1e-8) for z in (base,changed))
    wall=masks['gap'].copy()
    if unit is not None:
        with np.load(unit/'labels/scene-geometry.npz') as g:
            wall=ref['valid']&np.isin(ref['object_id'],g['object_ids'][g['object_names']=='background_wall'])
    out={}
    for key,mask in (('wall',wall),('gap',masks['gap']),('rod',masks['rod']),('all',ref['valid'])):
        m=mask&accepted
        out[key]=dict(accepted=int(m.sum()),correct=int((m&(e1<=.1)).sum()),
                      rescued=int((m&(e0>.1)&(e1<e0)).sum()),fully_corrected=int((m&(e0>.1)&(e1<=.1)).sum()),
                      harmed=int((m&(e0<=.1)&(e1>.1)).sum()))
    return out


@torch.inference_mode()
def evaluate(mode, only=()):
    net,scorer,config=models()
    cal=read(OUT/'calibration.json')
    for job in metrics.jobs():
        cohort,scene,frame,unit,entry,_=job
        if unit is None or (only and f'{scene.split("-")[1]}/{frame}' not in only):
            continue
        folder=OUT/'evaluation'/mode/scene/f'f{frame:03d}'
        if (folder/'results.json').is_file():
            continue
        start=monotonic()
        torch.cuda.reset_peak_memory_stats()
        item,observed,k,ref,valid,masks,cases,skip=metrics.area_data(job,evaluator.PAIR)
        K=observed['K'].new_tensor(k)
        x=adapted(observed,item,'R5' if mode=='provided' else 'R6',a1.ABLATION)
        scale=1.
        if mode=='estimated':
            scale=read(evaluator.BLIND_OUT/'blind-scales.json')[scene]['multiplier']
            x=evaluator.set_scale(x,scale)
        core,idx,routed,known,v=proposal(net,scorer,x,item,config,mode,scale)
        variants={'A1':v['old']}
        for rule,scan_result in cal['scans'].items():
            point=scan_result['passing'] or scan_result['diagnostic']
            variants[rule]=acceptance(v,rule,point['thresholds']) if point else np.zeros(len(idx),bool)
        variants['A1b']=acceptance(v,cal['selected_rule'],cal['selected']['thresholds'])
        vmap={}
        gt=ref['gt']
        flat=idx.cpu().numpy()
        old_z=core['depth1'][0].cpu().numpy()
        for key,accept in variants.items():
            mask=np.zeros(gt.shape,bool)
            mask.ravel()[flat]=accept
            z=old_z.copy()
            z.ravel()[flat[accept]]=v['proposed'][accept]
            vmap[key]=dict(effects=effect(unit,frame,ref,masks,old_z,z,mask))
        chosen=variants['A1b']
        changed,_=apply_candidates(core,idx,dict(accepted=idx.new_tensor(chosen,dtype=torch.bool),
                                  proposed=core['depth1'].new_tensor(v['proposed'])),enabled=True)
        def as_map(value,dtype=None):
            full=np.zeros(gt.shape,dtype or value.dtype)
            full.ravel()[flat]=value
            return full
        accept=as_map(chosen)
        for field in ('depth1','inverse1'):
            if not torch.equal(core[field][0][~accept],changed[field][0][~accept]):
                raise ValueError(f'Rejected pixel changed {scene}/{frame}/{field}')
        route=dict(routed=routed[0].cpu().numpy(),known=known[0].cpu().numpy(),
                   accepted=accept,winner=as_map(v['best']),raw_candidates=None)
        detail,errors,pictures=evaluator.depth_scores(unit,frame,ref,masks,(core,changed),route)
        pictures.update(A1_accept=as_map(v['old']),A1=old_z.copy())
        pictures['A1'].ravel()[flat[v['old']]]=v['proposed'][v['old']]
        rows=[]
        if mode=='provided':
            previous=a1.OUT/'evaluations/provided'/scene/f'f{frame:03d}'
            rows.extend(row for row in read(previous/'results.json')['rows'] if row['arm']=='A')
        panel=scene.split('-')[1] in ('004','005','008') and frame==30 and mode=='provided'
        for case in cases:
            metadata,subject,truth,support,region,gt_focus=case
            if mode=='estimated':
                if metadata['fstop']!=1.4:
                    continue
                z=changed['depth1'][0]
                focus=evaluator.p2_focus(z.cpu().numpy(),subject)
                offsets=aperture_disk(64,.05/(2*1.4),device=K.device,dtype=K.dtype)
                fill=f2_for(unit,entry,frame,observed,focus,offsets, version="v1")
                display=evaluator.render(fixed_visible_surfels(changed,observed),None,K,focus,offsets,fill)[0]
                rows.append(dict(arm='A1',focus='P',focus_m=focus,gt_focus=gt_focus,stop=1.4,
                    region=region,focus_index=metadata['focus_index'],case=metadata['id'],
                    F2=metrics.region_sse(display,truth,support)))
            else:
                evaluated,optics=evaluator.f2_and_s2(scene,frame,unit,entry,case,K,observed,ref,(changed,),
                     panel and metadata['fstop']==1.4 and metadata['focus_index']==1,arms=('A1',))
                rows.extend(evaluated)
                pictures.update(optics)
        save_npz(folder/'errors.npz',**errors)
        if panel:
            save_npz(folder/'panel.npz',**pictures)
        save_json(folder/'results.json',dict(scene=scene,frame=frame,cohort=cohort,mode=mode,rows=rows,
                 diagnostics=detail,rule_effects=vmap,skips=skip,seconds=monotonic()-start,
                 peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
        print('A1B_EVAL',mode,scene,frame,round(monotonic()-start,2),flush=True)


def panels(receipts):
    files=[]
    for folder,r in receipts:
        if not (folder/'panel.npz').is_file():
            continue
        scene=r['scene']
        with np.load(folder/'panel.npz') as p, np.load(a1.OUT/'evaluations/provided'/scene/'f030/panel.npz') as old:
            gallery=evaluator.gallery
            crop=gallery.largest_error_crop(old['A1/G/S2'],p['truth'],p['mask'])
            lim=float(np.quantile(inverse(p['gt'])[p['valid']],.995))
            depth=[image_scalar(inverse(p[k]),lim,cv2.COLORMAP_VIRIDIS) for k in ('gt','old','A1','depth')]
            accept=[None,None,*[image_scalar(p[k].astype(np.float32),1.,cv2.COLORMAP_VIRIDIS)
                               for k in ('A1_accept','accepted')]]
            path=OUT/'panels'/f'dev{scene.split("-")[1]}-f030.png'
            rows=[('逆深度',depth),('采纳掩码',accept)]
            for focus in ('P','G'):
                rows.append((f'{focus} 远焦 S2',[gallery.rgb_image(a) for a in
                   (p['truth'],old[f'A/{focus}/S2'],old[f'A1/{focus}/S2'],p[f'A1/{focus}/S2'])]))
            draw_grid(path,f'{scene} f030',('Cycles','A','A1','A1b'),
                      [(name,[im.crop(crop) if im else None for im in images]) for name,images in rows])
            files.append(str(path.relative_to(OUT)))
    return files


def calibration_figure(cal):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    for rule,scan_result in cal['scans'].items():
        curve=sorted(scan_result['pareto'],key=lambda p:p['coverage'])
        if curve:
            ax.plot([100*p['coverage'] for p in curve],[100*p['accuracy'] for p in curve],
                    marker='.',label=rule)
    ax.axhline(90,linestyle='--',color='0.4',linewidth=1,label='90%')
    ax.set(xlabel='Held-out C coverage (%)',ylabel='Accuracy within 10% (%)')
    ax.legend()
    path=OUT/'calibration-curve.png'
    fig.savefig(path,dpi=140)
    plt.close(fig)
    return path.name


def report():
    receipt=lambda which:[(p.parent,read(p)) for p in sorted((OUT/'evaluation'/which).glob('*/f*/results.json'))]
    primary=receipt('provided')
    cal=read(OUT/'calibration.json')
    depth=evaluator.depth_summary(primary)
    optical={s:evaluator.pair_tables(primary,lambda r:r['cohort']==s) for s in ('development',)}
    estimated=evaluator.estimated_tables(receipt('estimated'))
    dev=[r for _,r in primary if r['cohort']=='development']
    effects=defaultdict(lambda:defaultdict(Counter))
    scenes=defaultdict(lambda:defaultdict(Counter))
    for r in dev:
        for rule,v in r['rule_effects'].items():
            for zone, row in v['effects'].items():
                effects[rule][zone].update(row)
                if rule in ('A1','A1b'):
                    scenes[r['scene']][rule+'/'+zone].update(row)
    all_pixels=effects['A1b']['all']
    precision=all_pixels['correct']/max(all_pixels['accepted'],1)
    near=optical['development']['f/1.4 P near_in_focus F2']['paired']['median_db']
    dev5=next(v for k,v in scenes.items() if '-005-' in k)
    coverage=dev5['A1b/wall']['rescued']>=100 and dev5['A1b/wall']['rescued']>dev5['A1b/rod']['harmed']
    checks=dict(heldout=cal['feasible_working_point'],development_precision=precision>=TARGET,
                meaningful_wall_coverage=coverage,near_median=near>=-.3,no_new_severe=not depth['new_severe'])
    panel_paths=panels(primary)
    curve_path=calibration_figure(cal)
    parity=evaluator.verify_archived_a(primary)
    record=dict(calibration=cal,depth=depth,optical=optical,blind=estimated,rule_effects=effects,
                frozen_A_reference_parity=parity,
                scene_effects=scenes,development_accuracy=precision,decision_checks=checks,
                decision='candidate_for_review' if all(checks.values()) else 'keep_A',panels=panel_paths,
                calibration_plot=curve_path,
                evaluated_frames={m:len(receipt(m)) for m in ('provided','estimated')},
                runtime=dict(evaluation_gpu_work_seconds=sum(r['seconds'] for _,r in primary+receipt('estimated')),
                     peak_reserved_gib=max(r['peak_reserved_gib'] for _,r in primary+receipt('estimated'))))
    save_json(OUT/'summary.json',record)
    save_json(RECORD,record)
    lines=['# 怎么读','',
           'A 是冻结兜底。A1 与 A1b 使用同一评分及候选深度。表中的差为 A1b 减 A，PSNR 越高越好。',
           '校准使用原评分器没有训练过的 C 场景，表里的开发集结果使用 B 场景。救回表示原误差超过 10% 且改后下降。',
           '',f'结论 **{record["decision"]}**。开发集采纳准确率 {precision:.2%}，各项判据 {checks}。',
           '', '| 光圈 / 对焦 / 区域 / 背景 | A 合并 dB | A1b 合并 dB | 配对中位 / 正负数 |','|---|---:|---:|---|']
    for key,row in optical['development'].items():
        paired=row['paired']
        lines.append(f'| {key} | {row["A"]["psnr"]:.3f} | {row["A1"]["psnr"]:.3f} | '
                     f'{paired["median_db"]:+.3f} / {paired["positive"]}/{paired["negative"]} |')
    lines+=['', '## 采纳规则与覆盖', '',
            '| 规则 | 留出 C 准确率 | 留出 C 覆盖 | B 采纳 | B 误差 ≤ 10% |',
            '|---|---:|---:|---:|---:|']
    for name,scan_result in cal['scans'].items():
        point=scan_result['passing'] or scan_result['diagnostic']
        if point:
            row=effects[name]['all']
            lines.append(f'| {name} | {point["accuracy"]:.2%} | {point["coverage"]:.3%} | '
                         f'{row["accepted"]:,} | {row["correct"]:,} |')
    lines+=['',f'- [留出校准的准确率与覆盖率]({curve_path})',
            *[f'- [{p}]({p})' for p in panel_paths]]
    notes={'004':'A1 在蓝墙上形成杂点，A1b 维持 A 的深度过渡和杆边亮线。',
           '005':'A1 改写栏杆和空隙的大量像素，A1b 的裁块保持 A 的栏杆宽度和墙面。',
           '008':'A1 在船下物体边缘引入散点，A1b 的船和下方轮廓与 A 重合。'}
    lines+=['','## 看图记录','',*[f'- {key} f030，{note}' for key,note in notes.items()]]
    (OUT/'汇总.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('calibrate','provided','estimated','report'))
    parser.add_argument('--only',nargs='*',default=())
    args=parser.parse_args()
    if args.action=='calibrate':
        calibrate()
    elif args.action=='report':
        report()
    else:
        evaluate(args.action,args.only)
