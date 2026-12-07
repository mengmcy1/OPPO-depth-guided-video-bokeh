"""Static surface tracking and P-focus stability in fixed f025--f035 windows."""
import argparse
import fcntl
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import torch

import route3_ovg_data as ovg
from route3_v2data_B_inputs import cameras, library_unit_paths, observed_rgb, to_srgb8
from route3_v2data_B_labels import StaticWorld
from route3_v2data_prior_ablation import DA3_SLOT, read
from route3_v2data_stage1_da3_farhyp_eval import load_net
from route3_v2data_stage1_da3_farhyp import OUT as PAIR
from route3_ovg_subpixel import ROOT, save_json, save_npz
from route3_v2data_E_labels import inverse, stats
from route3_v2data_stage1_evaluate import near_subject, p2_focus


OUT=ROOT/'outputs/route3-v2data-A-modules-2026-12-07'/'temporal'
RECORD=ROOT/'03_实验记录/records/route3-v2data-A-temporal-2026-12-07.json'
FRAMES=tuple(range(25,36))
GEOMETRY='659f926a53955a2937fe34f287d981ded6f2f248059c0d147d7b077111c7326d'


def windows(frame):
    nearest=sorted((f for f in ovg.TRAIN_FRAMES if f!=frame),key=lambda f:(abs(f-frame),f))[:12]
    return sorted([frame,*nearest]),nearest[:2]


def wait_headroom(required):
    while True:
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                                         text=True).strip())
        if free>=required*1024:
            return
        time.sleep(10)


def capture_truth(unit):
    cv2.setNumThreads(1)
    world=StaticWorld(unit/'labels/scene-geometry.npz',512)
    root=OUT/'truth'/unit.name
    root.mkdir(parents=True,exist_ok=True)
    meta=read(unit/'scene-spec.json')
    nominal=[meta['near_anchor_m'],meta['near_anchor_m']*meta['depth_ratio']]
    arrays={}
    for frame in FRAMES:
        path=root/f'f{frame:03d}.npz'
        if path.is_file():
            with np.load(path) as a:
                arrays[frame]={k:a[k] for k in a.files}
        else:
            value=world.center(frame,alpha_samples=1)
            valid=value['center_visible']&np.isfinite(value['depth_axial_m'])&(value['depth_axial_m']>0)
            z=value['depth_axial_m'].astype(np.float32)
            # Follow the registered P2 subject-band definition on the same
            # two fixed intended subject depths, with fresh native GT rays.
            masks=np.stack([near_subject(z,valid,world.K,n) for n in nominal])
            fields=dict(z=z,valid=valid,oid=value['object_id'],subject=masks)
            arrays[frame]=fields
            save_npz(path,**fields)
    for f0,f1 in zip(FRAMES[:-1],FRAMES[1:],strict=True):
        path=root/f'pair-{f0:03d}-{f1:03d}.npz'
        if path.is_file():
            continue
        a,b=arrays[f0],arrays[f1]
        source_idx=np.flatnonzero(a['valid'])
        z=a['z'].ravel()[source_idx].astype(np.float64)
        identity=a['oid'].ravel()[source_idx]
        c0,c1=world.cameras[f0-1],world.cameras[f1-1]
        points=(world.rays[source_idx]*z[:,None])@c0[:3,:3].T+c0[:3,3]
        seen,*_=world.visible(f1,points,identity)
        camera=(points-c1[:3,3])@c1[:3,:3]
        project=camera@world.K.T
        good=seen&(camera[:,2]>0)&np.isfinite(project).all(-1)
        uv=project[good,:2]/project[good,2:3]-.5
        source_idx=source_idx[good]
        identity=identity[good]
        target_z=camera[good,2]
        # Bilinear samples use only native neighbors on the exact same
        # visible surface. Fall back to the closest valid same-surface pixel
        # near a discontinuity, and record the discretization error.
        base=np.floor(uv).astype(int)
        frac=uv-base
        xy=base[:,None]+np.array([[0,0],[1,0],[0,1],[1,1]])[None]
        weights=np.stack(((1-frac[:,0])*(1-frac[:,1]),frac[:,0]*(1-frac[:,1]),
                          (1-frac[:,0])*frac[:,1],frac[:,0]*frac[:,1]),axis=1)
        within=((xy>=0)&(xy<512)).all(-1)
        xx,yy=xy.clip(0,511).transpose(2,0,1)
        target_idx=yy*512+xx
        depth=b['z'].ravel()[target_idx]
        allowed=within&b['valid'].ravel()[target_idx]&(b['oid'].ravel()[target_idx]==identity[:,None])
        allowed &= np.abs(depth-target_z[:,None])<=.03*target_z[:,None]
        all_ok=(allowed|(weights<=1e-8)).all(1)
        nearest=np.argmax(np.where(allowed,weights,-1.),axis=1)
        has=all_ok|allowed.any(1)
        n0=len(source_idx)
        rows=np.flatnonzero(~all_ok&has)
        weights[rows]=0.
        weights[rows,nearest[rows]]=1.
        idx=source_idx[has]
        sample_z=(depth[has]*weights[has]).sum(1)
        save_npz(path,source=idx,target=target_idx[has],weights=weights[has].astype(np.float32),
                  gt0=a['z'].ravel()[idx],gt1=target_z[has].astype(np.float32),
                  sampled_gt1=sample_z.astype(np.float32),exact_visible=n0,source_valid=int(a['valid'].sum()),
                  bilinear=int(all_ok[has].sum()))
    return unit.name


def prepare_truth():
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=6) as executor:
        for name in executor.map(capture_truth,library_unit_paths('dev')):
            print('A_TIME_TRUTH',name,flush=True)
    save_json(OUT/'truth-receipt.json',dict(scenes=15,frames=165,pairs=150,seconds=time.monotonic()-start))


def da3(*,only=None):
    from depth_anything_3.api import DepthAnything3
    from route3_v2data_prior_da3 import run_mode
    # Giant-Large previously peaked at 17.52 GiB. Keep 20 GiB headroom
    # ahead of allocation; serialized behind tear and cache preparation.
    wait_headroom(20)
    torch.cuda.set_per_process_memory_fraction(20*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu','--format=csv'],check=True)
    model=DepthAnything3.from_pretrained(str(ROOT/'models/DA3NESTED-GIANT-LARGE-1.1')).cuda().eval()
    start=time.monotonic()
    for unit in library_unit_paths('dev'):
        K,poses=cameras(unit)
        photos={f:to_srgb8(observed_rgb(unit,f)) for f in sorted(set(ovg.TRAIN_FRAMES)|set(FRAMES))}
        for frame in FRAMES:
            if only is not None and (unit.name.split('-')[1],frame)!=only:
                continue
            dest=OUT/'da3'/unit.name/f'f{frame:03d}.npz'
            if dest.is_file():
                continue
            ids,nbr=windows(frame)
            result,audit=run_mode(model,'provided',ids,[photos[f] for f in ids],np.repeat(K[None],13,axis=0),
                                  poses[np.asarray(ids)-1],504)
            pick=[ids.index(i) for i in [frame,*nbr]]
            save_npz(dest,frames=np.asarray([frame,*nbr]),depth=result['depth'][pick],
                       confidence=result['confidence'][pick],pose=result['pose'][pick])
            save_json(dest.with_suffix('.json'),dict(window=ids,target=frame,A_neighbors=nbr,**audit))
            print('A_TIME_DA3',unit.name,frame,audit['seconds'],flush=True)
    if only is None:
        save_json(OUT/'da3-receipt.json',dict(frames=165,seconds=time.monotonic()-start))


@torch.inference_mode()
def predict(*,only=None):
    from route3_v2data_stage3a import gpu_setup
    from route3_v2data_ffgs import sharp_model,sharp_cloud,save_cloud
    from route3_ffgs_unfilled import rgba_depth
    wait_headroom(13)
    gpu_setup(dict(training=dict(max_process_gpu_gib=12)))
    net=load_net(PAIR,'A').requires_grad_(False)
    sharp=sharp_model()
    start=time.monotonic()
    for unit in library_unit_paths('dev'):
        K,poses=cameras(unit)
        k=torch.as_tensor(K,device='cuda')
        for frame in FRAMES:
            if only is not None and (unit.name.split('-')[1],frame)!=only:
                continue
            dest=OUT/'predictions'/unit.name/f'f{frame:03d}.npz'
            if dest.is_file():
                continue
            with np.load(OUT/'da3'/unit.name/f'f{frame:03d}.npz') as a:
                rows=[]
                for f,z,c,pose in zip(a['frames'],a['depth'],a['confidence'],a['pose'],strict=True):
                    depth=np.zeros((3,512,512),np.float32)
                    conf=np.zeros_like(depth)
                    depth[DA3_SLOT]=z
                    conf[DA3_SLOT]=c
                    rows.append(dict(rgb=observed_rgb(unit,int(f)),K=K,pose=poses[int(f)-1],depth=depth,confidence=conf))
            record=ovg.input_record(rows[0],rows[1:])
            x={key:torch.from_numpy(np.ascontiguousarray(value[None])).cuda() for key,value in record.items()}
            estimate=net(x,protect_residual=True,render_heads=False)
            a_depth=estimate['depth1'][0].cpu().numpy()
            sharp_gaussians,timing=sharp_cloud(sharp,rows[0]['rgb'],K)
            cloud_folder=OUT/'sharp-clouds'/unit.name/f'f{frame:03d}'
            save_cloud(cloud_folder,sharp_gaussians,timing)
            _,alpha,rendered=rgba_depth(sharp_gaussians,k,1.4,k.new_zeros(2))
            z=rendered.cpu().numpy()
            valid=(alpha.cpu().numpy()>=.1)&np.isfinite(z)&(z>0)
            save_npz(dest,A=a_depth,SHARP=z,SHARP_valid=valid)
            print('A_TIME_PRED',unit.name,frame,timing['seconds'],flush=True)
            del estimate,sharp_gaussians,alpha,rendered,x
            torch.cuda.empty_cache()
    if only is None:
        save_json(OUT/'prediction-receipt.json',dict(frames=165,seconds=time.monotonic()-start,
                             sharp_complete_clouds=165,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


def metric(values):
    return stats([np.asarray(v).ravel() for v in values]) if values else dict(n=0,p50=None,p95=None,signed_p50=None)


def focus_stats(rows,method,index):
    ids=[r for r in rows if r['focus'][str(index)][method] is not None]
    if not ids:
        return dict(frames=0)
    ratio=np.asarray([r['focus'][str(index)][method]['ratio'] for r in ids])
    steps=np.diff(ratio)[np.diff([r['frame'] for r in ids])==1]
    return dict(frames=len(ratio),median=float(np.median(ratio)),std=float(np.std(ratio)),
                peak_to_peak=float(np.ptp(ratio)),max_over_min=float(ratio.max()/ratio.min()),
                adjacent_p50=float(np.median(abs(steps))) if len(steps) else None,
                adjacent_p95=float(np.quantile(abs(steps),.95)) if len(steps) else None,
                max_adjacent=float(abs(steps).max()) if len(steps) else 0.,
                severely_wrong=int((abs(ratio-1.)>.25).sum()))


def costs(scenes):
    # The existing measured training/development B Cycles runs use 12
    # optical references per scene (three frames, two subject depths, two stops).
    # Obtain the registered production receipt and scale by the number of *new*
    # f/1.4 fixed/tracked case renders (one subject or both).
    candidates=sorted((ROOT/'03_实验记录/records').glob('route3-v2data-B-2026-11-20.json'))
    record=read(candidates[0]) if candidates else {}
    measured=[]
    def visit(obj,path=()):
        if isinstance(obj,dict):
            for key,v in obj.items():
                if ('optical' in '/'.join((*path,key)).lower() and key in
                     ('per_scene_seconds','measured_four_references_seconds') and isinstance(v,(int,float))):
                    measured.append(dict(path='/'.join((*path,key)),seconds=v,
                                         references=12 if key=='per_scene_seconds' else 4))
                visit(v,(*path,key))
        elif isinstance(obj,list):
            for i,v in enumerate(obj):
                if isinstance(v,dict):
                    visit(v,(*path,str(i)))
    visit(record)
    estimates=[dict(source=m,case_seconds=m['seconds']/m['references'],
                    one_subject_GPU_hours=len(scenes)*11*2*m['seconds']/m['references']/3600,
                    both_subjects_GPU_hours=len(scenes)*11*4*m['seconds']/m['references']/3600)
               for m in measured if m['seconds']>0]
    return dict(scenes=scenes,frames_per_scene=11,trajectories=['fixed','tracking'],subviews_per_case=64,
                assumed_stop=1.4,one_subject_cases=len(scenes)*11*2,
                both_subjects_cases=len(scenes)*11*4,history=estimates,
                source_record=str(candidates[0].name) if candidates else None)


def plots(scenes,chosen):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    result=[]
    target=OUT/'plots'
    target.mkdir(parents=True,exist_ok=True)
    for name in chosen:
        data=scenes[name]
        fig,axes=plt.subplots(3,1,figsize=(8,7),layout='constrained')
        frames=[r['frame'] for r in data['frames']]
        after=[r['after'] for r in data['pairs']]
        for arm in ('A','SHARP'):
            axes[0].plot(after,[r['arms'][arm]['axial_m']['p95'] for r in data['pairs']],marker='o',label=arm)
            axes[1].plot(frames,[r['inverse_depth'][arm]['rmse'] for r in data['frames']],marker='o',label=arm)
            for i,kind in ((0,'near'),(1,'far')):
                values=[r['focus'][str(i)][arm]['ratio'] if r['focus'][str(i)][arm] is not None
                        else np.nan for r in data['frames']]
                axes[2].plot(frames,values,marker='o',label=arm+' '+kind,linestyle='-' if i==0 else '--')
        axes[0].set(ylabel='Temporal axial p95 (m)',title=name)
        axes[1].set(ylabel='Inverse-depth RMSE (1/m)')
        axes[2].axhline(1.,color='0.4',linewidth=1)
        axes[2].set(xlabel='Target frame',ylabel='P / GT focus')
        for ax in axes:
            ax.grid(alpha=.2)
            ax.legend()
            ax.set_xticks(frames)
        path=target/f'dev{name.split("-")[1]}.png'
        fig.savefig(path,dpi=140)
        plt.close(fig)
        result.append(str(path.relative_to(OUT)))
    return result


def report():
    all_err=defaultdict(list)
    all_delta=defaultdict(list)
    all_inverse=defaultdict(list)
    output={}
    anchor_parity={}
    for unit in library_unit_paths('dev'):
        truth=OUT/'truth'/unit.name
        predicted=OUT/'predictions'/unit.name
        pair_rows=[]
        frame_rows=[]
        source={}
        for frame in FRAMES:
            with np.load(truth/f'f{frame:03d}.npz') as t,np.load(predicted/f'f{frame:03d}.npz') as a:
                gt=t['z']; base=dict(z=gt,valid=t['valid'])
                a0,sh=a['A'],a['SHARP']
                if frame==30:
                    with np.load(OUT.parent/'native'/unit.name/'f030.npz') as frozen:
                        base=frozen['depth1']
                        anchor_parity[unit.name]=dict(max_abs_m=float(np.max(np.abs(a0-base))),
                           exact=bool(np.array_equal(a0,base)))
                common=t['valid']&a['SHARP_valid']&np.isfinite(a0)&(a0>0)
                source[frame]=dict(A=a0,SHARP=sh,valid=common)
                errors={arm:(inverse(z)-inverse(gt))[common] for arm,z in [('A',a0),('SHARP',sh)]}
                for arm,v in errors.items():
                    all_err[arm].append(v)
                focuses={}
                for idx,subject in enumerate(t['subject']):
                    gt_focus=p2_focus(gt,subject)
                    fields={}
                    for arm,z in [('A',a0),('SHARP',np.where(a['SHARP_valid'],sh,0.))]:
                        f=p2_focus(z,subject)
                        shared=p2_focus(z,subject&common)
                        truth_shared=p2_focus(gt,subject&common)
                        fields[arm]=(dict(P_m=f,ratio=f/gt_focus,shared_ratio=shared/truth_shared if shared is not None else None,
                                          gt_m=gt_focus,subject_samples=int(subject.sum()),
                                          valid_predictions=int((subject&(z>0)&np.isfinite(z)).sum()))
                                     if f is not None and gt_focus is not None else None)
                    focuses[str(idx)]=fields
                frame_rows.append(dict(frame=frame,common_pixels=int(common.sum()),GT_valid=int(t['valid'].sum()),
                                       inverse_depth={k:dict(metric([v]),rmse=float(np.sqrt(np.mean(v**2)))) for k,v in errors.items()},
                                       focus=focuses))
        scene_delta=defaultdict(list)
        scene_inv=defaultdict(list)
        for f0,f1 in zip(FRAMES[:-1],FRAMES[1:],strict=True):
            with np.load(truth/f'pair-{f0:03d}-{f1:03d}.npz') as a:
                ids,idx,w=a['source'],a['target'],a['weights']
                f,g=source[f0],source[f1]
                valid=f['valid'].ravel()[ids] & ((g['valid'].ravel()[idx]) | (w<=1e-8)).all(1)
                gt0,gt1=a['gt0'][valid],a['gt1'][valid]
                row=dict(before=f0,after=f1,exact_visible=int(a['exact_visible']),joint_samples=int(valid.sum()),
                         source_gt_pixels=int(a['source_valid']),sampling_error=metric([a['sampled_gt1'][valid]-gt1]),arms={})
                for arm in ('A','SHARP'):
                    d0=f[arm].ravel()[ids]
                    d1=(np.where(w>0,g[arm].ravel()[idx],0.)*w).sum(1)
                    residual=(d1[valid]-d0[valid])-(gt1-gt0)
                    inv_residual=(inverse(d1[valid])-inverse(d0[valid]))-(inverse(gt1)-inverse(gt0))
                    row['arms'][arm]=dict(axial_m=metric([residual]),inverse_m=metric([inv_residual]))
                    scene_delta[arm].append(residual)
                    scene_inv[arm].append(inv_residual)
                    all_delta[arm].append(residual)
                    all_inverse[arm].append(inv_residual)
                pair_rows.append(row)
        summary={}
        for arm in ('A','SHARP'):
            r=[x['inverse_depth'][arm] for x in frame_rows]
            fp={str(i):focus_stats(frame_rows,arm,i) for i in (0,1)}
            summary[arm]=dict(axial_temporal=metric(scene_delta[arm]),inverse_temporal=metric(scene_inv[arm]),
               frame_inverse_rmse_std=float(np.std([v['rmse'] for v in r])),
               frame_inverse_rmse_range=float(np.ptp([v['rmse'] for v in r])),
               frame_error_p50_std=float(np.std([v['p50'] for v in r])),
               frame_error_p95_std=float(np.std([v['p95'] for v in r])),focus=fp)
        output[unit.name]=dict(frames=frame_rows,pairs=pair_rows,summary=summary)
    # The comparison threshold is registered before any metrics are inspected.
    # A >1 px f/1.4 CoC-radius fluctuation or >10% adjacent true-normalized
    # focus change constitutes visible-scale geometric instability.
    priority={}
    for name,row in output.items():
        unit=next(u for u in library_unit_paths('dev') if u.name==name)
        m=row['summary']['A']
        p95=m['inverse_temporal']['p95']*float(cameras(unit)[0][0,0])*.05/2.8
        jump=max(v.get('max_adjacent',0.) for v in m['focus'].values())
        priority[name]=dict(severity=max(p95,jump/.1),coc_radius_p95_px=p95,focus_max_adjacent=jump)
    unstable=any(x['severity']>1 for x in priority.values())
    selected=sorted(priority,key=lambda k:(-priority[k]['severity'],k))[:3] if unstable else []
    report=dict(geometry_sha256=GEOMETRY,frames=165,pairs=150,
                common_mesh_sampling='StaticWorld center intersections and exact visibility in next view, valid same-object neighboring pixels within 3% GT depth; no crossing disocclusion or GT layer',
                temporal_error='(z_pred_t+1-z_pred_t)-(z_GT_t+1-z_GT_t) on matched surface points; meters and inverse-meter diagnostic',
                SHARP='complete native two-output-layer cloud; RGB+ED antialiased expected axial depth, alpha>=0.1; no scale alignment',
                focus='P2 subject band recomputed from per-frame mesh GT at fixed nominal near/far anchor; ratio to per-frame GT subject median removes true depth change',
                pooled={arm:dict(depth_change=metric(all_delta[arm]),inverse_change=metric(all_inverse[arm]),
                                 inverse_depth=metric(all_err[arm])) for arm in ('A','SHARP')},
                scenes=output,observed_f030_parity=anchor_parity,
                plots=plots(output,selected),instability=dict(rule='p95 inverse temporal residual expressed as f/1.4 CoC radius >1px OR adjacent focus ratio change >0.10',
                    severity=priority,detected=unstable,selected=selected,render_cost=costs(selected) if unstable else None),
                runtime={k:read(OUT/(k+'-receipt.json')) for k in ('truth','da3','prediction')})
    save_json(RECORD,report)
    lines=['# 怎么读','','几何误差是对应物理表面点的预测深度变化减真值变化。轴向使用 m，逆深度使用 m⁻¹。对焦抖动使用 P 焦距与逐帧真实主体中位深度的比值。','',
           '| 场景 | A 深度 p50/p95 m | SHARP 深度 p50/p95 m | A 近/远焦比值标准差 | SHARP 近/远焦比值标准差 |',
           '|---|---:|---:|---:|---:|']
    for name,v in output.items():
        a,b=(v['summary'][arm] for arm in ('A','SHARP'))
        def focus_string(row):
            return '/'.join(f"{item['std']:.4f}" if 'std' in item else '—' for item in row['focus'].values())
        lines.append(f'| {name} | {a["axial_temporal"]["p50"]:.4f}/{a["axial_temporal"]["p95"]:.4f} | {b["axial_temporal"]["p50"]:.4f}/{b["axial_temporal"]["p95"]:.4f} | {focus_string(a)} | {focus_string(b)} |')
    lines+=['','## 11 帧误差波动','',
             '| 场景 | A inverse RMSE std / range | SHARP inverse RMSE std / range |',
             '|---|---:|---:|']
    for name,v in output.items():
        aa,bb=(v['summary'][arm] for arm in ('A','SHARP'))
        lines.append(f'| {name} | {aa["frame_inverse_rmse_std"]:.4f}/{aa["frame_inverse_rmse_range"]:.4f} | '
                     f'{bb["frame_inverse_rmse_std"]:.4f}/{bb["frame_inverse_rmse_range"]:.4f} |')
    lines+=['',f'达到明显不稳定条件的候选场景按预设指标排序，前三场为 {selected}。']
    if unstable:
        for estimate in report['instability']['render_cost']['history']:
            lines.append(f'按登记历史单参考 {estimate["case_seconds"]:.1f} 秒估计，单主体两条轨迹约 '
                         f'{estimate["one_subject_GPU_hours"]:.2f} 小时，两主体约 {estimate["both_subjects_GPU_hours"]:.2f} 小时。')
    lines+=['',*[f'- [{name}]({name})' for name in report['plots']]]
    (OUT/'汇总.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save_json(OUT/'summary.json',report)


if __name__=='__main__':
    import sys
    action=sys.argv[1]
    OUT.mkdir(parents=True,exist_ok=True)
    receipt={'truth':'truth-receipt.json','da3':'da3-receipt.json','predict':'prediction-receipt.json',
             'report':'summary.json'}[action]
    with (OUT/(action+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (OUT/receipt).is_file():
            {'truth':prepare_truth,'da3':da3,'predict':predict,'report':report}[action]()
