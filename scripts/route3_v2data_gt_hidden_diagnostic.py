"""Fixed-visible-GT factorial audit of the released Query layer."""
import argparse
from collections import defaultdict
from dataclasses import replace
from time import monotonic

import cv2
import numpy as np
import torch

import route3_v2data_stage1_visualize as gallery
from route3_ovg_data import TRAIN_FRAMES
from route3_ovg_subpixel import save_json, save_npz
from route3_v2data_B_inputs import library_unit_paths, supervision
from route3_v2data_B_labels import StaticWorld
from route3_v2data_bokeh_dev15 import configure_gpu, packets, read
from route3_v2data_bokehme_attribution import BASELINE, cached_case, reference_labels
from route3_v2data_bokehme_attribution_render import optics, query_set
from route3_v2data_ffgs_report import draw_grid, image_scalar, pool
from route3_v2data_stage2_eval import f2_for, oracle_hidden, peeled_truth
from route3_v2data_stage2_train import ROOT
from src.aperture_renderer import aperture_disk
from src.layered_aperture import merge_layers, pixel_layer
from src.ovg_optics import raster


OUT=ROOT/'outputs/route3-v2data-gt-hidden-diagnostic-2026-12-03'
RECORD=ROOT/'03_实验记录/records'/(OUT.name+'.json')
ARMS=('F2','Query','Color','Position','Both','Peeled')
THRESHOLD=.001
GROUPS=('present_expected','missing_expected','ghost_blocked','ghost_elsewhere','silent','unknown')
ATTR=ROOT.parent/'route3-bokehme-attribution-20261201/outputs/route3-v2data-bokehme-attribution-2026-12-01'


def gt_sources(unit):
    return [supervision(unit,f,('depth_axial_m','center_visible','object_id')) for f in TRAIN_FRAMES]


def corresponding(hidden,audit,packed,sources,views,target_frame,ref,peeled,K):
    if hidden is None:
        return np.empty(0,bool),None,None
    geo,color,known=peeled
    means=hidden.means.cpu().numpy()
    target_K=K.cpu().numpy()
    proj=means@target_K.T
    uv=proj[:,:2]/proj[:,2:]
    x,y=np.clip(np.floor(uv).astype(int),0,511).T
    q=audit['query_indices']
    slots=packed['source_slots'][q]
    sx,sy=np.clip(np.floor(packed['source_xy'][q]+.5).astype(int),0,511).transpose(2,0,1)
    oid=geo['object_id'][y,x]
    depth=geo['depth_axial_m'][y,x].astype(np.float32)
    cam=next(v['c2w'] for v in views if v['frame']==target_frame)
    agree=np.zeros_like(slots,bool)
    for slot,source in enumerate(sources):
        i,j=np.nonzero((slots==slot)&(audit['weights']>0))
        if not len(i):
            continue
        ux,uy=sx[i,j],sy[i,j]
        first=source['depth_axial_m'][uy,ux]
        pose=views[slot]['c2w']
        ray=np.column_stack([ux+.5,uy+.5,np.ones(len(i))]) @ np.linalg.inv(views[slot]['K']).T
        point=(ray*first[:,None])@pose[:3,:3].T+pose[:3,3]
        z=((point-cam[:3,3])@cam[:3,:3])[:,2]
        agree[i,j]=(source['center_visible'][uy,ux] & (source['object_id'][uy,ux]==oid[i])
                    & (np.abs(z-depth[i])<=.05*depth[i]))
    match=(known[y,x] & ref['valid'][y,x] & (oid!=ref['object_id'][y,x])
           & (depth>ref['gt'][y,x]) & ((audit['weights']*agree).sum(1)>.5))
    mask=K.new_tensor(match,dtype=torch.bool)
    changed_xyz=hidden.means.clone()
    changed_xyz[mask] *= (K.new_tensor(depth[match])/hidden.means[mask,2])[:,None]
    changed_rgb=hidden.colors.clone()
    changed_rgb[mask]=K.new_tensor(color[y[match],x[match]])
    return match,changed_xyz,changed_rgb


def scene_rays(world,frame,focus,offset,mask):
    """Trace the same physical K64 origins and sensor pixel centers on the GT mesh."""
    camera=world.cameras[frame-1]
    shift=np.r_[offset,0.]
    cam_ray=world.rays[mask.ravel()]
    origin=camera[:3,3]+camera[:3,:3]@shift
    point,tri=world.cast(frame,origin,(cam_ray*focus-shift)@camera[:3,:3].T)
    good=tri>=0
    identity=np.zeros(len(tri),np.int32)
    identity[good]=world.tri_obj[tri[good]]
    visible,inside,center_first,_=world.visible(frame,point,identity)
    known=inside & good & np.isfinite(center_first).all(-1)
    expected=known & ~visible
    blocked=known & visible & np.isin(identity,world.fg)
    return known,expected,blocked


def trace_arms(visible,hidden,peeled,matched,xyz,colors,world,frame,K,focus,offsets,fill,truth,mask):
    mask_t=torch.as_tensor(mask,device=K.device)
    merged={}
    if hidden is not None:
        for arm,args in (('Query',{}),('Color',dict(colors=colors)),('Position',dict(means=xyz)),
                         ('Both',dict(means=xyz,colors=colors))):
            merged[arm]=merge_layers(visible,replace(hidden,**args))
        q=merged['Query']
        k=len(visible.means)
        tags=q.colors.new_zeros((len(q.means),2))
        tags[k:,0]=K.new_tensor(matched)
        tags[k:,1]=1-tags[k:,0]
        signal=q.colors*(tags.sum(1,keepdim=True))
        merged['Query']=replace(q,colors=torch.cat((q.colors,tags,signal),dim=1))
    else:
        merged={a:visible for a in ('Color','Position','Both')}
    merged.update(F2=visible,Peeled=merge_layers(visible,peeled))
    sums={k:torch.zeros(512,512,3,device=K.device) for k in ARMS}
    partitions={k:dict(rays=0,query_weight=0.,visible_T=0.,query_rgb_l1=0.,delta=np.zeros((int(mask.sum()),3)))
                for k in (*GROUPS,'unmatched_content','matched_content')}
    matched_pixel=np.zeros(int(mask.sum()),bool)
    leak_count=np.zeros(int(mask.sum()),np.int32)
    ray_offsets=offsets.cpu().numpy()
    for i in range(0,len(offsets),4):
        sl=slice(i,i+4)
        out,alpha=raster(visible,K,focus,offsets[sl],512,512,return_alpha=True)
        before=(out+(1-alpha[...,None])*fill[sl]).clamp(0,1)
        sums['F2']+=before.sum(0)
        if hidden is None:
            query=before
            weight=before.new_zeros((*before.shape[:-1],2))
            rgb=before.new_zeros(before.shape)
        else:
            out,a=raster(merged['Query'],K,focus,offsets[sl],512,512,return_alpha=True)
            query=(out[...,:3]+(1-a[...,None])*fill[sl]).clamp(0,1)
            weight,rgb=out[...,3:5],out[...,5:]
        sums['Query']+=query.sum(0)
        for key in ('Color','Position','Both','Peeled'):
            sums[key]+=raster(merged[key],K,focus,offsets[sl],512,512,fill[sl]).clamp(0,1).sum(0)
        delta=(query-before)[:,mask_t].cpu().numpy()
        hit=weight[:,mask_t].cpu().numpy()
        query_rgb=rgb[:,mask_t].abs().sum(-1).cpu().numpy()
        transmission=(1-alpha[:,mask_t]).cpu().numpy()
        for j,offset in enumerate(ray_offsets[sl]):
            known,expected,blocked=scene_rays(world,frame,focus,offset,mask)
            total=hit[j].sum(1)
            contributed=total>=THRESHOLD
            matched_pixel |= hit[j,:,0]>=THRESHOLD
            leak_count += blocked & contributed
            flags=(expected&contributed,expected&~contributed,blocked&contributed,
                   known&~expected&~blocked&contributed,known&~expected&~contributed,~known,
                   hit[j,:,1]>=THRESHOLD,hit[j,:,0]>=THRESHOLD)
            for entry,active in zip(partitions.values(),flags,strict=True):
                entry['rays']+=int(active.sum())
                entry['query_weight']+=float(total[active].sum(dtype=np.float64))
                entry['visible_T']+=float(transmission[j,active].sum(dtype=np.float64))
                entry['query_rgb_l1']+=float(query_rgb[j,active].sum(dtype=np.float64))
                entry['delta'][active]+=delta[j,active]
    linear={k:(v/len(offsets)).cpu().numpy() for k,v in sums.items()}
    images={k:gallery.display(v) for k,v in linear.items()}
    errors={k:np.square(v[mask].astype(np.float64)-truth[mask]).sum(1) for k,v in images.items()}
    subset={'all':np.ones(len(matched_pixel),bool),'corresponding':matched_pixel}
    pairs={name:dict(pixels=int(active.sum()),sse={k:float(v[active].sum()) for k,v in errors.items()}) for name,active in subset.items()}
    # Allocate display-space SSE difference using EXACT integration on linear ray deltas.
    # Chain factor is the per-channel secant of display transfer across mean F2 and mean Query.
    dlinear=linear['Query'][mask]-linear['F2'][mask]
    ddisplay=images['Query'][mask]-images['F2'][mask]
    secant=np.divide(ddisplay,dlinear,out=np.zeros_like(dlinear),where=np.abs(dlinear)>1e-8)
    coef=(images['Query'][mask]+images['F2'][mask]-2*truth[mask])*secant/len(offsets)
    allocated=np.zeros(len(matched_pixel))
    for name,entry in partitions.items():
        effect=(entry.pop('delta')*coef).sum(1)
        entry['query_minus_f2_sse']=float(effect.sum())
        entry['positive_sse']=float(np.clip(effect,0,None).sum())
        if name in GROUPS:
            allocated+=effect
    balance=float(np.abs(allocated-(errors['Query']-errors['F2'])).sum())
    leak=np.zeros(mask.shape,np.float32)
    leak[mask]=leak_count/len(offsets)
    return dict(pairs=pairs,ray_groups=partitions,matched_original_rays=partitions['matched_content']['rays'],
                all_rays=int(mask.sum())*len(offsets),sse_allocation_residual_l1=balance),images,leak


@torch.inference_mode()
def run(only=()):
    configure_gpu(12)
    cv2.setNumThreads(1)
    network=optics.query_net()
    units={u.name:u for u in library_unit_paths('dev')}
    previous=None
    inputs=list(packets(BASELINE if BASELINE.is_dir() else ATTR.parent/BASELINE.name))
    if len(inputs)!=45:
        raise ValueError('Expected the 45 frozen development input packets')
    for scene,frame,_,meta in inputs:
        slug=scene.split('-')[1]
        if only and f'{slug}/{frame}' not in only:
            continue
        dest=OUT/'frames'/scene/f'f{frame:03d}'
        if dest.with_suffix('.json').is_file():
            continue
        case=next(c for c in meta['cases'] if c['focus_index']==1 and c['fstop']==1.4)
        unit=units[scene]
        if previous!=scene:
            sources=gt_sources(unit)
            world=StaticWorld(unit/'labels/scene-geometry.npz',512)
            views,memory=optics.base.gallery.scene_views(dict(unit=unit))
            previous=scene
        start=monotonic()
        x,_=optics.base.sample(('B',scene,TRAIN_FRAMES.index(frame)))
        K=x['K'][0]
        ref=reference_labels(unit,frame)
        depth=K.new_tensor(np.where(ref['valid']&(ref['gt']>0),ref['gt'],1e4))
        visible=pixel_layer(x['rgb'][0].permute(1,2,0),depth,K,torch.eye(4,device=K.device))
        peel=peeled_truth(unit,scene,frame)
        focus=case['gt_focus']
        peeled,_=oracle_hidden(peel,ref,depth,K,focus,1.4)
        store,bands=query_set(views,memory,frame,depth,K,meta['cases'])
        used=store.active('native',focus,1.4)
        audit={}
        hidden=optics.base.hidden_cloud(network,store,dict(frame=frame,input='native',case=dict(case,focus_m=focus)),
                                      K,depth,bands[case['id']],indices=used,placement_depth=depth,audit=audit)
        matched,xyz,colors=corresponding(hidden,audit,store.features,sources,views,frame,ref,peel,K)
        rays=aperture_disk(64,.05/(2*1.4),device=K.device,dtype=K.dtype)
        fill=f2_for(unit,None,frame,x,focus,rays, version="v1")
        truth,masks=cached_case(scene,frame,case['id'])
        mask=masks['far_recoverable']
        stats,images,leak=trace_arms(visible,hidden,peeled,matched,xyz,colors,world,frame,K,focus,rays,fill,truth,mask)
        old=ATTR/'frames'/scene/f'f{frame:03d}.npz'
        with np.load(old) as archived:
            parity={k:float(np.max(np.abs(images[k] - archived[f"{case['id']}/GT_{src}"])))
                    for k,src in (('F2','F2'),('Query','Query'),('Peeled','peeled'))}
        save_npz(dest.with_suffix('.npz'),**images,truth=truth,mask=mask,leak=leak)
        save_json(dest.with_suffix('.json'),dict(scene=scene,frame=frame,focus_m=focus,
                  surfels=int(len(matched)),matched_surfels=int(matched.sum()),parity_max_abs=parity,
                  wall_seconds=monotonic()-start,**stats))
        print('GT_HIDDEN',slug,frame,int(matched.sum()),len(matched),parity,round(monotonic()-start,2),flush=True)


def reduction(frames):
    pair={}
    for support in ('all','corresponding'):
        rows=[r['pairs'][support] for r in frames]
        n=sum(r['pixels'] for r in rows)
        arms={a:pool(dict(pixels=r['pixels'],sse=r['sse'][a]) for r in rows) for a in ARMS}
        q,c,p,b,ideal=(arms[k]['sse'] for k in ('Query','Color','Position','Both','Peeled'))
        pair[support]=dict(pixels=n,arms=arms, effects=dict(color=c-q,position=p-q,interaction=b-c-p+q,
                                                           both=b-q,remaining_to_peeled=b-ideal))
    ray={k:{m:sum(r['ray_groups'][k][m] for r in frames) for m in frames[0]['ray_groups'][k]}
         for k in frames[0]['ray_groups']}
    return dict(pairs=pair,rays=ray,all_rays=sum(r['all_rays'] for r in frames),
                matched_original_rays=sum(r['matched_original_rays'] for r in frames),
                matched_surfels=sum(r['matched_surfels'] for r in frames),surfels=sum(r['surfels'] for r in frames))


def panel(scene,frame):
    with np.load(OUT/'frames'/scene/f'f{frame:03d}.npz') as file:
        truth,mask,leak=(file[k] for k in ('truth','mask','leak'))
        crop=gallery.largest_error_crop(file['Query'],truth,mask)
        imgs=[gallery.rgb_image(v).crop(crop) for v in (truth,*(file[k] for k in ARMS))]
        errs=[None]+[image_scalar(np.abs(file[k]-truth).mean(-1),.25,cv2.COLORMAP_INFERNO).crop(crop) for k in ARMS]
        blocked=[image_scalar(leak,1.,cv2.COLORMAP_INFERNO).crop(crop)]+[None]*len(ARMS)
    path=OUT/f'dev{scene.split("-")[1]}-f{frame:03d}-paired.png'
    draw_grid(path,f'dev{scene.split("-")[1]} f{frame:03d} · 真值可见几何 · 远焦 f/1.4',
              ('Cycles',*ARMS),[('同一局部',imgs),('显示 RGB 绝对差 0–0.25',errs),('被遮挡光线 Query 漏光率 0–1',blocked)])
    return path.name


def report():
    rows=[read(p) for p in sorted((OUT/'frames').glob('*/*.json'))]
    if len(rows)!=45:
        raise ValueError('Expected all 45 f/1.4 far development cases')
    if max(max(r['parity_max_abs'].values()) for r in rows)>1e-5:
        raise ValueError('Fixed-geometry controls differ from the archived attribution')
    by_scene=defaultdict(list)
    for r in rows:
        if sum(r['ray_groups'][k]['rays'] for k in GROUPS)!=r['all_rays']:
            raise ValueError('Exclusive ray groups do not partition the domain')
        by_scene[r['scene']].append(r)
    total=reduction(rows)
    per={s:reduction(v) for s,v in by_scene.items()}
    changes={s:v['pairs']['all']['arms']['Query']['psnr']-v['pairs']['all']['arms']['F2']['psnr'] for s,v in per.items()}
    harmed={s:max(GROUPS,key=lambda k:per[s]['rays'][k]['positive_sse']) for s in per if changes[s]<0}
    best,worst=max(changes,key=changes.get),min(changes,key=changes.get)
    required=next(s for s in per if s.startswith('development-005-'))
    pictures=[]
    for s in dict.fromkeys((worst,best,required)):
        records=by_scene[s]
        if s==required:
            frame=30
        else:
            objective=lambda r:r['pairs']['all']['sse']['Query']-r['pairs']['all']['sse']['F2']
            frame=(max if s==worst else min)(records,key=objective)['frame']
        pictures.append(panel(s,frame))
    result=dict(protocol=dict(case='f/1.4, GT focus, f001/f030/f060, 15 dev scenes; attribution far_recoverable mask and unchanged K64.',
        identity='At projected hidden mean, peeled label deeper than the center hit, different object. More than half of Query provenance weight on the same peeled object, with GT source axial depth agreement within 5% in the target camera.',
        rays='Trace exact aperture-camera origins and pixel centers on the GT mesh. Present iff alpha-composited Query mass >=.001. Matched image support requires a matched rendered ray, fixed across factorial arms.',
        allocation='Exclusive groups allocate exact integrated display SSE via linear ray deltas and the secant of the display transfer. Match/unmatched optical-mass labels overlap the exclusive groups.',
        query_existence='This released Query uses its own opacity head. Effective mass is the composited opacity times incoming transmittance, read via raster tags.',
        reference='S2 recolors where clean source evidence exists and elsewhere falls back to F2. Peeled is the GT depth/color layer obtained without the foreground.'),
        global_=total,scenes=per,scene_query_delta_db=changes,dominant_harm=harmed,panels=pictures,
        verified_original_cases=len(rows),maximum_control_rgb_delta=max(max(r['parity_max_abs'].values()) for r in rows),
        sse_allocation_residual_l1=sum(r['sse_allocation_residual_l1'] for r in rows))
    save_json(OUT/'summary.json',result)
    save_json(RECORD,result)
    names=dict(present_expected='应出现且有贡献',missing_expected='应出现但缺失',ghost_blocked='前景应挡却有贡献',
               ghost_elsewhere='其他幽灵贡献',silent='无需补且基本静默',unknown='真值未知',
               unmatched_content='无可对应表面的 Query 有贡献',matched_content='可对应的 Query 有贡献')
    lines=['# 真值可见几何下的隐藏层归因', '', '## 怎么读', '',
           '15 场 × 3 帧，f/1.4 远焦，真值几何、同一 K64、同一 F2，评分域沿用 BokehMe 归因。'
           '配对只更改可对应 Query 高斯的颜色、轴向放置，或两者。所有其他高斯属性固定。'
           '“可对应子集”是原 Query 至少一条采样光线有 ≥0.001 的可对应质量的像素。光线表另外在原始采样级报告。',
           'S2 在有干净来源证据处换色，其余回退 F2。Peeled 直接用剥离真值隐藏层。',
           'SSE 改变量为负表示改善。位置和颜色的交互为 SSE(两者)−SSE(位置)−SSE(颜色)+SSE(Query)。'
           '光线分组用真值网格判断，Query 实际贡献用混合栅格的标记通道读取。'
           '组归因先在像素内汇总线性光线改变量，再用显示转换的割线把总 SSE 差分配到各组。'
           '真值只有积分后的 RGB，因此该分配无需把 K64 成片真值误用为每条光线的独立 RGB 标签。',
           '', '## 配对替换', '', '| 支持域 | 像素 | F2 | Query | 颜色 | 位置 | 两者 | 剥离 | 色 ΔSSE | 位 ΔSSE | 交互 | 两者剩余到剥离 SSE |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in total['pairs'].items():
        cells=[f"{v['arms'][a]['psnr']:.2f}" for a in ARMS]+[f"{v['effects'][j]:+.3f}" for j in ('color','position','interaction','remaining_to_peeled')]
        lines.append(f"| {k} | {v['pixels']:,} | "+' | '.join(cells)+' |')
    lines+=['', '## 光线分组', '', '| 组 | 光线 | 可见层剩余 T | Query 混合权重 | Query RGB 贡献 L1 | 对 ΔSSE 的有符号贡献 |',
            '|---|---:|---:|---:|---:|---:|']
    for k,r in total['rays'].items():
        n=r['rays']
        lines.append(f"| {names[k]} | {n:,} | {r['visible_T']/max(n,1):.5f} | {r['query_weight']/max(n,1):.5f} | "
                     f"{r['query_rgb_l1']/max(n,1):.5f} | {r['query_minus_f2_sse']:+.3f} |")
    lines+=['','前六组互斥。末两组按 Query 质量标记，可与前六组同时出现。',
            f"进入光学的 Query 高斯中有 {total['surfels']-total['matched_surfels']:,}／{total['surfels']:,} 未通过同表面对应。"
            f"在 {total['all_rays']:,} 条评分光线中，有 {total['matched_original_rays']:,} 条光线由对应组贡献至少 0.001 混合质量。",
            '', '## 逐场景', '',
            '| 场景 | Query−F2 dB | 正向 SSE 最大组 | 该组正向 SSE | 颜色／位置／交互 ΔSSE |',
            '|---|---:|---|---:|---:|']
    for s,v in per.items():
        g=harmed.get(s)
        fields='／'.join(f"{v['pairs']['all']['effects'][k]:+.3f}" for k in ('color','position','interaction'))
        mass=f"{v['rays'][g]['positive_sse']:.3f}" if g else '—'
        lines.append(f"| dev{s.split('-')[1]} | {changes[s]:+.2f} | {names.get(g,'—')} | {mass} | {fields} |")
    lines+=['',*[f'- [{p}]({p})' for p in pictures], '']
    (OUT/'汇总.md').write_text('\n'.join(lines))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--only',nargs='*',default=[])
    cli.add_argument('--report',action='store_true')
    a=cli.parse_args()
    report() if a.report else run(a.only)
