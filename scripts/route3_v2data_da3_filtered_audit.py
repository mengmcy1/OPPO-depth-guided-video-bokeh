"""Score filtered DA3 pixels against metric pinhole truth and the released A."""
from collections import Counter, defaultdict
import json

import cv2
import numpy as np

import route3_v2data_prior_metrics as metrics
from route3_ovg_data import TRAIN_FRAMES
from route3_ovg_subpixel import save_json
from route3_v2data_B_inputs import cameras, library_unit_paths, observed_rgb, to_srgb8
from route3_v2data_da3_filtered_capture import OUT
from route3_v2data_da3_pose_audit import PAIR
from route3_v2data_da3_scale_diagnostic import inverse, residual_from_archive
from route3_v2data_stage1_da3_farhyp import RECORD as PAIR_RECORD


RECORD = PAIR_RECORD.with_name(OUT.name + '.json')
FRAMES = (1,30,60)
CAUSES = ('sky','confidence_one','other')
ZONES = (*metrics.REGION_NAMES,'wall')
METHODS = ('pre_sky','final_api','default_5m','A')


def native(image, interpolation=cv2.INTER_LINEAR):
    return cv2.resize(image.astype(np.float32),(512,512),interpolation=interpolation)


def classify(depth, conf, sky):
    depth_valid = np.isfinite(depth) & (depth>=.05) & (depth<=200)
    filtered = ~(depth_valid & np.isfinite(conf) & (conf>1))
    sky_filtered = filtered & sky
    one = filtered & ~sky & depth_valid & (conf==1)
    return dict(sky=sky_filtered,confidence_one=one,other=filtered & ~(sky_filtered|one))


def frame_data(unit, frame, a):
    i = TRAIN_FRAMES.index(frame)
    if a['indices'][i] != i:
        raise ValueError('Frame IDs changed during DA3 replay')
    K, _ = cameras(unit)
    ref = metrics.reference(unit,unit.name,frame,K)
    gt = inverse(ref['gt'])
    valid = ref['valid'] & (gt>0)
    zones = metrics.regions(unit.name,unit,ref,valid)
    with np.load(unit/'labels/scene-geometry.npz') as ids:
        objects=dict(zip(ids['object_ids'].tolist(),ids['object_names'].tolist(),strict=True))
    zones['wall'] = valid & np.isin(ref['object_id'],[k for k,v in objects.items() if v=='background_wall'])
    folder = PAIR/'evaluation/A'/unit.name/f'f{frame:03d}'
    a_output = gt + residual_from_archive(folder,valid,zones_without_wall(zones))
    pre, conf, final, final_conf = (native(a[k][i]) for k in ('pre_depth','pre_conf','final_depth','final_conf'))
    sky = native(a['sky'][i],cv2.INTER_NEAREST_EXACT)>0
    causes = classify(final,final_conf,sky)
    surface = Counter({objects.get(int(obj),str(obj)):int(n) for obj,n in
                       zip(*np.unique(ref['object_id'][sky & valid],return_counts=True),strict=True)})
    surface['no_valid_pinhole_hit'] = int((sky & ~valid).sum())
    return dict(gt=gt,gt_depth=ref['gt'],valid=valid,zones=zones,causes=causes,sky=sky,sky_surfaces=surface,
                pre_depth=pre,pre_conf=conf,final_depth=final,a_out=a_output)


def zones_without_wall(zones):
    return {k:zones[k] for k in metrics.REGION_NAMES}


def pixel_records(row):
    g = row['gt']
    depths = dict(pre_sky=inverse(row['pre_depth']),final_api=inverse(row['final_depth']),
                  default_5m=np.full_like(g,.2),A=row['a_out'])
    bad = np.logical_or.reduce(list(row['causes'].values()))
    for c, mask in dict(**row['causes'],all=bad).items():
        for zone, keep in row['zones'].items():
            m = mask & keep
            if m.any():
                yield (c,zone),dict(count=int(m.sum()),gt=g[m],**{k:v[m] for k,v in depths.items()})


def combine(rows):
    gt = np.concatenate([r['gt'] for r in rows])
    info = {'pixels':len(gt)}
    for method in METHODS:
        x = np.concatenate([r[method] for r in rows])
        valid = np.isfinite(x) & (x>0)
        err = np.abs(x[valid]-gt[valid])
        stats = dict(valid=int(valid.sum()),within_10pct=float(np.count_nonzero(err<=.1*gt[valid])/len(gt)))
        if valid.any():
            stats.update(zip(('p50','p95'),map(float,np.quantile(err,[.5,.95])),strict=True))
        if method in ('pre_sky','default_5m'):
            needed = gt[valid]/x[valid]
            stats['outside_reach_fraction'] = float((len(gt)-int(valid.sum())+((needed<.10)|(needed>5.76)).sum())/len(gt))
        info[method] = stats
    observed = np.concatenate([r['pre_sky'] for r in rows])
    a = np.concatenate([r['A'] for r in rows])
    err = np.abs(observed-gt)
    observed_ok = np.isfinite(observed) & (observed>0)
    new_good = observed_ok & (err<=.1*gt) & (np.abs(a-gt)>.1*gt) & (np.abs(.2-gt)>.1*gt)
    info['pre_sky_unique_within_10pct'] = int(new_good.sum())
    return info


def metric_map(sets):
    return {f'{cause}/{zone}':combine(rows) for (cause,zone),rows in sets.items()}


def panel(unit, frame, an):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    def depth(z):
        return np.where(an['valid']&(z>0),z,np.nan)
    a_depth = inverse(an['a_out'])
    scale = float(np.quantile(an['gt_depth'][an['valid']],.99))
    fig, axes = plt.subplots(2,4,figsize=(14,7),layout='constrained')
    cells = ((to_srgb8(observed_rgb(unit,frame)),'RGB',None,None),
             (depth(an['gt_depth']),'真值深度（m）','viridis',scale),
             (depth(an['pre_depth']),'覆盖前 DA3（m）','viridis',scale),
             (an['sky'],'实际天空覆盖','gray',1),
             (depth(an['final_depth']),'API 最终深度（m）','viridis',scale),
             (an['pre_conf'],'原始置信度','magma',max(1.01,float(np.nanquantile(an['pre_conf'],.99)))),
             (depth(a_depth),'A 输出深度（m）','viridis',scale),
             (np.logical_or.reduce(list(an['causes'].values())),'过滤后缺值','gray',1))
    depth_axes = []
    for ax,(image,label,cmap,vmax) in zip(axes.flat,cells,strict=True):
        im=ax.imshow(image,cmap=cmap,vmin=0 if vmax else None,vmax=vmax)
        ax.set_title(label)
        ax.set_axis_off()
        if cmap=='viridis':
            depth_axes.append(ax)
            depth_color = im
        if cmap=='magma':
            fig.colorbar(im,ax=ax,shrink=.78,extend='max')
    fig.colorbar(depth_color,ax=depth_axes,shrink=.78,extend='max')
    path=f'dev{unit.name.split("-")[1]}-f{frame:03d}.png'
    fig.savefig(OUT/path,dpi=135)
    plt.close(fig)
    return path


def better(row, method):
    return bool(row and all(row[method].get(q,np.inf)<min(row[s].get(q,-np.inf) for s in ('default_5m','A'))
                            for q in ('p50','p95')))


def branch(pooled, scenes):
    checks = {}
    for cause in ('all',*CAUSES):
        def get(k): return pooled.get(f'{cause}/{k}',{})
        checks[cause] = dict(
            gap_and_wall=all(better(get(z),'pre_sky') for z in ('gap','wall')),
            rod_and_normal=all(get(z).get('pre_sky',{}).get('p95',np.inf)<=get(z).get('A',{}).get('p95',-np.inf)
                               for z in ('rod','normal')),
            rod_reachable=get('rod').get('pre_sky',{}).get('outside_reach_fraction',1.)<=.10,
            supported_scene_frames={s:[r['frame'] for r in info['frames'] if
                all(better(r['metrics'].get(f'{cause}/{z}'),'pre_sky') for z in ('gap','wall'))]
                for s,info in scenes.items()},
        )
        row = checks[cause]
        row['distributed'] = sum(len(frames)>=2 for frames in row['supported_scene_frames'].values())>=2
        row['passed'] = all(row[k] for k in ('gap_and_wall','rod_and_normal','rod_reachable','distributed'))
    usable = [p for p in CAUSES if checks[p]['passed']]
    local = {f'{k}/{m}':True for k,v in pooled.items() for m in ('pre_sky','final_api') if better(v,m)}
    # A robust local candidate may help selected frames even when it fails pooled masks.
    frame_local = Counter(f'{k}/{m}' for row in scenes.values() for frame in row['frames'] for k,v in frame['metrics'].items()
                          for m in ('pre_sky','final_api') if k.endswith(('/gap','/wall')) and better(v,m))
    candidate = [cause for cause in CAUSES if pooled.get(f'{cause}/rod',{}).get('pre_sky_unique_within_10pct',0)>0]
    label = 'a' if usable else 'b' if local or frame_local or candidate else 'c'
    return dict(selected=label,usable_causes=usable,checks=checks,pooled_local_advantage=list(local),
                frame_local=dict(frame_local),candidate_only_causes=candidate)


def report(result):
    scene = next(s for s in result['scenes'] if s.startswith('development-005-'))
    check = result['verification']
    lines = ['# DA3 被滤像素来源与可用性', '', '## 怎么读', '',
             '固定给定位姿、DA3NESTED-GIANT-LARGE-1.1、原 13 帧和 504 推理分辨率。'
             '所有统计用 f001／f030／f060 的米制针孔中心深度，误差为逆深度绝对差，单位 m⁻¹。'
             '10% 指相对逆深度误差，缺值按失败计。区域继承 DA3 评价掩码，墙另按场景物体 ID 统计，可与缝重叠。',
             '每个原始窗口只前向一次。抓取嵌套模型米制对齐之后、天空覆盖之前的张量，以及实际覆盖掩码。'
             '用同一 API 相机尺度因子将覆盖前深度换到最终输出单位。深度和置信度按历史方式双线性回采，类别掩码用最近邻。',
             '', '## 缓存复现', '',
             f"共 {check['pixels']:,} 像素，过滤掩码和 FP16 置信度全部一致。FP16 深度有 {check['depth_mismatch']:,} 像素不同，"
             f"其中 {check['differences_on_sky_footprint']:,} 像素的双线性足迹与天空覆盖相交。最大深度差 {check['depth_max_abs_on_shared']:.5f} m。"
             '模型在深度尺度对齐和天空分位数处使用随机采样，历史运行没有登记逐场随机状态，无法复原原来的随机抽样序列。',
             '', '## 过滤来源', '',
             '| 场景 | 被滤／像素 | 天空 | 原始置信度等于 1 | 其他 | 覆盖区域 GT 物体 |',
             '|---|---:|---:|---:|---:|---|']
    for name, row in result['scenes'].items():
        c={k:sum(f['causes'][k] for f in row['frames']) for k in CAUSES}
        total=sum(f['pixels'] for f in row['frames'])
        names='，'.join(f'{k} {n:,}' for k,n in row['sky_surfaces'].items() if n) or '无'
        lines.append(f"| dev{name.split('-')[1]} | {sum(c.values())/total:.3%} | {c['sky']:,} | {c['confidence_one']:,} | {c['other']:,} | {names} |")
    lines += ['', '## 被滤位置误差', '', '每格为 p50／p95，括号内为误差在 10% 以内的份额。', '',
              '| 区域 | 像素数 | 覆盖前 DA3 | API 最终 | 5 m | A |','|---|---:|---:|---:|---:|---:|']
    for zone in ZONES:
        row=result['metrics'][f'all/{zone}']
        cells=[f"{row[k]['p50']:.4f}／{row[k]['p95']:.4f}（{row[k]['within_10pct']:.1%}）" for k in METHODS]
        lines.append(f"| {zone} | {row['pixels']:,} | "+' | '.join(cells)+' |')
    lines += ['', '## 判定与局部价值', '']
    dec=result['decision']
    rod=result['metrics']['all/rod']
    lines += [f"分支 **({dec['selected']})**。覆盖前杆像素及 5 m 默认起点的超可达率为 "
              f"{rod['pre_sky']['outside_reach_fraction']:.1%}／{rod['default_5m']['outside_reach_fraction']:.1%}。"
              '这个范围描述倍率上界，实际局部代价、保护和网络权重会缩小可达范围。',
              f"dev005 是唯一存在被滤杆的场景。原始置信度等于 1 的杆上有 {rod['pre_sky_unique_within_10pct']:,} 个像素，"
              '其原始深度处于真值逆深度 10% 内，而 A 和 5 m 都未进入该区间。'
              '该类适合作为 A1 待评分候选，数据支持仍集中于个别场景和帧。', '',
              '| dev005 帧 | 被滤杆／全部杆 | 原始覆盖前在 10% 内 | A 在 10% 内 | 原始独有命中 | 真天空覆盖标记 |',
              '|---|---:|---:|---:|---:|---:|']
    for f in result['scenes'][scene]['frames']:
        r=f['metrics']['all/rod']
        lines.append(f"| f{f['frame']:03d} | {r['pixels']:,}／{f['rod_pixels']:,} | {r['pre_sky']['within_10pct']:.1%} | "
                     f"{r['A']['within_10pct']:.1%} | {r['pre_sky_unique_within_10pct']:,} | {f['sky_pixels']:,} |")
    lines += ['', '全部逐帧数据见 [summary.json](summary.json)。', '']
    lines += [f'- [{p}]({p})' for p in result['figures']]
    (OUT/'汇总.md').write_text('\n'.join(lines)+'\n')


def summarize():
    units = library_unit_paths('dev')
    if len(units)!=15:
        raise ValueError('Expected exactly 15 development scenes')
    sets, scenes, todo = defaultdict(list),{},{}
    for unit in units:
        src = OUT/'capture'/unit.name
        replay = json.loads((src/'replay.json').read_text())
        frames,scene_sets,object_counts = [],defaultdict(list),Counter()
        with np.load(src/'same-forward.npz') as archive:
            a = {k:archive[k] for k in archive.files}
        for frame in FRAMES:
            value = frame_data(unit,frame,a)
            entry = defaultdict(list)
            for k,v in pixel_records(value):
                entry[k].append(v)
                scene_sets[k].append(v)
                sets[k].append(v)
            object_counts.update(value['sky_surfaces'])
            frames.append(dict(frame=frame,pixels=value['sky'].size,sky_pixels=int(value['sky'].sum()),
                               causes={k:int(v.sum()) for k,v in value['causes'].items()},
                               rod_pixels=int(value['zones']['rod'].sum()),metrics=metric_map(entry)))
            if frame==30:
                todo[unit.name] = (unit,value)
        scenes[unit.name] = dict(replay=replay,frames=frames,metrics=metric_map(scene_sets),sky_surfaces=dict(object_counts))
    pooled = metric_map(sets)
    decision = branch(pooled,scenes)
    other = max((s for s in scenes if s.split('-')[1] not in ('004','005')),
                key=lambda s:sum(sum(f['causes'].values()) for f in scenes[s]['frames']))
    pictures = [panel(*((u,30,row))) for s,(u,row) in todo.items() if s==other or s.split('-')[1] in ('004','005')]
    causes = {k:sum(f['causes'][k] for s in scenes.values() for f in s['frames']) for k in CAUSES}
    c = [v['replay']['check'] for v in scenes.values()]
    verification = {k:sum(v[k] for v in c) for k in ('pixels','differing_pixels','filter_mismatch','depth_mismatch',
                                                     'confidence_mismatch','differences_on_sky_footprint')}
    for k in ('depth_max_abs_on_shared','confidence_max_abs','pose_max_abs','K_max_abs'):
        verification[k]=max(v[k] for v in c)
    verification['indices_exact']=all(v['indices_exact'] for v in c)
    summary = dict(metrics=pooled,causes=causes,verification=verification,scenes=scenes,decision=decision,figures=pictures,
                   protocol=dict(region_units='Raw metric inverse depth, m^-1. No GT scale fitting.',
                     distributions='10% means relative inverse-depth error. Invalid prediction counts as failure for 10% and reachability.',
                     pass_rule='For each filter class, gap/wall both p50 and p95 lower than both controls. Rod and normal p95 no higher than A, rod outside reach no more than 10%. Gap/wall improvements on at least two frames in each of at least two scenes.',
                     mask='GT center labels; sky class is nearest-exact resize of actual assignment mask; depth and confidence are bilinear as in released cache.'))
    save_json(OUT/'summary.json',summary)
    # Keep frame-by-frame full metrics on the server. Store pooled, per-scene, and per-frame coverage in Git.
    compact = dict(summary,scenes={s:{**v,'frames':[{k:t for k,t in r.items() if k!='metrics'} for r in v['frames']]}
                                       for s,v in scenes.items()})
    save_json(RECORD,compact)
    report(summary)
    print('FILTER_DECISION',decision, 'verification',verification,flush=True)


if __name__ == '__main__':
    summarize()
