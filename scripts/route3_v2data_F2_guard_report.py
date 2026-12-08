"""Pool the reconstructed F2 sequences, immutable static denominators and audit scope."""
from collections import defaultdict,Counter
from pathlib import Path
import json
import numpy as np
import cv2

from route3_v2data_F2_guard import (OUT,OLD,CORRECTION,RECORD,CONFIG,FRAMES,PREVIOUS,plan,array,read,ROOT,save_json,
    library_unit_paths)
from route3_v2data_F2_guard_eval import ALL,DIAG,changed_set,STATIC_GT
from route3_v2data_A_modules import OUT as MODULES
from route3_v2data_A_video import region_sse,pool,draw_grid,rgb_image,image_scalar
from route3_v2data_A_video_report import quantiles
from route3_v2data_bokehme_attribution import cached_case

OLD_BASE=read(OLD/'summary.json')
OLD_CORRECTED=read(CORRECTION/'summary.json')
NEW_ARMS=ALL+tuple('A/'+a for a in DIAG)


def continuous():
    frames={};overall_values=defaultdict(list);overall_denom=defaultdict(int);overall_opt=defaultdict(list)
    for name in plan()['scenes']:
        old=[array(OLD/'films'/name/f'f{f:03d}.npz') for f in FRAMES]
        cor=[array(CORRECTION/'films'/name/f'f{f:03d}.npz') for f in FRAMES]
        new=[array(OUT/'continuous'/name/f'f{f:03d}.npz') for f in FRAMES]
        scores=[read(OUT/'continuous'/name/f'f{f:03d}.json') for f in FRAMES]
        prior=[read(OLD/'films'/name/f'f{f:03d}.json') for f in FRAMES]
        alt=[read(CORRECTION/'films'/name/f'f{f:03d}.json') for f in FRAMES]
        supports=[array(OLD/'supports'/name/f'f{f:03d}.npz') for f in FRAMES]
        pairs=[array(PREVIOUS/'truth'/name/f'pair-{a:03d}-{b:03d}.npz') for a,b in zip(FRAMES[:-1],FRAMES[1:])]
        metrics={};rows=[]
        def source(i,a):
            if a.startswith('A/'):return new[i][a],scores[i]['scores'][a]
            if 'guard/'+a in new[i]:return new[i]['guard/'+a],scores[i]['scores']['guard/'+a]
            if a in cor[i]:return cor[i][a],alt[i]['scores'][a]
            return old[i][a],prior[i]['scores'][a]
        for i,f in enumerate(FRAMES):
            oldscores={a:(alt[i]['scores'][a] if a in alt[i]['scores'] else prior[i]['scores'][a]) for a in ALL}
            rows.append(dict(frame=f,changed=scores[i]['changed'],old=oldscores,new={a:source(i,a)[1] for a in NEW_ARMS}))
        for a in NEW_ARMS:
            mode='fixed' if a in ('e','BokehMe-e') else 'tracking'
            e=[source(i,a)[0]-old[i]['GT_'+mode] for i in range(len(FRAMES))]
            opt={r:pool([q['new'][a][r] for q in rows]) for r in ('far','full')}
            for r in opt:overall_opt[a,r].extend(q['new'][a][r] for q in rows)
            vals=defaultdict(list);denom=defaultdict(int);pairrows=[]
            for i,p in enumerate(pairs):
                src,tar,w=p['source'],p['target'],p['weights']
                r=np.abs((e[i+1].reshape(-1,3)[tar]*w[...,None]).sum(1)-e[i].reshape(-1,3)[src]).mean(-1)
                z={}
                for region,k in [('full','full'),('far',mode),('rod_edge','rod_edge')]:
                    m=supports[i][k].ravel()
                    v=r[m[src]&np.isfinite(r)];n=int(m.sum())
                    vals[region].append(v);denom[region]+=n;z[region]=quantiles(v,n)
                pairrows.append(dict(frames=[FRAMES[i],FRAMES[i+1]],regions=z))
            for reg,v in vals.items():overall_values[a,reg].extend(v);overall_denom[a,reg]+=denom[reg]
            metrics[a]=dict(optical=opt,temporal={r:quantiles(np.concatenate(v),denom[r]) for r,v in vals.items()},pairs=pairrows)
        prev={}
        for a in ALL:
            src=OLD_CORRECTED['scenes'][name]['arms'] if a in OLD_CORRECTED['scenes'][name]['arms'] else OLD_BASE['temporal']['scenes'][name]['arms']
            prev[a]={k:src[a][k] for k in ('optical','temporal')}
        frames[name]=dict(rows=rows,old=prev,new=metrics)
    pooled={a:dict(optical={r:pool(overall_opt[a,r]) for r in ('far','full')},
                  temporal={r:quantiles(np.concatenate(overall_values[a,r]),overall_denom[a,r]) for r in ('full','far','rod_edge')})
            for a in NEW_ARMS}
    oldpool={}
    for a in ALL:
        src=OLD_CORRECTED['overall'] if a in OLD_CORRECTED['overall'] else OLD_BASE['temporal']['overall']
        oldpool[a]={k:src[a][k] for k in ('optical','temporal')}
    diff={}
    for n,v in [('overall',dict(old=oldpool,new=pooled)),*frames.items()]:
        diff[n]={mode:{which:v[which][bm]['optical']['far']['psnr']-v[which][a]['optical']['far']['psnr'] for which in ('old','new')}
                 for mode,a,bm in [('tracking','d','BokehMe-d'),('fixed','e','BokehMe-e')]}
    dev5=next(n for n in frames if '-005-' in n)
    rows=frames[dev5]['rows'];groups={}
    for label,select in [('6_changed',True),('5_unchanged',False)]:
        block=[r for r in rows if r['changed']==select]
        arms={}
        for a in ('a','b','c','d','e','g','g-tear','g-S2','g-tear-S2','SHARP-P','SHARP-aligned'):
            arms[a]={key:pool([r[key][a]['far'] for r in block]) for key in ('old','new')}
        groups[label]=dict(frames=[r['frame'] for r in block],arms=arms)
    return dict(old=oldpool,new=pooled,scenes=frames,paired_BokehMe_gap_db=diff,dev005_groups=groups,
                definition='Same archived GT trajectories and masks; source-frame residual support, exact 30 adjacent correspondence sets. Unchanged old frames restored by reference, not rerendered.')


def static():
    changed=changed_set('dev');old_gt=[];new_gt=[];allrows=[];cells=defaultdict(lambda:defaultdict(list))
    for unit in library_unit_paths('dev'):
        name=unit.name
        for frame in (1,30,60):
            base=read(MODULES/'tear/evaluation'/name/f'f{frame:03d}.json')
            dst=OUT/'static'/name/f'f{frame:03d}.json'
            new=read(dst) if (name,frame) in changed else None
            lookup={(r['case'],r['mode']):r['new'] for r in new['rows']} if new else {}
            for r in base['rows']:
                ident=(r['case'],r['mode'])
                before=r['scores']['tear'];after=lookup.get(ident,before)
                for reg,v in before.items():
                    if reg=='zero':continue
                    k=f'f/{r["stop"]:g} {r["mode"]} focus{r["focus_index"]} {reg}'
                    if v['pixels']!=after[reg]['pixels']:raise ValueError('Changed static support')
                    cells[k]['old'].append(v);cells[k]['new'].append(after[reg])
            key=f'f{frame:03d}-focus1-N1.4'
            truth,m=cached_case(name,frame,key)
            with np.load(STATIC_GT/'frames'/name/f'f{frame:03d}.npz') as a:
                a0=region_sse(a[key+'/GT_F2'],truth,m['far_recoverable'])
            a1=new['GT']['new'] if new else a0
            if a0['pixels']!=a1['pixels']:raise ValueError('GT static support mismatch')
            old_gt.append(a0);new_gt.append(a1)
            allrows.append(dict(scene=name,frame=frame,changed=new is not None,GT_old=a0,GT_new=a1))
    return dict(mainline={k:{a:pool(v) for a,v in s.items()} for k,s in cells.items()},
                GT=dict(old=pool(old_gt),new=pool(new_gt),frames=45,rows=allrows))


def timing():
    old=[p.parent for p in (OLD/'F2').glob('*/*/manifest.json')]
    lama=[];anchor=[];wall=[]
    for p in old:
        lama.append(read(p/'lama-result.json')['rows'][0]['seconds'])
        anchor.append(read(p/'anchor-progress.json')['rows'][-1]['seconds'])
        wall.append(read(p/'manifest.json')['seconds'])
    replay=[read(p)['profile'] for p in (OUT/'F2-priors').glob('*/*.json')]
    rebuilt=[read(p)['profile'] for key in ('F2-guard','F2-A') for p in (OUT/key).glob('*/*/manifest.json')]
    def median(x):return float(np.median(x))
    return dict(historical_original=dict(frames=len(old),LaMa_inference_seconds_median=median(lama),
                    color_fit_seconds_median=median(anchor),manifest_wall_seconds_median=median(wall),
                    historical_DS_SHARP_split_available=False,old_24_prior_replay_total_seconds=read(OLD/'F2-priors-receipt.json')['seconds']),
        measured_prior_replay=dict(frames=len(replay),DS_support_amortized_seconds_median=median([r['depthsplat_support_seconds'] for r in replay]),
             SHARP_prior_fit_seconds_median=median([r['sharp_prior_fit_seconds'] for r in replay])),
        measured_rebuild=dict(frames=len(rebuilt),**{k:median([r[k] for r in rebuilt]) for k in rebuilt[0]}),
        long_3411_seconds='Original f025 A-color manifest timer started before flock; waited while the dev010 Cycles scene held GPU lock; actual anchor 10.290s, LaMa inference 0.442s; not per-frame compute.',
        note='Historical logs split LaMa and anchoring only; the missing DepthSplat/SHARP breakdown is measured on exact input-window replay, not fabricated from aggregate. DS windows share repeated five-view prediction work.')


def pictures():
    pics=[]
    for code,f in [('005',25),('005',30),('010',33),('004',30)]:
        name=next(n for n in plan()['scenes'] if n.split('-')[1]==code)
        old=array(OLD/'films'/name/f'f{f:03d}.npz');cor=array(CORRECTION/'films'/name/f'f{f:03d}.npz')
        n=array(OUT/'continuous'/name/f'f{f:03d}.npz')
        crop=OLD_BASE['images'][name]['tracking']['crop_xyxy']
        gt=old['GT_tracking']
        for j,a in enumerate(('b','d','g')):
            before=cor[a] if a in cor else old[a]
            after=n.get('guard/'+a,before)
            keys=['Cycles','old F2','guard F2','F2-A']
            values=[gt,before,after,n['A/'+a]]
            p=OUT/'panels'/f'dev{code}-f{f:03d}-{a}.png'
            draw_grid(p,f'dev{code} f{f:03d} | {a}',keys,
               [('Full',[rgb_image(v) for v in values]),('Same crop',[rgb_image(v).crop(crop) for v in values]),
                ('Error 0-.25',[None,*[image_scalar(np.abs(v-gt).mean(-1),.25,cv2.COLORMAP_INFERNO).crop(crop) for v in values[1:]]])])
            pics.append(str(p.relative_to(OUT)))
    return pics


def fmt(v,n=4):return '—' if v is None else f'{v:.{n}f}'


def report():
    cont=continuous();st=static();tm=timing();pcs=pictures()
    audits={k:read(OUT/(k+'-audit.json')) for k in ('train','dev','continuous')}
    a_map=[read(p) for p in sorted((OUT/'mappings/A').glob('*/*.json'))]
    dependencies={
      'A_1b':'DA3 adaptation zeros the original slot0; B optical objective reads F2. See adapted/da3_observation and stage1 batch_plan.',
      'tear':'A_modules.native uses adapted R5, cached 75 features and A rho; training train_tear consumes edges/features, not F2. Eval optics uses F2.',
      'E-H2':'A_E.make_features uses native cached prior_depth/prior_conf (slot0 zero) and A rho, fitting direct geometry losses; optical eval uses F2.',
      'Query_gates':'train_scene reads F2 in observed_background and ray gain/feature calculation. scene_inputs -> gallery.scene_views -> observation(aligned=True) -> view_from_observation uses aligned slot0 for source candidate geometry and edge/confidence. A target geometry uses only DA3.',
      'B310':'Main no-F2/neutral full native cloud and native specialist renderers, no old aligned SHARP prior. Optional development with-F2 rows call f2_for; those auxiliary rows and archived camfix F2 are not updated here.'}
    result=dict(configuration=read(CONFIG),audit={k:(v['summary'] if k=='train' else v) for k,v in audits.items()},
              exposure=read(OUT/'exposure.json'),contin=cont,static=st,timing=tm,dependencies=dependencies,
              A_mappings=a_map,A_accepted=sum(r['mapping']['accepted'] for r in a_map),
              panels=pcs,new_bytes=sum(x.stat().st_size for x in OUT.rglob('*') if x.is_file()))
    if result['new_bytes']>15_000_000_000:raise ValueError('Storage budget exceeded')
    lines=['# 怎么读','','冻结新规则只作用于本轮 F2，不改变任何权重或已登记的默认模型。旧接受条件之外：fit 与全图的 SHARP 逆深度 p5–p95 交集长度/全图区间长度至少 0.5；斜率 [0.2,5] 且两仿射参数与拟合器边界距离 >1e-6。否则恒等映射，掩码/背景深度和 SHARP 高斯同时回退。F2-A 用 A 深度建掩码/背景，SHARP 拟合到 A 并服从同一规则；仅诊断。PSNR 越高越好，重投影残差越低越好。BokehMe、真值、焦距、掩码全部不变。',
           '', '## 1. 规则审计']
    for k,v in audits.items():
        s=v['summary'];lines.append(f'- {k}: {s["total"]} 帧，旧接受 {s["accepted"]}，改判 {s["changed"]}（{s["categories"]}），重建拟合像素数不符 {s["fit_count_mismatches"]}。完整参数及覆盖率：[审计明细]({k}-audit.json)。')
    for k in ('continuous','dev'):
        lines+=['',f'### {k} 改判','| 场景 | 帧 | 覆盖率 | 旧 a/b | 原因 |','|---|---:|---:|---|---|']
        for r in audits[k]['summary']['changed_rows']:
            lines.append(f'| {r["scene"]} | {r["frame"]:03d} | {fmt(r["coverage"])} | {r["slope"]:.6f}/{r["intercept"]:.6f} | {", ".join(r["reasons"])} |')
    lines+=['','## 2. 连续序列重评','合并三场和逐场景，所有 30 相邻帧对均重算。每个旧→新条目使用原像素分母；F2-A 没有旧值。']
    for name,block in [('合并',dict(old=cont['old'],new=cont['new'])),*cont['scenes'].items()]:
        lines+=['',f'### {name}','| 臂 | 远焦 PSNR 旧→新 | 全图 PSNR 旧→新 | 全图 p50/p95 新 | 远焦 p50/p95 新 | 杆边 p50/p95 新 |','|---|---|---|---|---|---|']
        for a,v in block['new'].items():
            old=block['old'].get(a)
            def vopt(r):return ('—' if old is None else f'{old["optical"][r]["psnr"]:.3f}')+f'→{v["optical"][r]["psnr"]:.3f}'
            def cell(r):
                q=v['temporal'][r];o=old['temporal'][r] if old is not None else None
                if q['p50'] is None:return '不可评价'
                prefix='' if o is None else f'{o["p50"]:.5f}/{o["p95"]:.5f}→'
                return prefix+f'{q["p50"]:.5f}/{q["p95"]:.5f} ({q["pixels"]:,};{q["coverage"]:.2%})'
            lines.append(f'| {a} | {vopt("far")} | {vopt("full")} | {cell("full")} | {cell("far")} | {cell("rod_edge")} |')
    lines+=['','### 同 A 深度 BokehMe−主线（d/e），dB','| 场景 | 跟焦旧→新 | 固定旧→新 |','|---|---|---|']
    for n,v in cont['paired_BokehMe_gap_db'].items():lines.append(f'| {n} | {v["tracking"]["old"]:+.3f}→{v["tracking"]["new"]:+.3f} | {v["fixed"]["old"]:+.3f}→{v["fixed"]["new"]:+.3f} |')
    d5=next(v for n,v in cont['scenes'].items() if '-005-' in n)
    lines+=['','### dev005 同帧旧/新（远焦）','| 帧 | 改判 | b PSNR/SSE | d PSNR/SSE | g PSNR/SSE | g-S2 PSNR/SSE |','|---|---|---|---|---|---|']
    def pair(row,a):return f'{row["old"][a]["far"]["psnr"]:.3f}/{row["old"][a]["far"]["sse"]:.3f}→{row["new"][a]["far"]["psnr"]:.3f}/{row["new"][a]["far"]["sse"]:.3f}'
    for r in d5['rows']:lines.append(f'| {r["frame"]:03d} | {r["changed"]} | '+' | '.join(pair(r,a) for a in ('b','d','g','g-S2'))+' |')
    for n,v in cont['dev005_groups'].items():
        lines+=['',n+': '+str(v['frames']),'| 臂 | 旧 PSNR/SSE | 新 PSNR/SSE |','|---|---|---|']
        for a,q in v['arms'].items():lines.append(f'| {a} | {q["old"]["psnr"]:.3f}/{q["old"]["sse"]:.3f} | {q["new"]["psnr"]:.3f}/{q["new"]["sse"]:.3f} |')
    lines+=['','## 3. 静态 45 帧（原分母）',f'GT + F2 远焦 f/1.4: {st["GT"]["old"]["psnr"]:.3f}→{st["GT"]["new"]["psnr"]:.3f} dB；{st["GT"]["old"]["pixels"]:,} 像素。',
           '| 条件 | 旧配方 | 新配方 | 像素数 |','|---|---:|---:|---:|']
    for k,v in sorted(st['mainline'].items()):lines.append(f'| {k} | {v["old"]["psnr"]:.3f} | {v["new"]["psnr"]:.3f} | {v["old"]["pixels"]:,} |')
    lines+=['','## 4. 范围与时间',f'A 的 1b B 光学暴露：{result["exposure"]["affected_batches"]}/{result["exposure"]["B_optical_batches"]} 批，{result["exposure"]["affected_scenes"]}场、{result["exposure"]["affected_frames"]}帧。所有光学批次哈希逐条核对。']
    lines.extend(f'- {k}: {v}' for k,v in dependencies.items())
    for k,v in tm.items():lines.append(f'- {k}: {v}')
    lines+=['','DA3 前端约 50 倍提速只涉及可见层先验，不包括 F2。','',f'F2-A {result["A_accepted"]}/33 通过全部原条件及新守门。','', '## 图像','',*[f'- [{p}]({p})' for p in pcs]]
    save_json(OUT/'summary.json',result);save_json(RECORD,result)
    (OUT/'汇总.md').write_text('\n'.join(lines)+'\n')
    print('F2_GUARD_SUMMARY',result['new_bytes'],flush=True)


if __name__=='__main__':report()
