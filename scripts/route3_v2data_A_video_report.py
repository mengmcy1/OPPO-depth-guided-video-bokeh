"""Pool optical/temporal scores, paired replacement SSE, and fixed-crop videos."""
from collections import defaultdict
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from route3_v2data_A_video import (OUT, PREVIOUS, FRAMES, ARMS, CORRECTIONS, plan, array,
    read, pool, contrast, draw_grid, rgb_image, image_scalar, largest_error_crop)
from route3_v2data_stage1_visualize import font
from route3_ovg_subpixel import ROOT, save_json

RESULT=ROOT/'03_实验记录/records/route3-v2data-A-video-2026-12-08.json'


def quantiles(x,denom):
    n=len(x)
    return dict(pixels=n,domain_pixels=int(denom),coverage=n/denom if denom else None,
                p50=float(np.median(x)) if n else None,p95=float(np.quantile(x,.95)) if n else None)


def temporal():
    by_scene={}; total_arrays=defaultdict(list); total_n=defaultdict(int); pooled=defaultdict(list)
    for name,spec in plan()['scenes'].items():
        films=[array(OUT/'films'/name/f'f{f:03d}.npz') for f in FRAMES]
        rows=[read(OUT/'films'/name/f'f{f:03d}.json') for f in FRAMES]
        supports=[array(OUT/'supports'/name/f'f{f:03d}.npz') for f in FRAMES]
        pairs=[array(PREVIOUS/'truth'/name/f'pair-{a:03d}-{b:03d}.npz') for a,b in zip(FRAMES[:-1],FRAMES[1:])]
        results={}
        for arm in ARMS:
            mode='fixed' if arm in ('e','SHARP-e','BokehMe-e') else 'tracking'
            errors=[v[arm].astype(np.float32)-v['GT_'+mode].astype(np.float32) for v in films]
            values=defaultdict(list); denom=defaultdict(int); pairscores=[]
            ratio=np.array([r['focus'][arm]/r['gt_focus'] for r in rows])
            for i,p in enumerate(pairs):
                src,tar,w=p['source'],p['target'],p['weights']
                warp=(errors[i+1].reshape(-1,3)[tar]*w[...,None]).sum(1)
                residual=np.abs(warp-errors[i].reshape(-1,3)[src]).mean(-1)
                pairrow=dict(frames=[FRAMES[i],FRAMES[i+1]],regions={})
                for field,key in [('full','full'),('far',mode),('rod_edge','rod_edge')]:
                    support=supports[i][key].ravel()
                    valid=support[src]&np.isfinite(residual)
                    vec=residual[valid]
                    n=int(support.sum())
                    values[field].append(vec);denom[field]+=n
                    pairrow['regions'][field]=quantiles(vec,n)
                pairscores.append(pairrow)
            for k,parts in values.items():
                total_arrays[arm,k].extend(parts);total_n[arm,k]+=denom[k]
            metrics={reg:pool([r['scores'][arm][reg] for r in rows]) for reg in ('full','far')}
            for reg in metrics: pooled[arm,reg].extend(r['scores'][arm][reg] for r in rows)
            results[arm]=dict(mode=mode,optical=metrics,
                temporal={reg:quantiles(np.concatenate(v),denom[reg]) for reg,v in values.items()},
                pair_rows=pairscores,focus=dict(ratios=ratio.tolist(),adjacent=np.diff(ratio).tolist(),
                std=float(ratio.std()),max_adjacent=float(abs(np.diff(ratio)).max())))
        by_scene[name]=dict(rows=rows,arms=results)
    overall={arm:dict(optical={r:pool(pooled[arm,r]) for r in ('full','far')},
                     temporal={r:quantiles(np.concatenate(total_arrays[arm,r]),total_n[arm,r]) for r in ('full','far','rod_edge')})
             for arm in ARMS}
    def compare(rows):
        result={}
        for name,new,old in [('tear_b_minus_a','b','a'),('smooth_c_minus_b','c','b'),('true_focus_d_minus_b','d','b')]:
            result[name]=dict(psnr_delta={r:rows[new]['optical'][r]['psnr']-rows[old]['optical'][r]['psnr'] for r in ('far','full')},
                temporal_p95_delta={r:None if rows[new]['temporal'][r]['p95'] is None else rows[new]['temporal'][r]['p95']-rows[old]['temporal'][r]['p95'] for r in ('full','far','rod_edge')})
        return result
    return dict(scenes=by_scene,overall=overall,paired_effects={'overall':compare(overall),**{n:compare(v['arms']) for n,v in by_scene.items()}},
        temporal_definition='display RGB, channel-mean absolute error change at GT same-surface correspondences; exact archived source indices, target indices and bilinear/fallback weights. Region defined at source frame t; coverage = matched finite source pixels / source region pixels. No rod-edge score without designated rod GT.')


def corrections():
    rows=[read(p) for p in sorted((OUT/'corrections').glob('*/*.json'))]
    if len(rows)!=54:raise RuntimeError('Missing replacement frames')
    groups=defaultdict(lambda:defaultdict(dict));deltas=defaultdict(lambda:dict(pixels=0,delta_sse=0.,baseline_sse=0.))
    for f in rows:
        for r in f['rows']:
            for arm,scores in r['scores'].items():
                for reg,m in scores.items():
                    groups[f['cohort'],f"f/{r['stop']:g}",r['mode'],r['focus_index'],reg][arm][(f['scene'],r['case'])]=m
            for arm,v in r['delta'].items():
                for reg,m in v.items():
                    key=(f['cohort'],f"f/{r['stop']:g}",r['mode'],r['focus_index'],arm,reg)
                    for k,value in m.items():deltas[key][k]+=value
    tables={}
    for k,v in groups.items():
        tables[' '.join(map(str,k))]={a:dict(pooled=pool(x.values()),versus_A=contrast(x,v['A']),versus_18k=contrast(x,v['tear'])) for a,x in v.items()}
    return dict(tables=tables,delta_sse={' '.join(map(str,k)):v for k,v in deltas.items()},
               frames=54,changed_edges=dict(false_tears=sum(r['false_tears'] for r in rows),
                      false_links=sum(r['false_links'] for r in rows)),
               delta_definition='Mutually exclusive full-image partitions: GT rod silhouette +/-2 px, registered gap mask excluding rod edge, remaining pixels. Negative SSE means improved. Both separate replacements evaluated against identical 18k output. No additive attribution assumption.',
               labels='GT valid connected/torn only for replacements. Invalid untouched; complete GT arm conservatively disconnects invalid edges.')


def tile(value,crop):
    return rgb_image(value).crop(crop)


def err(value,gt,crop=None):
    img=image_scalar(np.abs(value-gt).mean(-1),.25,cv2.COLORMAP_INFERNO)
    return img.crop(crop) if crop is not None else img


def montage(name):
    path=OUT/'films'/name
    code=name.split('-')[1]
    a=array(path/'f030.npz'); sup=array(OUT/'supports'/name/'f030.npz')
    crop=largest_error_crop(a['b'],a['GT_tracking'],sup['tracking'])
    result={}
    for mode in ('tracking','fixed'):
        arms=('a','b','c','d','SHARP-d','BokehMe-d') if mode=='tracking' else ('e','SHARP-e','BokehMe-e')
        keys=('GT_'+mode,*arms); titles=('Cycles',*arms)
        video=OUT/'videos'/f'dev{code}-{mode}.mp4'
        video.parent.mkdir(parents=True,exist_ok=True)
        writer=None
        panel_paths=[]
        for frame in FRAMES:
            a=array(path/f'f{frame:03d}.npz');gt=a['GT_'+mode]
            row=read(path/f'f{frame:03d}.json')
            p=OUT/'panels'/f'dev{code}-{mode}-f{frame:03d}.png'
            draw_grid(p,f'dev{code} f{frame:03d} | {mode} | GT focus {row["gt_focus"] if mode=="tracking" else row["fixed_focus"]:.4f} m',
                   ['Cycles',*[f'{arm} {row["scores"][arm]["far"]["psnr"]:.2f}' if row['scores'][arm]['far']['psnr'] is not None else arm for arm in arms]],
                   [('Full image',[rgb_image(a[k]) for k in keys]),('Fixed crop',[tile(a[k],crop) for k in keys]),
                    ('Full abs RGB error, 0-.25',[None,*[err(a[k],gt) for k in arms]]),
                    ('Fixed crop error, 0-.25',[None,*[err(a[k],gt,crop) for k in arms]])])
            panel_paths.append(str(p.relative_to(OUT)))
            # Same crop and original temporal cadence, all arms side by side.
            N=256; header=46; width=N*len(keys);height=2*N+header
            im=Image.new('RGB',(width,height),(19,24,32));pen=ImageDraw.Draw(im)
            for i,k in enumerate(keys):
                pen.text((i*N+5,5),f'{titles[i]} | f{frame:03d}',font=font(17),fill='white')
                im.paste(tile(a[k],crop).resize((N,N),Image.Resampling.BOX),(i*N,header))
                if i:im.paste(err(a[k],gt,crop).resize((N,N),Image.Resampling.BOX),(i*N,header+N))
            if writer is None:
                writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),plan()['scenes'][name]['fps'],(width,height))
                if not writer.isOpened():raise RuntimeError('VideoWriter MP4 unavailable')
            writer.write(cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR))
        writer.release()
        cap=cv2.VideoCapture(str(video));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS);cap.release()
        if count!=len(FRAMES) or abs(fps-plan()['scenes'][name]['fps'])>1e-3:raise ValueError('Video frame count/FPS differs')
        result[mode]=dict(crop_xyxy=list(crop),panels=panel_paths,video=str(video.relative_to(OUT)),frames=count,fps=fps)
    return result


def correction_panels():
    panels=[]
    for path in sorted((OUT/'corrections').glob('*/*.npz')):
        code=path.parent.name.split('-')[1]
        a=array(path)
        for focus in ('0','1'):
            if focus+'/truth' not in a:continue
            gt=a[focus+'/truth']; arms=('tear',*CORRECTIONS)
            crop=largest_error_crop(a[focus+'/tear'],gt,a[focus+'/support'])
            p=OUT/'correction-panels'/f'dev{code}-f030-{focus}.png'
            keys=('truth',*arms)
            draw_grid(p,f'dev{code} f030 G focus {focus}',('Cycles','18k','GT','Fix false tear','Fix false link'),
                 [('Full',[rgb_image(a[focus+'/'+k]) for k in keys]),
                  ('Crop',[tile(a[focus+'/'+k],crop) for k in keys]),
                  ('Error 0-.25',[None,*[err(a[focus+'/'+k],gt,crop) for k in arms]])])
            panels.append(str(p.relative_to(OUT)))
    return panels


def dev010_table(d):
    lines=['','## dev010 主体核查','',
        '分母为每帧 P2 远焦主体带。每组列为像素比例、GT/DA3/A 中位深度（m）；缺值组 DA3 不报。完整 p10/p50/p90 和像素数见 JSON。',
        '', '| 帧 | A/GT 焦距 | 墙有值 | 墙缺值 | 地板有值 | 地板缺值 | 中位秩所属组 |',
        '|---|---:|---|---|---|---|---|']
    def group(g):
        if not g['pixels']:return '0%'
        v=[g[k]['p50'] for k in ('gt','DA3','A')]
        return f'{g["fraction"]:.1%}; '+ '/'.join('—' if s is None else f'{s:.3f}' for s in v)
    for r in d['rows']:
        g=r['groups']
        lines.append(f'| {r["frame"]:03d} | {r["ratio"]:.3f} | '+ ' | '.join(group(g[x]) for x in ('wall/valid','wall/missing','floor/valid','floor/missing'))+' | '+', '.join(r['median_rank_groups'])+' |')
    lines+=['','冻结单组深度分布（保留各帧原组人数）诊断：']
    lines.append(f'原始焦距比累计相邻变化 {d["original_total_adjacent_variation"]:.5f}，最大相邻变化 {d["original_max_adjacent"]:.5f}。')
    for g,v in d['frozen_group_sensitivity'].items():
        if v:lines.append(f'- {g}: 累计 {v["total_adjacent_variation"]:.5f}，最大 {v["max_adjacent"]:.5f}')
    lines+=['','结果支持“墙有值组的 A 深度分布变化”是主要关联项；不是仅由缺值比例变化解释。该替换为只读诊断，并不证明因果。近焦主体无效，远焦保留。']
    return lines


def cleanup_intermediate():
    # User authorized cleanup of this run's temporary products only. Keep
    # final F2, reference metadata, images, videos, masks and old inputs.
    import hashlib
    selected=[]
    for p in sorted((OUT/'F2-priors').glob('*/*.npz')):
        with np.load(p) as a:
            window=a['frames'].tolist()
        fit=p.with_suffix('.json')
        data=read(fit);data['window']=window
        save_json(fit,data)
        selected.append(p)
    for p in sorted((OUT/'F2').glob('*/*/source.npz')):
        selected.append(p)
    for p in sorted((OUT/'F2').glob('*/*/lama/frame/fill.npz')):
        selected.append(p)
    plan_path=OUT/'cleanup-plan.json'
    if plan_path.is_file():
        manifest=read(plan_path)
    else:
        manifest=dict(files=[dict(path=str(p.relative_to(OUT)),bytes=p.stat().st_size) for p in selected],
                      scope='Only the newly generated F2 input prior arrays and redundant LaMa fill/source staging arrays; persistent F2 and all earlier runs retained.')
        save_json(plan_path,manifest)
    for row in manifest['files']:
        p=OUT/row['path']
        if not p.resolve().is_relative_to(OUT.resolve()) or p.is_symlink():
            raise ValueError('Unexpected cleanup target')
        if p.exists():
            if p.stat().st_size!=row['bytes']:raise ValueError('Temporary file changed before cleanup')
            p.unlink()
    return dict(files=len(manifest['files']),reclaimed_bytes=sum(row['bytes'] for row in manifest['files']),scope=manifest['scope'])


def summarize():
    t=temporal();c=read(OUT/'corrections-summary.json') if (OUT/'corrections-summary.json').is_file() else corrections();diagnostic=read(OUT/'dev010.json')
    pictures={n:montage(n) for n in t['scenes']}
    cp=c.get('panels') or correction_panels()
    result=dict(configuration=read(ROOT/'03_实验记录/records/route3-v2data-A-video-2026-12-08-config.json'),
                temporal=t,corrections=c,dev010=diagnostic,images=pictures,correction_panels=cp,
                timing={k:read(OUT/(k+'-receipt.json')) for k in ('references','supports','F2-priors','F2','films','corrections')},
                logical_bytes=sum(x.stat().st_size for x in OUT.rglob('*') if x.is_file()))
    if result['logical_bytes']>100_000_000_000:raise RuntimeError('Storage budget exceeded')
    result['cleanup']=cleanup_intermediate()
    lines=['# 怎么读','','仅比较预选三个难例。A 是冻结几何，b 是新主线 A+18k 撕裂头；c 是因果三帧逆焦距中位数（不采用）；d/e 是真值跟焦/固定焦平面。SHARP 为完整点云加相同 F2，BokehMe 用 A 深度和原生虚化渲染。a/b/c/d/SHARP-d/BokehMe-d 与跟焦真值比较，e/SHARP-e/BokehMe-e 与固定真值比较。PSNR 高为好，重投影后残差变化低为好。误差为 display RGB 的通道平均绝对值。掩码在源帧 t 定义，无杆标签记不可评价。d/e 只衡量整条成像流程稳定性。']
    for name,arms in [('合并（3 场）',t['overall']),*[(k,v['arms']) for k,v in t['scenes'].items()]]:
        lines+=['',f'## {name}','','| 臂 | Far PSNR | Full PSNR | Full p50/p95 | Far p50/p95 | Rod p50/p95 |','|---|---:|---:|---|---|---|']
        for a,r in arms.items():
            def cell(k):
                x=r['temporal'][k]
                return '不可评价' if x['p50'] is None else f'{x["p50"]:.5f}/{x["p95"]:.5f} ({x["pixels"]:,}; {x["coverage"]:.1%})'
            lines.append(f'| {a} | {r["optical"]["far"]["psnr"]:.3f} | {r["optical"]["full"]["psnr"]:.3f} | {cell("full")} | {cell("far")} | {cell("rod_edge")} |')
    lines+=['','## 逐帧 PSNR 与对焦','每格为远焦可恢复区 / 全图 PSNR (dB)。固定轨迹的 e、SHARP-e、BokehMe-e 与固定真值比较，其余与跟焦真值比较。']
    for name, block in t['scenes'].items():
        lines+=['',f'### {name}', '', '| 帧 | '+' | '.join(ARMS)+' |','|---|'+'---:|'*len(ARMS)]
        for row in block['rows']:
            scores=row['scores']
            lines.append(f'| {row["frame"]:03d} | '+' | '.join(f'{scores[a]["far"]["psnr"]:.2f}/{scores[a]["full"]["psnr"]:.2f}' for a in ARMS)+' |')
        lines+=['','焦距比（实际焦距 / 该帧真实主体深度）；a,b 同一焦距，d 恒为 1，e 为固定焦距比。','', '| 帧 | a/b | c | d | e | a/b 相邻变化 | c 相邻变化 |','|---|---:|---:|---:|---:|---:|---:|']
        for i,row in enumerate(block['rows']):
            ar=block['arms']; vals=[ar[a]['focus']['ratios'][i] for a in ('b','c','d','e')]
            adj=[ar[a]['focus']['adjacent'][i-1] for a in ('b','c')] if i else None
            lines.append(f'| {row["frame"]:03d} | '+' | '.join(f'{v:.5f}' for v in vals)+' | '+(' | '.join(f'{v:+.5f}' for v in adj) if adj else '— | —')+' |')
    lines+=['','## 同目标轨迹配对效应','ΔPSNR 正为好，Δ时序 p95 负为好；这三组只改变撕裂、平滑或焦点之一。','', '| 场景 | 比较 | Δ远焦 / 全图 PSNR | Δ full/far/rod p95 |','|---|---|---|---|']
    for sn,block in t['paired_effects'].items():
        for a,r in block.items():
            ps=r['psnr_delta'];tm=r['temporal_p95_delta']
            lines.append(f'| {sn} | {a} | {ps["far"]:+.3f}/{ps["full"]:+.3f} | '+' / '.join(f'{tm[k]:+.5f}' if tm[k] is not None else '—' for k in ('full','far','rod_edge'))+' |')
    lines+=['','## 撕裂参照与分项替换','A 与 18k 及三个替换臂按共同像素比较。每格为合并 PSNR（相对 A / 相对 18k 的逐场景配对中位数），单位 dB。','','| 范围 | A | 18k | GT | 只纠正误撕 | 只纠正误连 |','|---|---|---|---|---|---|']
    for k,v in sorted(c['tables'].items()):
        lines.append('| '+k+' | '+' | '.join(f'{v[a]["pooled"]["psnr"]:.3f} ({v[a]["versus_A"]["median_db"]:+.3f}/{v[a]["versus_18k"]["median_db"]:+.3f})' for a in ('A','tear',*CORRECTIONS))+' |')
    lines+=['','### 分区 ΔSSE（相对 18k，负为改善）','','| 分组 | 像素数 | ΔSSE | 原 SSE |','|---|---:|---:|---:|']
    for k,v0 in sorted(c['delta_sse'].items()):lines.append(f'| {k} | {v0["pixels"]:,} | {v0["delta_sse"]:+.6f} | {v0["baseline_sse"]:.6f} |')
    lines+=['','分项替换看图：',*[f'- [{p}]({p})：{n}' for p,n in c.get('plot_inspection',{}).items()]]
    lines+=dev010_table(diagnostic)
    lines+=['','dev010 核查图：',*[f'- [f{f:03d}](dev010/f{f:03d}.png)' for f in FRAMES],*[f'- {k}: {v0}' for k,v0 in diagnostic.get('plot_inspection',{}).items()]]
    lines+=['','## 中间产物清理',f'本轮按 cleanup-plan.json 清理 {result["cleanup"]["files"]} 个临时数组，释放 {result["cleanup"]["reclaimed_bytes"]/1e9:.3f} GB，保留正式 F2、图、视频和光学真值。','','## 图和短视频','']
    for name,modes in pictures.items():
        for mode,m in modes.items():
            lines.append(f'- {name} {mode} [短视频]({m["video"]})，裁块 {m["crop_xyxy"]}，{m["fps"]} fps；[f030面板]({m["panels"][5]})')
    lines+=['',*[f'- [{p}]({p})' for p in cp], '', '## 判读范围','只限按不稳定程度预选的三场难例。按相同目标焦点轨迹比较成片稳定性；BokehMe 同 A 深度用于检查渲染差异，不把 d/e 的残差全部归因于几何。']
    save_json(OUT/'summary.json',result)
    save_json(RESULT,result)
    (OUT/'汇总.md').write_text('\n'.join(lines)+'\n')
    print('A_VIDEO_SUMMARY',result['logical_bytes'],flush=True)


if __name__=='__main__':summarize()
