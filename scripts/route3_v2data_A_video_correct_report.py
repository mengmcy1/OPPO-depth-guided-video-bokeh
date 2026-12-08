"""Append a corrected, paired reading without replacing the previously reported tables."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from route3_v2data_A_video_correct import (OLD,OUT,RECORD,FRAMES,ARMS,PREVIOUS,plan,array,read,video,
    temporal_truth,observed_rgb,display,region_sse,pool,quantiles,save_json,ROOT)
from route3_v2data_A_video import draw_grid,rgb_image,image_scalar

ALL=('d','BokehMe-d',*ARMS)
REGS=('far','full')
OLD_RESULT=read(OLD/'summary.json')


def summarize_films():
    by_scene={}; pooled=defaultdict(list); temporal=defaultdict(list); denoms=defaultdict(int)
    for name in plan()['scenes']:
        rows=[read(OUT/'films'/name/f'f{f:03d}.json') for f in FRAMES]
        oldrows=[read(OLD/'films'/name/f'f{f:03d}.json') for f in FRAMES]
        new=[array(OUT/'films'/name/f'f{f:03d}.npz') for f in FRAMES]
        old=[array(OLD/'films'/name/f'f{f:03d}.npz') for f in FRAMES]
        masks=[array(OLD/'supports'/name/f'f{f:03d}.npz') for f in FRAMES]
        pairs=[array(PREVIOUS/'truth'/name/f'pair-{a:03d}-{b:03d}.npz') for a,b in zip(FRAMES[:-1],FRAMES[1:])]
        grouped={}
        for arm in ALL:
            scores=[(r if arm in ARMS else o)['scores'][arm] for r,o in zip(rows,oldrows)]
            e=[(n if arm in ARMS else o)[arm]-o['GT_tracking'] for n,o in zip(new,old)]
            optical={reg:pool([r[reg] for r in scores]) for reg in REGS}
            for reg in REGS:pooled[arm,reg].extend(r[reg] for r in scores)
            values=defaultdict(list);counts=defaultdict(int);per_pair=[]
            for i,p in enumerate(pairs):
                src,tar,w=p['source'],p['target'],p['weights']
                residual=np.abs((e[i+1].reshape(-1,3)[tar]*w[...,None]).sum(1)-e[i].reshape(-1,3)[src]).mean(-1)
                row={}
                for reg,k in [('full','full'),('far','tracking'),('rod_edge','rod_edge')]:
                    m=masks[i][k].ravel();keep=m[src]&np.isfinite(residual);v=residual[keep]
                    values[reg].append(v);counts[reg]+=int(m.sum());row[reg]=quantiles(v,int(m.sum()))
                per_pair.append(row)
            for k,v in values.items():temporal[arm,k].extend(v);denoms[arm,k]+=counts[k]
            grouped[arm]=dict(optical=optical,temporal={reg:quantiles(np.concatenate(v),counts[reg]) for reg,v in values.items()},pair_rows=per_pair)
        by_scene[name]=dict(arms=grouped,rows=rows)
    overall={a:dict(optical={r:pool(pooled[a,r]) for r in REGS},temporal={r:quantiles(np.concatenate(temporal[a,r]),denoms[a,r]) for r in ('full','far','rod_edge')}) for a in ALL}
    return overall,by_scene


def matrix(arms):
    result={}
    for region in REGS:
        p={a:v['optical'][region]['psnr'] for a,v in arms.items()}
        result[region]=dict(A=dict(F2=p['d'],S2=None,BokehMe=p['BokehMe-d']),
          GT=dict(F2=p['g'],S2=p['g-S2'],BokehMe=p['h']),
          GT_tear=dict(F2=p['g-tear'],S2=p['g-tear-S2'],BokehMe=p['h']),
          BokehMe_advantage_A=p['BokehMe-d']-p['d'],BokehMe_advantage_GT=p['h']-p['g'],
          tolerance_difference_db=(p['BokehMe-d']-p['d'])-(p['h']-p['g']),
          matched_tear_tolerance_difference_db=(p['BokehMe-d']-p['d'])-(p['h']-p['g-tear']),
          S2_delta=p['g-S2']-p['g'],S2_remaining_gap=p['h']-p['g-S2'],
          S2_delta_tear=p['g-tear-S2']-p['g-tear'])
    return result


def rods():
    result={}; panels=[]
    for name in plan()['scenes']:
        code=name.split('-')[1]
        if code not in ('004','005'):continue
        rows=[]
        prev=OLD_RESULT['temporal']['scenes'][name]
        crop=OLD_RESULT['images'][name]['tracking']['crop_xyxy']
        unit=video.unit_for(name)
        for i,frame in enumerate(FRAMES):
            t=temporal_truth(name,frame);p=array(PREVIOUS/'predictions'/name/f'f{frame:03d}.npz')
            sup=array(OLD/'supports'/name/f'f{frame:03d}.npz')['rod_edge']
            focus=plan()['scenes'][name]['trajectory'][str(frame)]['tracking']
            m=sup&t['valid']&(t['z']>0)&(t['z']<.6*focus)
            n=int(m.sum()); ratio=p['A'][m]/t['z'][m]
            coc=np.abs(1/p['A'][m]-1/focus)/np.abs(1/t['z'][m]-1/focus)
            pair=prev['arms']['d']['pair_rows'][i] if i<len(FRAMES)-1 else None
            rows.append(dict(frame=frame,pixels=n,depth_ratio_gt_1_5=int((ratio>1.5).sum()),
                depth_ratio_gt_1_5_fraction=float((ratio>1.5).mean()) if n else None,
                blur_ratio_lt_06=int((coc<.6).sum()),blur_ratio_lt_06_fraction=float((coc<.6).mean()) if n else None,
                d_far_psnr=prev['rows'][i]['scores']['d']['far']['psnr'],next_pair=pair))
            if frame not in ((29,30,34) if code=='004' else (30,)):continue
            # Preserve the archived screenshot crop and choose the nearest
            # horizontal row crossing an actual thin-structure pixel.
            x0,y0,x1,y1=map(int,crop)
            from route3_v2data_stage3a import thin_surface_ids
            rod=np.isin(t['oid'],thin_surface_ids(unit))&t['valid']
            y_candidates=np.where(rod[y0:y1,x0:x1].any(1))[0]+y0
            if not len(y_candidates):raise ValueError(f'No GT rod in old screenshot crop {name}/{frame}')
            y=int(y_candidates[np.argmin(abs(y_candidates-(y0+y1-1)/2))])
            fig,axes=plt.subplots(1,2,figsize=(11,4),gridspec_kw={'width_ratios':[1,2]})
            axes[0].imshow(display(observed_rgb(unit,frame))[y0:y1,x0:x1])
            axes[0].axhline(y-y0,color='red',lw=1);axes[0].axis('off');axes[0].set_title(f'dev{code} f{frame:03d}, y={y}')
            xx=np.arange(x0,x1)
            for k,v0 in [('GT',t['z']),('A',p['A']),('SHARP native',p['SHARP'])]:
                v=np.where(v0[y,x0:x1]>0,v0[y,x0:x1],np.nan)
                axes[1].plot(xx,v,label=k,lw=1.6)
            for x in xx[rod[y,x0:x1]]:axes[1].axvspan(x-.5,x+.5,color='green',alpha=.16)
            axes[1].set(xlabel='image column / px',ylabel='axial depth / m',yscale='log');axes[1].legend();axes[1].grid(alpha=.2)
            fig.tight_layout();path=OUT/'profiles'/f'dev{code}-f{frame:03d}.png';path.parent.mkdir(parents=True,exist_ok=True)
            fig.savefig(path,dpi=160);plt.close(fig)
            rows[-1]['profile']=dict(path=str(path.relative_to(OUT)),row=y,x_range=[x0,x1],old_crop=crop)
            panels.append(str(path.relative_to(OUT)))
        result[name]=rows
    return result,panels


def panel_examples():
    paths=[]
    for name in plan()['scenes']:
        code=name.split('-')[1]
        for f in (25,30,35):
            n=array(OUT/'films'/name/f'f{f:03d}.npz')
            o=array(OLD/'films'/name/f'f{f:03d}.npz')
            truth=o['GT_tracking']; images=dict(n,d=o['d'],BokehMe_d=o['BokehMe-d'])
            crop=OLD_RESULT['images'][name]['tracking']['crop_xyxy']
            keys=('d','BokehMe_d','g','g-tear','g-S2','g-tear-S2','h','SHARP-P','SHARP-aligned')
            for j,subset in enumerate((keys[:7],keys[7:])):
                p=OUT/'panels'/f'dev{code}-f{f:03d}-{j}.png'
                draw_grid(p,f'dev{code} f{f:03d} | GT depth attribution' if j==0 else f'dev{code} f{f:03d} | corrected SHARP',
                    ('Cycles',*subset),[('Full',[rgb_image(truth),*[rgb_image(images[k]) for k in subset]]),
                        ('Fixed prior crop',[rgb_image(truth).crop(crop),*[rgb_image(images[k]).crop(crop) for k in subset]]),
                        ('Crop abs error 0-.25',[None,*[image_scalar(np.abs(images[k]-truth).mean(-1),.25,cv2.COLORMAP_INFERNO).crop(crop) for k in subset]])])
                paths.append(str(p.relative_to(OUT)))
    return paths


def fmt(v,n=4):return '—' if v is None else f'{v:.{n}f}'


def report():
    overall,scenes=summarize_films()
    mats={'overall':matrix(overall),**{n:matrix(v['arms']) for n,v in scenes.items()}}
    rod,profiles=rods();protection=read(OUT/'protection.json')
    pics=panel_examples()
    result=dict(previous_record='route3-v2data-A-video-2026-12-08.json',old_SHARP_status='void; native metric mismatch, raw old values retained',
        scope='33 already selected frames, three hard scenes, tracking GT, f/1.4 K64, same F2 and masks. No training.',
        d_note='b versus d changes focus number, but A geometry itself has wrong metric scale/layers; cannot infer pure focus error or attribute d-b wholly to tracking quality.',
        geometry_protocol=read(OUT/'geometry-receipt.json'),render_receipt=read(OUT/'films-receipt.json'),
        overall=overall,scenes=scenes,matrices=mats,rod=rod,profiles=profiles,protection=protection,panels=pics,
        static_context=dict(GT_BokehMe=35.40,GT_F2=32.51,GT_peeled=35.18,v2_4k_BokehMe=28.98,v2_4k_F2=27.98,
          note='45 developmental frames, not this temporal hard subset; peeled reference not S2'),
        new_logical_bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()))
    if result['new_logical_bytes']>20_000_000_000:raise ValueError('Storage budget exceeded')
    lines=['# 怎么读','','这是原连续成片表的补正，不覆盖原表与渲染。SHARP-d/e 原行作废：未尺度对齐点云使用真值公制焦距，焦点错误导致过度虚化。因此原行不能代表原生 SHARP 的质量或稳定性。SHARP-P 使用自身 P2；SHARP-aligned 以真值主体中位数缩放位置与尺度，仅是诊断。未对齐时同形状的弥散圈半径随深度尺度的倒数放大，dev005 的约 5.5–6.7 倍正是这种效应；F2 保持原口径。d 把真值焦距放到尺度/层次有误的 A 中，仅是公制焦距干预，不是纯跟焦误差。以下全部以跟焦真值为参考，时序指标为前轮同色彩空间、同对应点/插值权及源帧掩码；PSNR 越高越好，残差越低越好。',
           '', '## 1. SHARP 自身选焦与真值尺度诊断（同时列 A 及真值深度臂）']
    for name,arms in [('3 场合并',overall),*[(n,v['arms']) for n,v in scenes.items()]]:
        lines+=['',f'### {name}','','| 臂 | 远焦/全图 PSNR | 全图 p50/p95 | 远焦 p50/p95 | 杆边 p50/p95 |','|---|---|---|---|---|']
        for a,v in arms.items():
            opt=v['optical']
            def cell(k):
                d=v['temporal'][k]
                return '不可评价' if d['p50'] is None else f'{fmt(d["p50"],5)}/{fmt(d["p95"],5)} ({d["pixels"]:,}; {d["coverage"]:.2%})'
            lines.append(f'| {a} | {opt["far"]["psnr"]:.3f}/{opt["full"]["psnr"]:.3f} | {cell("full")} | {cell("far")} | {cell("rod_edge")} |')
    for name,v in scenes.items():
        lines+=['',f'### {name} SHARP 逐帧（m；尺度按 F_GT/F_SHARP）','','| 帧 | 原生 P | GT 焦距 | 比值 | 缩放 | 主体有效数/总数 | P far/full | aligned far/full |','|---|---:|---:|---:|---:|---|---|---|']
        for r in v['rows']:
            def sc(a):return '/'.join(f'{r["scores"][a][k]["psnr"]:.2f}' for k in REGS)
            lines.append(f'| {r["frame"]:03d} | {r["SHARP_focus"]:.5f} | {r["gt_focus"]:.5f} | {r["SHARP_subject_ratio"]:.4f} | {r["aligned_scale"]:.4f} | {r["SHARP_subject_pixels"]}/{r["GT_subject_pixels"]} | {sc("SHARP-P")} | {sc("SHARP-aligned")} |')
    lines+=['','## 2. 深度 × 渲染 × 见证颜色','g 与 h 保持同一 GT 中心深度（无效中心按静态登记口径填 10km）。GT 撕裂由既有中点标签规则在 33 帧重算。S2 直接复用已登记的可见见证与 4×4 纯度阈值、逐通道中位数，光圈未覆盖之处仍有 F2 fallback。g 无撕裂与上一轮静态 GT_F2 口径匹配；另列 g-tear。']
    for name,m in mats.items():
        lines+=['',f'### {name}','','| 区域/深度 | 我们 F2 | 我们 S2 | BokehMe |','|---|---:|---:|---:|']
        for region,x in m.items():
            for arm,k in [('A','A'),('GT 无撕裂','GT'),('GT 真值撕裂','GT_tear')]:
                v=x[k];lines.append(f'| {region} {arm} | {fmt(v["F2"],3)} | {fmt(v["S2"],3)} | {fmt(v["BokehMe"],3)} |')
        for reg,x in m.items():
            lines.append(f'- {reg}：S2−F2 {x["S2_delta"]:+.3f} dB；h−g-S2 {x["S2_remaining_gap"]:+.3f}；A 上差值 {x["BokehMe_advantage_A"]:+.3f}，GT 上差值 {x["BokehMe_advantage_GT"]:+.3f}；差中差 {x["tolerance_difference_db"]:+.3f} dB（含真值撕裂的对应差中差 {x["matched_tear_tolerance_difference_db"]:+.3f}）。')
    lines+=['','S2 见证及有效放置（每场合并点数，非像素数）：']
    for n,v in scenes.items():
        parents=sum(r['witness']['parents'] for r in v['rows']);q=sum(r['witness']['qualified'] for r in v['rows'])
        p=sum(r['placement']['g']['placed'] for r in v['rows'])
        pt=sum(r['placement']['g-tear']['placed'] for r in v['rows'])
        lines.append(f'- {n}: {q:,}/{parents:,} 合格；无撕裂/真值撕裂放置 {p:,}/{pt:,}。')
    lines+=['','既有 45 帧静态比较：GT BokehMe 35.40、GT F2 32.51、剥离真值隐藏层 35.18 dB；v2@4k 同深度 28.98 vs 27.98。与本轮三场难例比较方向时须注意场景选择以及 S2 不等于剥离真值。','','## 3. 杆深度与逐帧质量','比例分母为杆边 ±2 px 内 GT 深度 < 0.6 主体深度的有效像素；d 的下一对远焦/杆边时序 p95 取原共同可见重投影。']
    for name,rows in rod.items():
        lines+=['',name,'','| 帧 | 像素 | 深度比>1.5 | 虚化比<0.6 | d 远焦 PSNR | t→t+1 far/rod p95 |','|---|---:|---:|---:|---:|---|']
        for r in rows:
            p=r['next_pair']
            score='—' if p is None else '/'.join(fmt(p['regions'][k]['p95'],5) for k in ('far','rod_edge'))
            lines.append(f'| {r["frame"]:03d} | {r["pixels"]} | {r["depth_ratio_gt_1_5_fraction"]:.2%} | {r["blur_ratio_lt_06_fraction"]:.2%} | {r["d_far_psnr"]:.3f} | {score} |')
    lines+=['','深度剖面（绿带为实际杆；SHARP 原生尺度未对齐）：',*[f'- [{p}]({p})' for p in profiles]]
    lines+=['','## 3.2 dev010 墙面保护规则','分区仅取 GT P2 主体带内 DA3 有值的墙/地板。修正量=预测逆深度−DA3 逆深度（m⁻¹，带符号）。']
    for g in protection['pooled']:
        lines+=['',f'### {g}','','| 帧 | 像素数 | conf p10/p50/p90 | 0.05/0.2/1 | 保留修正 p10/p50/p90 | 关闭保护 p10/p50/p90 |','|---|---:|---|---|---|---|']
        for label,v in [('合并',protection['pooled'][g]),*[(str(r['frame']),r['groups'][g]) for r in protection['rows']]]:
            def dist(k):return '/'.join(fmt(v[k][q],4) for q in ('p10','p50','p90'))
            atten='/'.join(f'{x:.1%}' for x in v['attenuation_fractions'].values())
            lines.append(f'| {label} | {v["pixels"]} | {dist("confidence")} | {atten} | {dist("protected_delta")} | {dist("unprotected_delta")} |')
    lines+=['','b/d 主体墙面与近物体（GT <1.5m）PSNR：','','| 帧 | 墙像素 | b 墙 | d 墙 | 近物像素 | b 近物 | d 近物 |','|---|---:|---:|---:|---:|---:|---:|']
    for r in protection['rows']:
        b,d=r['psnr']['b'],r['psnr']['d']
        lines.append(f'| {r["frame"]:03d} | {b["subject_wall"]["pixels"]} | {b["subject_wall"]["psnr"]:.3f} | {d["subject_wall"]["psnr"]:.3f} | {b["near_objects"]["pixels"]} | {b["near_objects"]["psnr"]:.3f} | {d["near_objects"]["psnr"]:.3f} |')
    lines+=['','## 图像','',*[f'- [{p}]({p})' for p in pics]]
    save_json(OUT/'summary.json',result);save_json(RECORD,result)
    (OUT/'汇总.md').write_text('\n'.join(lines)+'\n')
    print('A_VIDEO_CORRECT_SUMMARY',result['new_logical_bytes'],flush=True)

if __name__=='__main__':report()
