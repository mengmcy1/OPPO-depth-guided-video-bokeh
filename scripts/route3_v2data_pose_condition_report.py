"""Report paired pose-condition, F2-cross, and renderer-card evidence."""
import argparse
from pathlib import Path
import warnings

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from route3_ovg_subpixel import save_json
from route3_v2data_ffgs_report import draw_grid, image_scalar
from route3_v2data_pose_cards import ARCHIVE, FACTORS
from route3_v2data_pose_condition import OUT, ROOT, COMBINATIONS, THIN_FOCUS, read
from route3_v2data_stage1_visualize import largest_error_crop, rgb_image

RECORD=ROOT/"03_实验记录/records/route3-v2data-pose-condition-2026-12-13.json"
REGION_LABELS=dict(near_in_focus="近焦焦内",far_recoverable="远焦可恢复",boundary_2px="边界 ±2 px",full_image="全图")


def n(value,places=2):
    return "—" if value is None else f"{value:.{places}f}"


def percentage(value):
    return "—" if value is None else f"{100*value:.2f}%"


def sname(scene):
    return "dev"+scene.split("-")[1]


def load_pictures(folder):
    with np.load(folder/"pictures.npz") as a:
        return {k:a[k] for k in a.files}


def actual_focus(folder,arm,case,mode):
    rows=read(folder/"report.json")["arms"][arm]["optical"]
    return next((row["对焦距离"] for row in rows if row["case"]==case and row["mode"]==mode),None)


def heatmaps(folder,path):
    with np.load(folder/"reprojection.npz") as d:
        id_to_pos={int(j):i for i,j in enumerate(d["neighbor_ids"])}
        fig,axes=plt.subplots(2,2,figsize=(9,8),layout="constrained")
        for row,arm in enumerate(("E1","E2")):
            for col,(name,key) in enumerate((("Local cost 2","local_ids"),("Nearest 4","nearest_ids"))):
                ids=[id_to_pos[int(j)] for j in d[key]]
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore",message="All-NaN slice encountered")
                    err=np.nanmedian(d[arm][ids],axis=0)
                ax=axes[row,col]
                im=ax.imshow(err,cmap="magma",vmin=0,vmax=10)
                if d["rod"].any():
                    ax.contour(d["rod"],levels=[.5],colors=["#2efcff"],linewidths=.35)
                ax.set_title(f"{arm} · {name}")
                ax.axis("off")
        fig.colorbar(im,ax=list(axes.ravel()),shrink=.85,label="Median reprojection error (px), clipped at 10")
        fig.suptitle(f"{sname(folder.parent.name)} f030 · GT camera-axis points, sensor K")
        fig.savefig(path,dpi=140)
        plt.close(fig)


def optical_panels(folder,dest,stage):
    available=load_pictures(folder)
    reports=read(folder/"report.json")
    frames=[k for k in reports["arms"]]
    order=("E0","E1","E2") if stage==0 else ("P0","P1","P2","P3")
    first=order[0]
    case="f030-focus1-N1.4"
    truth=available.get(first+"/"+case+"/truth")
    if truth is None:
        return []
    a_reference=available[first+"/"+case+"/P"]
    crop=largest_error_crop(a_reference,truth,np.ones(truth.shape[:2],bool))
    paths=[]
    for mode in ("P","G"):
        images={a:available.get(f"{a}/{case}/{mode}") for a in order}
        preds=[images[a] for a in order]
        title=f"{sname(folder.parent.name)} f030 · {mode}, far, f/1.4"
        captions=["Cycles"]+[f"{a} · {n(actual_focus(folder,a,case,mode))} m" if a in frames else f"{a} skipped"
                            for a in order]
        content=[("Full image",[rgb_image(truth),*[rgb_image(x) if x is not None else None for x in preds]]),
                 ("Same crop",[rgb_image(truth).crop(crop),*[rgb_image(x).crop(crop) if x is not None else None for x in preds]]),
                 ("RGB error (same scale 0–0.25)",[None,*[image_scalar(np.abs(x-truth).mean(-1),.25,cv2.COLORMAP_INFERNO).crop(crop)
                                                         if x is not None else None for x in preds]])]
        if stage==1:
            for kind,label in (("F2","F2 alone · same crop"),("back","Back-layer contribution, 0–1")):
                vals=[available.get(f"{a}/{kind}/{case}/{mode}") for a in order]
                content.append((label,[None,*[(rgb_image(v) if v.ndim==3 else image_scalar(v,1.,cv2.COLORMAP_TURBO)).crop(crop)
                                               if v is not None else None for v in vals]]))
        path=dest/f"step{stage}-{sname(folder.parent.name)}-f030-far-{mode}.png"
        if not path.is_file():
            draw_grid(path,title,captions,content)
        paths.append(str(path.relative_to(OUT)))
    return paths


def panels(step):
    out=OUT/"panels"
    out.mkdir(exist_ok=True)
    contents=[]
    for folder in sorted((OUT/f"step{step}").glob("development-*/f030")):
        if folder.parent.name.split("-")[1] not in THIN_FOCUS:
            continue
        if (folder/"pictures.npz").is_file():
            contents.extend(optical_panels(folder,out,step))
        if step==0 and (folder/"reprojection.npz").is_file():
            dest=out/f"step0-{sname(folder.parent.name)}-reprojection.png"
            if not dest.is_file():
                heatmaps(folder,dest)
            contents.append(str(dest.relative_to(OUT)))
    return contents


def old_bokehme():
    archive=read(ARCHIVE/"summary.json")
    data={}
    for setting,row in archive["tables"].items():
        data[setting]={}
        for name,bokeh in row["metrics"]["GT_BokehMe"].items():
            f2=row["metrics"]["GT_F2"][name]
            data[setting][name]=dict(BokehMe=bokeh["psnr"],K64_F2=f2["psnr"],paired=bokeh["paired"],
                                     pooled_delta=bokeh["pooled_delta"])
    return data


def print_optical(lines,title,table):
    lines.extend(["",f"### {title}","",
        "| 焦点 / 光圈 / 主体 / 区域 | 对照 | 基线合并 dB | 对比合并 dB | 合并差 dB | 场景配对中位 dB | ＋／－／＝ | 共同 case |",
        "|---|---|---:|---:|---:|---:|---:|---:|"])
    for label,groups in table.items():
        for comparison,r in groups.items():
            cells=label.rsplit("/",1)
            title=cells[0]+"/"+REGION_LABELS[cells[1]]
            lines.append(f"| {title} | {comparison} | {n(r['base']['psnr'])} | {n(r['new']['psnr'])} | "
                         f"{n(r['delta_db'])} | {n(r['median_db'])} | {r['positive']}/{r['negative']}/{r['tied']} | {r['common_cases']} |")


def print_scene_paired(lines,table):
    lines.extend(["","f/1.4 P 焦点区逐场景差值见下表。两种光圈、两种对焦及四个区域的逐场景合并值与配对差都随记录发布。",""])
    near=table.get("P/f1.4/focus0/near_in_focus",{})
    far=table.get("P/f1.4/focus1/far_recoverable",{})
    comparisons=sorted(near.keys()|far.keys())
    if not comparisons:
        return
    names=sorted({s for row in (*near.values(),*far.values()) for s in row["per_scene"]})
    lines.append("| 场景 | "+" | ".join(f"{c} 近焦／远焦" for c in comparisons)+" |")
    lines.append("|---|"+"---:|"*len(comparisons))
    for scene in names:
        cells=[]
        for c in comparisons:
            cells.append("/".join(n(group.get(c,{}).get("per_scene",{}).get(scene,{}).get("delta_db")) for group in (near,far)))
        lines.append("| "+sname(scene)+" | "+" | ".join(cells)+" |")


def card_findings(cards):
    result=[]
    for row in cards["rows"]:
        values={k:v["width_px"] for k,v in row["measurements"].items()}
        truth,baseline=values["Cycles"],values["visible"]
        if truth is None or baseline is None:
            best=None
        else:
            gains={k:abs(baseline-truth)-abs(v-truth) for k,v in values.items()
                   if v is not None and k not in ("Cycles","visible")}
            best=dict(sorted(gains.items(),key=lambda x:-x[1])) if gains else None
        result.append(dict(card=row["card"],case=row["case"],widths=values,absolute_width_error_reduction_px=best))
    return result


def write_markdown(result):
    step0=result["step0"]
    step1=result.get("step1")
    cards=result.get("cards")
    lines=["# 位姿条件、F2 交叉和渲染器卡片归因","","## 怎么读","",
        "E0 用给定相机和对应 DA3 深度，E1 用 DA3 自估相机和深度、平移乘 1，E2 在同一自估输入上乘盲倍率。第 0 步三臂均使用登记的给定相机 F2 v2。E2−E1 隔离倍率的效果，E1−E0 包含自估相机和 DA3 深度联合变化。",
        "P 焦使用各臂深度对同一主体计算的焦距，G 焦共用真值焦距。每个配对只给同一评分掩码和同一案例累加 SSE，再按 SSE/(3×像素数) 算合并 PSNR。场景中位与正负场景数等权统计。",
        "重投影把同一组米制真值相机坐标点分别用两套相对位姿投向邻帧，保留原传感器内参。p50/p90 的主表分母为两套投影各自与真值都在画内的点，记录另附 E1/E2 共用画内点。",
        "冻结 HR 的原始平坦率沿用温度 8、最大概率小于 2/有效候选数。有峰表示有有效候选且非平坦。主峰命中以登记的半候选间隔判断。四种杆缝组合只在两端均有效且三臂共有的可靠真值杆缝像素对上比较，缺失数另列。",
        "卡片以原 Cycles EXR 和同一条右边缘为参照。10–90% 宽度和全图 PSNR 使用线性 RGB。透射及颜色贡献由逐光圈样本的透明度与预乘颜色累加。","",
        "## 第 0 步 · 显式位姿条件","",
        f"完成 {step0['scored_frames']} 帧。建议正式自估条件为 **{step0['proposed_estimated']}**。"
        f"原 thin-match A 的 E0/E2 合并值最大复现差分别为 {n(step0['historical_replay']['E0']['max_abs_pooled_delta_db'],5)} / "
        f"{n(step0['historical_replay']['E2']['max_abs_pooled_delta_db'],5)} dB。"]
    if "archived_conditions" in step0:
        lines.append("12 月 1 日记录的 A 行是 R5 给定相机和相应 DA3 深度，近／远为 35.83／30.57 dB。"
                     "A_blind 行是 R6 自估相机和深度再乘盲倍率，近／远为 34.80／25.72 dB。"
                     "两行使用 F2 v1 和固定可见面元，历史差值含输入来源变化。本轮以 E2−E1 单独验证倍率。")
    print_optical(lines,"四区配对",step0["optical"])
    print_scene_paired(lines,step0["optical"])
    lines.extend(["","### 位姿像素偏差","","| 场景 | 盲倍率 | Sim3 中心 RMSE m | 旧倍率 / 深度标尺 | E1 / E2 深度标尺比 | 邻帧/区域 | E1 p50/p90 px | E2 p50/p90 px | E1 / E2 / GT 可见样本 |",
                  "|---|---:|---:|---:|---:|---|---:|---:|---:|"])
    for scene,row in step0["scenes"].items():
        for k,v in row["reprojection"]["E1"].items():
            e2=row["reprojection"]["E2"][k]
            flag=" ⚑" if v["p50"] is not None and v["p50"]>2 else ""
            lines.append(f"| {sname(scene)}{flag} | {n(row['blind_multiplier'],3)} | {n(row['sim3_camera_center_rmse_m'],4)} | "
                         f"{n(row['old_over_depth_gauge_sim3'],3)} | {n(row['E1_over_depth_gauge_sim3'],3)} / "
                         f"{n(row['E2_over_depth_gauge_sim3'],3)} | {k} | {n(v['p50'])}/{n(v['p90'])} | {n(e2['p50'])}/{n(e2['p90'])} | "
                         f"{v['n']:,} / {e2['n']:,} / {v['gt_in_view']:,} |")
    lines.extend(["","⚑ 表示 E1 的该分组重投影 p50 超过 2 px。Sim3 中心 RMSE 对整体平移倍率不敏感，按该场景共用一值。",
                  "","### 冻结 HR 的杆缝原始匹配","",
                  "| 场景 / 臂 | 杆：有效数 / 平坦率 / 主峰命中 | 缝：有效数 / 平坦率 / 主峰命中 | 可靠对 / 本臂双端有效 / 三臂共用 | 杆峰缝平 / 两平 / 两峰 / 杆平缝峰 |",
                  "|---|---:|---:|---:|---:|"])
    for scene,arms in step0["hr"].items():
        for arm,r in arms.items():
            rr = [f"{r[z]['valid']:,} / {percentage(r[z]['raw_flat_rate'])} / {percentage(r[z]['raw_peak_hit_rate'])}" for z in ("rod","gap")]
            counts=r["pair_counts"]
            groups=r["combinations"]["common_counts"]
            lines.append(f"| {sname(scene)}/{arm} | {rr[0]} | {rr[1]} | {counts['total']:,} / {counts['both_valid']:,} / "
                         f"{counts['common_all_arms']:,} | "+" / ".join(f"{groups[k]:,}" for k in COMBINATIONS)+" |")
    lines.extend(["","## 第 1 步 · 可见层 × F2 交叉",""])
    if step1:
        check=step1["coordinate_check"]
        lines.append(f"P0＝E0，P1＝{step1['estimated']} 配给定 F2，P3＝同一自估条件配重建 F2。完成 {step1['scored_frames']} 帧，重建 {step1['built_F2']} 份 F2。")
        if not check["render_P2"]:
            lines.append(f"P2 跳过。两份 F2 均在目标相机局部 OpenCV 坐标，使用同一传感器内参。检查到 "
                         f"{len(check['unsafe'])}/{check['checked_frames']} 帧的轴向深度、相机基线尺度或共同支持不满足交叉组合要求。"
                         "门槛为两个尺度比均在 [1/1.1,1.1]，轴向比较至少 2,000 个共同高支持像素。逐帧诊断见输出。")
        lines.append("A-color 覆盖为远焦可恢复区内，K64 光线的 A-color α≥0.5 比例。后层覆盖为合成权重 >0.001 的 SHARP 后层光线比例。LaMa 掩码使用远焦评分区作分母。")
        print_optical(lines,"四区配对",step1["optical"])
        print_scene_paired(lines,step1["optical"])
        lines.extend(["","| 臂/场景/焦法/光圈 | 评分光线 | A-color 覆盖 | 后层有效覆盖 | 平均 A-color α | 平均后层权重 | LaMa 掩码 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for a,groups in step1["coverage"].items():
            for key,cases in groups.items():
                if key!="all" and key.split("-")[1] not in THIN_FOCUS:
                    continue
                for case,r in cases.items():
                    lines.append(f"| {a}/{key if key=='all' else sname(key)}/{case} | {r['rays']:,} | "
                                 f"{percentage(r['A_color_ray_coverage'])} | {percentage(r['back_layer_ray_coverage'])} | "
                                 f"{n(r['mean_A_color_alpha'],4)} | {n(r['mean_back_layer_weight'],4)} | {percentage(r['LaMa_mask_fraction'])} |")
        lines.extend(["","| 相同评分支持的覆盖差 | 评分光线 | A-color 覆盖变化（百分点） | 后层有效覆盖变化（百分点） | 平均后层权重变化 |",
                      "|---|---:|---:|---:|---:|"])
        for comparison,scopes in step1.get("coverage_changes",{}).items():
            for cell,v in scopes["all"].items():
                d=v["delta"]
                lines.append(f"| {comparison}/{cell} | {v['rays']:,} | {n(100*d['alpha_ge_half_rays'])} | "
                             f"{n(100*d['back_effective_rays'])} | {n(d['back_weight_sum'],5)} |")
    else:
        lines.append("F2 交叉评价尚未汇总。")
        if "provisional_coordinate_check" in result:
            c=result["provisional_coordinate_check"]
            lines.append(f"坐标与尺度检查已覆盖 {c['checked_frames']} 帧，其中 {len(c['unsafe'])} 帧不满足 P2 交叉要求。")
    lines.extend(["","## 第 2 步 · 卡片单因素归因",""])
    if cards:
        names=list(FACTORS)
        lines.extend(["| 卡片 / 案例 | Cycles 宽度 px | "+" | ".join(f"{k} 宽度 px／全图 dB" for k in names)+" |",
                      "|---|---:|"+"---:|"*len(names)])
        for r in cards["rows"]:
            vals=[n(r["measurements"][k]["width_px"])+"/"+n(r["scores"][k]["psnr"]) for k in names]
            lines.append(f"| {r['card']}/{r['case']} | {n(r['measurements']['Cycles']['width_px'])} | "+" | ".join(vals)+" |")
        lines.extend(["","上表的隐藏层使用解析矩形中受针孔视图遮挡的部分，在 5×5 子像素处计算真实几何和颜色，和可见层共用深度排序。每个变体直接与 visible 比较。"])
        lines.extend(["","| 卡片 / 案例 | 因素 | 边缘前 8 px T／可见权重／隐藏权重 | 边缘后 8 px T／可见权重／隐藏权重 |",
                      "|---|---|---:|---:|"])
        for r in cards["rows"]:
            for a,v in r["transmittance_sides"].items():
                cells=[" / ".join(n(v[side][k],3) for k in ("T","visible_weight","hidden_weight")) for side in ("front_8px","back_8px")]
                lines.append(f"| {r['card']}/{r['case']} | {a} | {cells[0]} | {cells[1]} |")
    lines.extend(["","### 历史同真值深度对照","","| 光圈/主体 | 区域 | BokehMe dB | K64+F2 dB | BokehMe−F2 场景配对中位 dB | 合并差 dB |",
                  "|---|---|---:|---:|---:|---:|"])
    for setting,vals in result["archived_bokehme"].items():
        for region,r in vals.items():
            lines.append(f"| {setting} | {REGION_LABELS[region]} | {n(r['BokehMe'])} | {n(r['K64_F2'])} | "
                         f"{n(r['paired']['median_db'])} | {n(r['pooled_delta'])} |")
    lines.extend(["","## 结论",""])
    lines.extend("- "+v for v in result.get("conclusions",[]))
    lines.extend(["","## 产物与跳过项",""])
    for p in result["panels"]:
        note=result.get("panel_observations",{}).get(p)
        lines.append(f"- [{p}]({p})"+(f"。{note}" if note else ""))
    lines.append("- 配对明细、F2 缓存和逐光线汇总分别位于 step0、step1、F2-estimated 和 cards。")
    skips={"第 0 步":step0["skips"]}
    if step1:
        skips["第 1 步"]=step1["skips"]
    if cards:
        skips["卡片"]=cards["skips"]
    for stage,rows in skips.items():
        if not rows:
            continue
        keys=sorted({(x.get("scene",x.get("card","")),x.get("frame",0),x.get("case",""),x["reason"]) for x in rows})
        lines.append(f"- {stage} {len(rows)} 条跳过记录。")
        lines.extend(f"  - {scene} f{frame:03d} {case}。{error}" for scene,frame,case,error in keys)
    name="汇总.md" if "step1" in result else "阶段汇总.md"
    (OUT/name).write_text("\n".join(lines)+"\n",encoding="utf-8")


def conclusions(result):
    step0=result["step0"]
    far=step0["optical"]["P/f1.4/focus1/far_recoverable"]
    scale=far["E2-E1"]
    near=step0["optical"]["P/f1.4/focus0/near_in_focus"]["E2-E1"]
    labels=", ".join(sname(x) for x in step0["E1_projection_flags_over_2px"])
    lines=[
        f"建议 E1 作为正式自估位姿条件。f/1.4 P 远焦 E0/E1/E2 为 {n(far['E1-E0']['base']['psnr'])}/"
        f"{n(scale['base']['psnr'])}/{n(scale['new']['psnr'])} dB。E2−E1 合并差 {scale['delta_db']:+.2f} dB，"
        f"配对中位 {scale['median_db']:+.3f} dB（{scale['positive']} 正，{scale['negative']} 负）。"
        f"近焦合并差为 {near['delta_db']:+.2f} dB。整体远焦缺口在 E1 已经出现。",
        f"E1 的 local_cost 两邻帧或最近四邻帧分组有 {len(step0['E1_projection_flags_over_2px'])} 场 p50 超过 2 px"
        f"（{labels}）。逐场景误差方向不同，E2 在 dev005 的杆上增大投影误差，在 dev004 的杆上减小误差。"
    ]
    if result.get("step1"):
        s=result["step1"]
        d=s["optical"]["P/f1.4/focus1/far_recoverable"]
        g=s["optical"]["G/f1.4/focus1/far_recoverable"]
        lines.append(f"同一 E1 可见层换为 E1 F2 后，P 远焦 {n(d['P3-P1']['base']['psnr'])}→"
                     f"{n(d['P3-P1']['new']['psnr'])} dB，配对中位 {d['P3-P1']['median_db']:+.2f} dB。"
                     f"G 远焦 {n(g['P3-P1']['base']['psnr'])}→{n(g['P3-P1']['new']['psnr'])} dB，"
                     f"配对中位 {g['P3-P1']['median_db']:+.2f} dB。")
    if result.get("cards"):
        cards=result["cards"]["rows"]
        for focus in ("near","far"):
            bycase=[r for r in cards if r["case"].startswith(focus)]
            changed=[r for r in bycase if all(r["measurements"][a]["width_px"] is not None for a in ("Cycles","visible","hidden"))]
            count=sum(abs(r["measurements"]["hidden"]["width_px"]-r["measurements"]["Cycles"]["width_px"])<
                      abs(r["measurements"]["visible"]["width_px"]-r["measurements"]["Cycles"]["width_px"]) for r in changed)
            lines.append(f"{'近焦' if focus=='near' else '远焦'}卡片中，补入解析隐藏层让 {count}/{len(changed)} 个边缘的宽度更接近 Cycles。")
        kdiff=max(abs(r["measurements"]["K256"]["width_px"]-r["measurements"]["visible"]["width_px"])
                  for r in cards if all(r["measurements"][a]["width_px"] is not None for a in ("visible","K256")))
        odiff=max(abs(r["measurements"]["opacity1"]["width_px"]-r["measurements"]["visible"]["width_px"])
                  for r in cards if all(r["measurements"][a]["width_px"] is not None for a in ("visible","opacity1")))
        missing=sum(r["measurements"]["sigma007"]["width_px"] is None for r in cards)
        lines.append(f"K64→K256 宽度变化最大 {kdiff:.2f} px，不透明度 0.999→1 最大 {odiff:.3f} px。"
                     f"σ 缩至 0.07 px 时 {missing}/{len(cards)} 张卡片未达到登记颜色的 90% 交点，透射图显示面内覆盖下降。")
        lines.append("近焦可见层在边缘背侧留下未填透射，远焦可见层在前景侧留下未填透射。"
                     "解析隐藏颜色填入这些位置，恢复了过渡形状。该归因适用于本轮解析卡片。")
    return lines


def repository_record(result):
    from collections import Counter
    from copy import deepcopy

    record=deepcopy(result)
    for stage in ("step0","step1","cards"):
        if stage in record:
            rows=record[stage].pop("skips",[])
            record[stage]["skips_by_reason"]=dict(Counter(r["reason"] for r in rows))
    if "step1" in record:
        check=record["step1"]["coordinate_check"]
        details=check.pop("unsafe")
        check["unsafe_frames"]=len(details)
        check["unsafe_by_scene"]=dict(Counter(r["scene"] for r in details))
    record["artifacts"]=dict(output=str(OUT.relative_to(ROOT)),summary="汇总.md",complete_tables="summary.json",
                             reprojections="step0/<scene>/<frame>/reprojection.npz",
                             matching="step0/<scene>/<frame>/E*-matching.npz",
                             guarded_F2="F2-estimated/<scene>/<frame>/pose-receipt.json",
                             coordinate_check="step1-coordinate-check.json",cards="cards/<card>/<case>.npz")
    return record


def collect(*,partial=False):
    step0=read(OUT/"step0-summary.json")
    figures=panels(0)
    result=dict(configuration=dict(development_scenes=15,frames=[1,30,60],f_stops=[1.4,2.0],
                   focus=["P","G"],given_F2="F2 v2 registered cache",models="A 1b 30k, 18k tear, HR 10k EMA",
                   estimated_conditions=dict(E1="DA3 estimated depth and poses, multiplier 1",E2="same estimate with archived blind translation multiplier"),
                   independent_test_scenes=0,weights_updated=False),
                step0=step0,archived_bokehme=old_bokehme(),panels=figures)
    if (OUT/"step1-summary.json").is_file():
        result["step1"]=read(OUT/"step1-summary.json")
        figures.extend(panels(1))
    elif (OUT/"step1-coordinate-check.json").is_file():
        result["provisional_coordinate_check"]=read(OUT/"step1-coordinate-check.json")
    if (OUT/"cards/summary.json").is_file():
        result["cards"]=read(OUT/"cards/summary.json")
        result["card_width_effects"]=card_findings(result["cards"])
        figures.extend(r["panel"] for r in result["cards"]["rows"])
    result["conclusions"]=conclusions(result)
    result["panel_observations"]={
        "panels/step0-dev005-reprojection.png":"E2 的细杆位置投影偏差明显升高，E1 保留部分偏差，近四帧的细杆偏差更突出。",
        "cards/straight/near-N1.4.png":"仅可见层在远侧边缘留下暗带，隐藏层贡献消去暗带并缩窄 10–90% 宽度。",
        "cards/thin/far-N1.4.png":"仅可见层在虚化前景一侧出现暗色缺口，解析隐藏贡献与未填透射在相同位置，补入后边缘轮廓接近 Cycles。",
    }
    result["panel_observations"]={k:v for k,v in result["panel_observations"].items() if k in figures}
    filename="summary.json" if "step1" in result else "summary-partial.json"
    save_json(OUT/filename,result)
    write_markdown(result)
    if not partial and "step1" in result and "cards" in result:
        save_json(RECORD,repository_record(result))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partial", action="store_true")
    a=p.parse_args()
    collect(partial=a.partial)
