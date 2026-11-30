"""Aggregate matched optical cases and render evidence for the forward-Gaussian baselines."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from PIL import Image, ImageDraw

from route3_ovg_subpixel import ROOT, save_json
from route3_v2data_E_labels import load
from route3_v2data_ffgs import METHODS, OUT, PANEL_SCENES
import route3_v2data_stage1_visualize as gallery


REGIONS=("near_in_focus","far_recoverable","boundary_2px","full_image")
SCOPES=("development","thin_structure","legacy")
E_QUERY=ROOT/"outputs/route3-v2data-E-query-2026-11-27-01"
E_V4=ROOT/"outputs/route3-v2data-E0-v4-2026-11-27-01"
STAGE3=ROOT/"outputs/route3-v2data-stage3c-2026-11-26-01/evaluation/step-000000/ema/report.json"
ARCHIVE=("OVG＋v2a＋Query","v1@2k＋Query","v2@4k＋Query","v3@4k＋Query（诊断）",
         "v4@1k＋Query（规则点）","v4@2k＋Query（诊断）")
PAIRS=("v2@4k＋Query","SHARP · native · anchored")


def pool(rows):
    eligible=[m for m in rows if m and m["pixels"]]
    pixels=sum(x["pixels"] for x in eligible)
    if not pixels:
        return dict(psnr=None,patch_lpips=None,pixels=0,sse=0.,cases=0)
    sse=sum(v["sse"] for v in eligible)
    with_lpips=[v for v in eligible if v.get("patch_lpips") is not None]
    lpips=(sum(v["patch_lpips"]*v["pixels"] for v in with_lpips)/
           sum(v["pixels"] for v in with_lpips)) if with_lpips else None
    return dict(psnr=float(-10*np.log10(max(sse/(3*pixels),1e-12))),patch_lpips=lpips,pixels=pixels,
                sse=sse,cases=len(eligible))


def contrast(cur,base):
    grouped=defaultdict(list)
    mismatch=0
    for k in sorted(cur.keys() & base.keys()):
        if cur[k]["pixels"]!=base[k]["pixels"]:
            mismatch+=1
        elif cur[k]["pixels"]:
            grouped[k[0]].append(k)
    diff={s:pool([cur[k] for k in ks])["psnr"]-pool([base[k] for k in ks])["psnr"]
          for s,ks in grouped.items()}
    values=list(diff.values())
    return dict(median_db=float(np.median(values)) if values else None,positive=sum(d>0 for d in values),
                negative=sum(d<0 for d in values),ties=sum(d==0 for d in values),
                paired_scenes=len(values),support_mismatch_cases=mismatch)


def archived_methods():
    for row in load(STAGE3)["rows"]:
        if row["status"]!="evaluated":
            continue
        identity=dict(scene=row["scene"],cohort=row["cohort"],frame=row["frame"],method="OVG 起点 V0＋Query")
        yield dict(**identity,case=row["case"],fstop=1.4,focus_mode="P",focus_index=row["focus_index"],metrics=row["on"])
        yield dict(**identity,kind="zero",metrics=dict(visible=row["zero_visible"],combined=row["zero_combined"]))
    arms=load(E_QUERY/"all-case-rows.json")
    data=dict(zip(ARCHIVE[:4],(arms[a] for a in "ABCD"),strict=True))
    for method,path in zip(ARCHIVE[4:],(E_V4/"selection-points/v4-001000/full",
                                      E_V4/"comparisons-2k/v4-2k/full"),strict=True):
        data[method]=[r for f in sorted(path.glob("frames/*/*.json")) for r in load(f)["rows"]]
    for method,rows in data.items():
        for row in rows:
            if row["status"]!="evaluated":
                continue
            key=("near_in_focus","far_recoverable")[row["focus_index"]]
            raw=row.get("Query") or row.get("far",{}).get("Query")
            if raw:
                yield dict(scene=row["scene"],cohort=row["cohort"],frame=row["frame"],case=row["case"],
                           method=method,geometry=None,appearance=None,fstop=1.4,focus_mode=row["focus_mode"],
                           metrics={key:raw},focus_index=row["focus_index"])
            if row["focus_mode"]=="P" and "zero_visible" in row and "zero_combined" in row:
                yield dict(scene=row["scene"],cohort=row["cohort"],frame=row["frame"],
                           method=method,geometry=None,appearance=None,kind="zero",
                           metrics=dict(visible=row["zero_visible"],combined=row["zero_combined"]))


def native_methods(output):
    reports={}
    for method in METHODS:
        for file in sorted((output/"evaluation"/method).glob("*/*/report.json")):
            data=load(file)
            reports[method,data["scene"],data["frame"]]=data
    return reports


def in_scope(row,scope):
    return (row["cohort"]=="development" and row["scene"].split("-")[1] in {"003","004","005"}
            if scope=="thin_structure" else row["cohort"]==scope)


def label(row):
    if row.get("geometry") is None:
        return row["method"]
    return f"{row['method']} · {row['geometry']} · {row['appearance']}"


def summarize(rows):
    out={}
    for scope in SCOPES:
        group=[r for r in rows if in_scope(r,scope)]
        arms=list(dict.fromkeys(label(r) for r in group))
        zero={}
        for arm in arms:
            entries=[r for r in group if r.get("kind")=="zero" and label(r)==arm]
            zero[arm]={k:pool([v["metrics"].get(k) for v in entries])
                       for k in ("visible","native_unfilled","combined")}
        tables={}
        for stop in (1.4,2.):
            for mode in ("P","G"):
                entries=[v for v in group if v.get("fstop")==stop and v.get("focus_mode")==mode]
                columns={}
                for arm in arms:
                    block=[r for r in entries if label(r)==arm]
                    metrics={}
                    for region in REGIONS:
                        cur={(r["scene"],r["case"]):r["metrics"][region] for r in block if region in r["metrics"]}
                        paired={}
                        for baseline in PAIRS:
                            control={(r["scene"],r["case"]):r["metrics"][region] for r in entries
                                     if label(r)==baseline and region in r["metrics"]}
                            paired[baseline]=contrast(cur,control)
                        metrics[region]=dict(**pool(cur.values()),paired=paired)
                    columns[arm]=metrics
                tables[f"{stop:g}/{mode}"]=columns
        out[scope]=dict(tables=tables,zero=zero)
    return out


def resources(reports):
    stats={}
    for method in METHODS:
        local=[r for (m,_,_),r in reports.items() if m==method and "inference" in r]
        # Multiview target clouds share one inference for the source scene.
        inferred={}
        for row in local:
            key=row["scene"] if row["inference"]["input_views"]>1 else (row["scene"],row["frame"])
            inferred[key]=row["inference"]
        inference=list(inferred.values())
        images=[v for r in local for v in r["rows"] if v.get("seconds") is not None]
        anchors=[r["anchor"]["wall_seconds"] for r in local if r.get("anchor")]
        if inference:
            stats[method]=dict(input_views=inference[0]["input_views"],inference_runs=len(inference),
                target_frames=len(local),inference_median_s=float(np.median([v["seconds"] for v in inference])),
                peak_allocated_gib=max(v["peak_allocated_gib"] for v in inference),
                peak_reserved_gib=max(v["peak_reserved_gib"] for v in inference),
                K64_median_s=float(np.median([x["seconds"] for x in images])) if images else None,
                A_color_median_s=float(np.median(anchors)) if anchors else None)
    return stats


def show(value,digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def text_pair(v):
    if v["median_db"] is None:
        return "—"
    return f"{v['median_db']:+.2f} ({v['positive']}/{v['negative']})"


def appearance_groups(arms, camera_fix):
    if not camera_fix:
        return [("",list(arms))]
    return [("原样输出",[a for a in arms if not a.endswith(" · anchored")]),
            ("逐帧颜色优化 1,000 步，非纯前馈",[a for a in arms if a.endswith(" · anchored")])]


def write_table(file,result):
    camera_fix=result.get("camera_qualification")
    title="# 前馈高斯与 Route 3 的光学对比" + (" · 相机对位修正" if camera_fix else "")
    out=[title,"","## 怎么读","",
         "每个前馈方法使用发布权重和相同 K64／F2 渲染。P 从各方法自己的渲染深度在共享主体区域取中位数。"
         "G 使用真值主体距离。native 为方法尺度，GT 依同一批有效像素深度中位数之比做逐帧全局缩放。"
         "as-is 保留原颜色，anchored 用输入 RGB 对高斯颜色逐帧优化 1,000 步。末两列的比较项顺序均为近焦／远焦／边界／全图。",
         "数字格式为合并 PSNR（dB）／patch LPIPS。配对使用相同场景、案例和评分支持，括号为正场景数／负场景数。"
         "仅可见层按模型原生前层划分。没有原生层标记的方法同时提供全云无 F2 的零光圈读数。"
         "前馈方法零光圈按目标帧计，Route 3 归档沿用 P 对焦案例计数。横线表示该项暂无同口径产物。"
         "Route 3 行复用四臂和 E0 第四版归档，归档只有 f/1.4 的目标区及零光圈可直接并列。",
         ""]
    if camera_fix:
        out.extend(["AnySplat、Flash3D 和 InfiniSplat v2 自估位姿档使用各自预测的目标相机，内参换算到 512×512。"
                    "F2 保持原目标像素网格，G 对焦与评分掩码沿用真值，P 从各方法深度求取。"
                    "GT 尺度时，高斯位置、尺度和相机平移同比缩放。SHARP、给定位姿的 InfiniSplat 和 Route 3 各行来自原归档。",
                    "", "## 零光圈资格检查", "",
                    "| 方法 | 场景 | 修正前 dB | 修正后 dB |", "|---|---|---:|---:|"])
        for row in camera_fix["cases"]:
            out.append(f"| {row['method']} | {row['scene'].split('-')[1]} | {show(row['before']['psnr'])} | {show(row['after']['psnr'])} |")
        out.append("")
        for panel in camera_fix["panels"]:
            out.append(f"- 全云、无 F2 的输入对照 [{Path(panel).stem}]({panel})")
        flash_archive=camera_fix.get("original_development_zero",{}).get("Flash3D",{})
        if flash_archive:
            value=show(flash_archive["visible"]["psnr"])
            out.extend(["",f"Flash3D 原记录的 {value} dB 属于仅可见层。三张资格图的原相机行已按全云、无 F2 重新计算。"])
        out.append("")
    alignment=result["diagnostics"].get("anysplat_center_alignment",{})
    if alignment:
        out.extend([f"AnySplat 的 {alignment['collinear_scenes']} 个共线轨迹用相机朝向确定绕轨迹轴的旋转。"
                    "尺度和平移仍由 13 帧的相机中心拟合。",
                    ""])
    camera=result["diagnostics"].get("flash3d_camera",[])
    if camera:
        out.extend(["Flash3D 正式评价使用真值目标内参。下表是相同高斯换内参时，三个 f030 核查格的全云无 F2 零光圈 PSNR。",
                    "", "| 开发场景 | UniDepth 内参 dB | 真值内参 dB |", "|---|---:|---:|"])
        for row in camera:
            out.append(f"| {row['scene'].split('-')[1]} | {show(row['native_camera']['raw_zero_psnr'])} | "
                       f"{show(row['required_GT_camera']['raw_zero_psnr'])} |")
        out.append("")
    names={"development":"开发集","thin_structure":"细结构子集","legacy":"原三场"}
    for scope,report in result["summary"].items():
        out.extend([f"## {names[scope]}",""])
        for condition,arms in report["tables"].items():
            for title_suffix,group in appearance_groups(arms,camera_fix):
                heading=f"### f/{condition}"+(f" · {title_suffix}" if title_suffix else "")
                out.extend([heading,"",
                    "| 方法／尺度／颜色 | 近焦 | 远焦 | 边界 2 px | 全图 | 对 v2@4k | 对 SHARP 锚定 |",
                    "|---|---|---|---|---|---|---|"])
                for arm in group:
                    metrics=arms[arm]
                    vals=[f"{show(metrics[k]['psnr'])}／{show(metrics[k]['patch_lpips'],3)}" for k in REGIONS]
                    comparisons=["／".join(text_pair(metrics[k]["paired"][b]) for k in REGIONS) for b in PAIRS]
                    out.append("| "+" | ".join([arm,*vals,*comparisons])+" |")
                out.append("")
        for title_suffix,arms in appearance_groups(report["zero"],camera_fix):
            heading="### 零光圈"+(f" · {title_suffix}" if title_suffix else "")
            out.extend([heading,"","| 方法／尺度／颜色 | 仅可见层 PSNR（数目） | 全云无 F2 PSNR（数目） | 完整 PSNR（数目） |",
                        "|---|---|---|---|"])
            for arm in arms:
                group=report["zero"][arm]
                values=[f"{show(group[k]['psnr'])} ({group[k]['cases']})" for k in ("visible","native_unfilled","combined")]
                out.append("| "+" | ".join((arm,*values))+" |")
            out.append("")
    out.extend(["## RTX 5090 耗时与显存","","| 方法 | 输入张数 | 推理次数／输出帧 | 推理中位 s | 推理峰值显存 GiB（分配／预留） | K64 每案例 s | A-color 每帧 s |",
                "|---|---:|---:|---:|---:|---:|---:|"])
    for method,d in result["resources"].items():
        fields=(method,str(d["input_views"]),f"{d['inference_runs']}／{d['target_frames']}",show(d["inference_median_s"]),
                f"{show(d['peak_allocated_gib'])}／{show(d['peak_reserved_gib'])}",show(d["K64_median_s"]),show(d["A_color_median_s"]))
        out.append("| "+" | ".join(fields)+" |")
    out.extend(["", "## 归档参照 · 11 月 24 日阶段 3 的 A", "",
                "A 使用校准过的 SHARP、既有颜色锚定和 F2。该表保留原运行的 P 对焦和评分口径。",
                "", "| 归档组 | 近焦 | 远焦 | 边界 2 px | 全图 |", "|---|---|---|---|---|"])
    for section,group in result["archived_stage3_A"].items():
        values=[f"{show(group[k]['psnr'])}／{show(group[k].get('patch_lpips'),3)}" for k in REGIONS]
        out.append("| "+" | ".join([section,*values])+" |")
    out.extend(["","## 对照图",""])
    for item in result["panels"]:
        out.append(f"- {item['note']} [{item['name']}]({item['path']})")
    out.extend(["","## 跳过和待补",""])
    for k,e in result["methods"].items():
        out.append(f"- {k} · {e['status']}。{e.get('detail','')}")
    out.extend(["","逐场逐案例的错误和原因见 [跳过明细](skips.json)。"])
    file.write_text("\n".join(out)+"\n")


def image_scalar(data, maximum, cmap):
    return gallery.scalar_image(np.nan_to_num(data.astype(np.float32)),maximum,cmap)


def draw_grid(filename,title,captions,images):
    tile,gap,top=215,8,72
    w=(tile+gap)*len(captions)+gap
    h=top+len(images)*(tile+23)
    panel=Image.new("RGB",(w,h),(19,24,32))
    pen=ImageDraw.Draw(panel)
    pen.text((8,7),title,font=gallery.font(23),fill="white")
    for index,name in enumerate(captions):
        pen.text((8+index*(tile+gap),44),name,font=gallery.font(15),fill="#dde7f0")
    for j,(description,pictures) in enumerate(images):
        y=top+j*(tile+23)
        for i,image in enumerate(pictures):
            x=8+i*(tile+gap)
            pen.text((x,y),description,font=gallery.font(12),fill="#d7e2ee")
            if image is None:
                pen.text((x+98,y+95),"—",font=gallery.font(15),fill="#d7b9a9")
            else:
                panel.paste(image.resize((tile,tile),Image.Resampling.BOX),(x,y+20))
    filename.parent.mkdir(parents=True,exist_ok=True)
    panel.save(filename)


def data(path):
    if not path.is_file():
        return {}
    with np.load(path) as arrays:
        return {k:arrays[k].astype(np.float32) for k in arrays.files}


def panels(output,*,native_camera=False):
    produced=[]
    variants=("as-is","native","P")
    captions=("Cycles 真值","v2@4k＋Query",*METHODS)
    evidence={
      "002":"看弯钩远焦的轮廓位置和背景色。此场是细结构外观补例，数据标签为曲面自遮挡。",
      "003":"看竖杆宽度和位置。给定位姿的 InfiniSplat 与 SHARP 保住了杆位，AnySplat 的方块和部分竖杆发生偏移。",
      "004":"看墙上的细线与方块遮挡边界。自估位姿的 InfiniSplat 在方块周围留下明显误差。",
      "005":"看远焦橙色构件附近的栏杆。SHARP 原色保留了清晰的竖杆，Cycles 与 v2@4k 的杆更虚。",
      "008":"看深色物体下方的小部件与画面的侧墙。AnySplat 的构图发生偏移，Flash3D 的前景在统一目标内参下被放大。"}
    if native_camera:
        evidence.update({"003":"看杆位对齐后仍可见的杆宽和网格纹理误差。",
                         "004":"看方块和细线之间的间隙，以及近远焦下的边缘误差。",
                         "005":"看远焦橙色构件附近，同框内栏杆的散焦宽度。",
                         "008":"看深色物体、小部件和墙地交界，比较对位修正后各方法的虚化。"})
    roster=load(output/"inventory.json")
    for scene in (r["name"] for r in roster if r["cohort"]=="development"):
        short=scene.split("-")[1]
        for frame in PANEL_SCENES.get(short,()):
            paths={m:output/"evaluation"/m/scene/f"f{frame:03d}"/"panels.npz" for m in METHODS}
            predictions={m:data(p) for m,p in paths.items()}
            archived=data(E_QUERY/"C"/"frames"/scene/f"f{frame:03d}.npz")
            visual=data(output/"our-panel-cache"/scene/f"f{frame:03d}.npz")
            ref=next((p for p in predictions.values() if "ground_depth" in p),None)
            if ref is None:
                continue
            view=[]
            for idx,n in ((0,"近焦"),(1,"远焦")):
                if f"truth/{idx}" not in ref:
                    continue
                truth=ref[f"truth/{idx}"]
                render=visual.get(f"query/{idx}",archived.get("P/Query") if idx==1 else None)
                images=[truth,render,*[p.get("/".join((*variants,str(idx)))) for p in predictions.values()]]
                region=ref.get(f"mask/{idx}/"+("near_in_focus" if idx==0 else "far_recoverable"))
                region=(region>0) if region is not None else np.ones(truth.shape[:2],bool)
                base=next((x for x in images[2:] if x is not None),truth)
                box=gallery.largest_error_crop(base,truth,region)
                view.extend([(n,[gallery.rgb_image(x) if x is not None else None for x in images]),
                  (n+" · 同框放大",[gallery.rgb_image(x).crop(box) if x is not None else None for x in images]),
                  (n+" · |预测−真值| 0–0.25",[image_scalar(abs(x-truth).mean(-1),.25,cv2.COLORMAP_INFERNO)
                      if x is not None else None for x in images])])
            z=ref["ground_depth"]
            max_depth=float(np.percentile(z[np.isfinite(z)&(z>0)],99))
            depths=[z,visual.get("depth"),*[p.get("as-is/native/depth") for p in predictions.values()]]
            view.append(("渲染轴向深度（原生单位）",[image_scalar(d,max_depth,cv2.COLORMAP_VIRIDIS) if d is not None else None for d in depths]))
            path=output/"panels"/f"dev{short}-f{frame:03d}.png"
            draw_grid(path,f"dev{short} f{frame:03d} · P · f/1.4 · 原生尺度、原样颜色",captions,view)
            produced.append(dict(name=f"dev{short} f{frame:03d}",path=str(path.relative_to(output)),note=evidence[short]))
            if short=="003" and frame==30:
                pin=ref["input"]
                ours=[gallery.rgb_image(visual[k]).crop(box) if k in visual else None
                      for k in ("zero_combined","zero_visible")]
                cropped_input=gallery.rgb_image(pin).crop(box)
                zero=[("完整零光圈",[cropped_input,ours[0],*[
                    gallery.rgb_image(p["as-is/native/zero_combined"]).crop(box) if "as-is/native/zero_combined" in p else None
                    for p in predictions.values()]]),
                    ("仅可见层",[cropped_input,ours[1],*[
                        gallery.rgb_image(p["as-is/native/zero_visible"]).crop(box) if "as-is/native/zero_visible" in p else None
                        for p in predictions.values()]]),
                    ("全云无 F2",[cropped_input,None,*[
                        gallery.rgb_image(p["as-is/native/zero_native_unfilled"]).crop(box)
                        if "as-is/native/zero_native_unfilled" in p else None for p in predictions.values()]])]
                pin_path=output/"panels"/"zero-aperture-dev003.png"
                draw_grid(pin_path,"dev003 f030 · 输入与零光圈同框对照",("输入 RGB",*captions[1:]),zero)
                produced.append(dict(name="零光圈还原",path=str(pin_path.relative_to(output)),
                                     note="看输入杆纹是否保留，以及前层与完整合成的差别。"))
    return produced


def run(output,register,*,record=None,camera_qualification=None):
    reports=native_methods(output)
    rows=[dict(v,cohort=r["cohort"],method=r["method"],scene=r["scene"],frame=r["frame"])
          for r in reports.values() for v in r["rows"]]
    rows+=list(archived_methods())
    failures=[dict(x,scene=r["scene"],frame=r["frame"],method=r["method"]) for r in reports.values() for x in r["skips"]]
    provenance=load(output/"methods.json") if (output/"methods.json").is_file() else {}
    methods={}
    for m in METHODS:
        count=sum(1 for (name,_,_),r in reports.items() if name==m and any("seconds" in v for v in r["rows"]))
        supplied=provenance.get(m,{})
        status=("complete" if count==54 else "partial" if count else "pending")
        methods[m]=dict(dict(status=status,target_frames=54,measured_frames=count),**supplied)
    historic=load(ROOT/"03_实验记录/records/route3-v2data-stage3-2026-11-24-baselines.json")
    old_a={group:{region:entry["A"][region]["combined"] for region in REGIONS}
           for group,entry in historic["summaries"].items()}
    old_a.update({f"原三场 {key}":d["A"] for key,d in historic["legacy"]["pooled"].items() if "A" in d})
    alignment={r["scene"]:r.get("inference",{}).get("collinear_center_roll_from_camera_rotations")
               for r in reports.values() if r["method"]=="AnySplat"}
    diagnostic={}
    if any(value is not None for value in alignment.values()):
        diagnostic["anysplat_center_alignment"]=dict(collinear_scenes=sum(v is True for v in alignment.values()),
          threshold_second_to_first_singular_value=1e-4,per_scene=alignment)
    camera_check=output/"flash3d-camera-check.json"
    if camera_check.is_file():
        diagnostic["flash3d_camera"]=load(camera_check)
    result=dict(recorded_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        methods=methods,scope=dict(development=15,legacy=3,test=0,target_frames=[1,30,60],
        f_numbers=[1.4,2.],input_views=13,protocol="P2",pupil_samples=64,resolution_px=512,
        zero_visible="native explicit first layer"),
        evaluation=dict(pinhole_depth="alpha-weighted expected axial depth",min_alpha_for_depth=.1,
        gt_scale="ratio of GT and rendered medians over common valid visible pixels",
        color_anchor_updates=1000,psnr="pooled SSE / (3 * pixels)",patch_lpips_size_px=64,
        timing="CUDA-synchronized measured online on the shared RTX 5090",
        focus=dict(P="median predicted depth on the common nominal subject",G="median GT depth on that subject")),
        summary=summarize(rows),resources=resources(reports),failed_case_rows=len(failures),archived_stage3_A=old_a,
        diagnostics=diagnostic,
        panels=panels(output,native_camera=camera_qualification is not None),archive_sources=dict(OVG_V0="cd762ed",E_query="3e135e5",E_v4="374ddc5 and 8652906",
        A_color="archived stage 3 A (2026-11-24) remains available in its original record"))
    if camera_qualification:
        result["camera_qualification"]=camera_qualification
        result["evaluation"]["camera_protocol"]="native predicted target poses/intrinsics for the three corrected methods; common original F2, scoring masks, and P/G protocol"
        result["archive_sources"]["original_baseline"]="142ae84"
    save_json(output/"skips.json",failures)
    save_json(output/"summary.json",result)
    write_table(output/"汇总.md",result)
    if register:
        save_json(record or ROOT/"03_实验记录/records/route3-v2data-ffgs-baselines-2026-11-30.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--register",action="store_true")
    args=parser.parse_args()
    run(args.output,args.register)
