"""Pool the fixed-geometry attribution and preserve localized evidence."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from PIL import Image

from route3_v2data_B_inputs import library_unit_paths
from route3_v2data_bokehme_attribution import (
    BASELINE, FOUR, MAIN, OUT, RECORD, REGIONS, accumulate, breakdown, cached_case, difference_image,
    label_regions, map_sse, reference_labels, write_breakdown,
)
from route3_v2data_bokeh_dev15 import packets, read, write
from route3_v2data_ffgs_report import contrast, draw_grid, image_scalar, pool, text_pair
import route3_v2data_stage1_visualize as gallery
from src.c1_bokehme import region_sse


IDEAL = ("GT_BokehMe","GT_F2","GT_peeled","GT_Query")
EDGE = ("edge_a","edge_b","edge_c","edge_d")
MATCHED = (*MAIN,"bokeh_aligned","bokeh_native_512",*EDGE)
BRIGHTNESS = .02


def n(x,digits=2):
    return "—" if x is None else f"{x:.{digits}f}"


def rgb_luma(a):
    return a @ np.array([.2126,.7152,.0722],dtype=np.float32)


def brightness(images,truth,baseline,mask):
    if baseline not in images:
        return {}
    ref=rgb_luma(truth)
    bright=mask&(rgb_luma(images[baseline])-ref>BRIGHTNESS)
    result={}
    for arm in EDGE:
        if arm not in images:
            continue
        remains=mask&(rgb_luma(images[arm])-ref>BRIGHTNESS)
        lost=bright&~remains
        gained=remains&~bright
        result[arm]=dict(baseline_bright=int(bright.sum()),removed=int(lost.sum()),introduced=int(gained.sum()),
                         remaining=int((bright&remains).sum()))
    return result


def edge_panel(output,scene,key,images,truth,region):
    slug="dev"+scene.split("-")[1]
    crop=gallery.largest_error_crop(images["F2"],truth,region)
    targets=[k for k in EDGE if k in images]
    focus=["Cycles","F2",*targets]
    values=[truth,images["F2"],*[images[k] for k in targets]]
    error=map_sse(images,truth)
    frames=[gallery.rgb_image(a).crop(crop) for a in values]
    diff=[image_scalar(np.abs(a-truth).mean(-1),.25,cv2.COLORMAP_INFERNO).crop(crop) for a in values]
    changes=[None,None,*[difference_image(error[k]-error["F2"],.06).crop(crop) for k in targets]]
    dest=output/"edge-panels"/f"{slug}-{key}.png"
    draw_grid(dest,f"{slug} · 固定 v2@4k 深度与 P 焦距",focus,[
        ("局部",frames),("显示 RGB 误差 0–.25",diff),("相对 F2 的 SSE 差",changes)
    ])
    with Image.open(dest) as check:
        check.verify()
    return str(dest.relative_to(output))


def collect_rows(output):
    units={u.name:u for u in library_unit_paths("dev")}
    rows,failures,panels=[],[],[]
    for scene,frame,_,meta in packets(BASELINE):
        unit=units[scene]
        file=output/"frames"/scene/f"f{frame:03d}.json"
        if not file.is_file():
            failures.append(dict(scene=scene,frame=frame,reason="No render frame report"))
            continue
        info=read(file)
        failures.extend(dict(scene=scene,frame=frame,**x) for x in info["skips"])
        ref=reference_labels(unit,frame)
        by_id={c["id"]:c for c in meta["cases"]}
        corrected=output/"area-frames"/scene/f"f{frame:03d}.json"
        area=read(corrected) if corrected.is_file() else None
        with np.load(file.with_suffix(".npz")) as a:
            for row in info["rows"]:
                key=row["case"]
                try:
                    truth,masks=cached_case(scene,frame,key)
                    case=by_id[key]
                    group=REGIONS[row["focus_index"]]
                    images={label:a[f"{key}/{label}"] for label in row["available"]}
                    if area is not None:
                        with np.load(corrected.with_suffix(".npz")) as corrected_rgb:
                            images["edge_a"]=corrected_rgb[key] if key in corrected_rgb else images["F2"]
                        row["area"]=area["area"]
                        row["zero"]["edge_a"]=area["zero"]["edge_a"]
                    elif (output/"area-render.json").is_file():
                        images.pop("edge_a",None)
                        row["zero"].pop("edge_a",None)
                    row["available"]=list(images)
                    metrics={label:{k:region_sse(value,truth,mask) for k,mask in masks.items()}
                             for label,value in images.items()}
                    if any(m["pixels"]!=int(masks[k].sum()) for a in metrics.values() for k,m in a.items()):
                        raise ValueError("Scoring support differs from the frozen case mask")
                    matched={arm:value for arm,value in images.items() if arm in MATCHED}
                    partitions,cross=label_regions(unit,frame,case,ref)
                    # The sweep pools only cases where all three baseline participants exist.
                    if set(MAIN)<=matched.keys():
                        baseline={k:matched[k] for k in MAIN}
                        full=breakdown(baseline,truth,partitions,cross,masks["full_image"])
                        target=breakdown(baseline,truth,partitions,cross,masks[group])
                    else:
                        full,target={},{}
                    replacements={}
                    edge_full={}
                    edge_target={}
                    if "F2" in matched:
                        for arm in EDGE:
                            if arm in matched:
                                pair={"F2":matched["F2"],arm:matched[arm]}
                                edge_full[arm]=breakdown(pair,truth,partitions,cross,masks["full_image"])
                                edge_target[arm]=breakdown(pair,truth,partitions,cross,masks[group])
                        replacements=brightness(matched,truth,"F2",
                            (partitions["inside_0_3"]|partitions["outside_0_3"]))
                    rows.append(dict(scene=scene,frame=frame,**row,metrics=metrics,full=full,target=target,
                                     edge_full=edge_full,edge_target=edge_target,brightness=replacements))
                    if frame==30 and key=="f030-focus1-N1.4" and scene.split("-")[1] in FOUR and "F2" in images:
                        panels.append(edge_panel(output,scene,key,images,truth,masks[group]))
                except (ValueError,KeyError,OSError,RuntimeError) as error:
                    failures.append(dict(scene=scene,frame=frame,case=key,reason=str(error)))
        print("ATTRIBUTION_SCORE",scene,frame,"total",len(rows),flush=True)
    return rows,failures,panels


def quantitative_tables(rows):
    output={}
    groups={(stop,focus):[r for r in rows if r["fstop"]==stop and r["focus_index"]==focus]
            for stop in (1.4,2.) for focus in (0,1)}
    for (stop,focus),part in groups.items():
        key=f"{stop:g}/{'near' if focus==0 else 'far'}"
        # Both GT focus columns point to the same original rendering.
        all_methods={m for row in part for m in row["metrics"]}
        metrics={}
        for method in sorted(all_methods):
            metrics[method]={}
            comparison="GT_F2" if method.startswith("GT_") else "F2"
            for region in (REGIONS[focus],*REGIONS[2:]):
                def lookup(name):
                    return {(r["scene"],r["case"]):r["metrics"][name][region] for r in part
                            if name in r["metrics"] and region in r["metrics"][name]}
                mine,other=lookup(method),lookup(comparison)
                matching=[k for k in mine.keys()&other.keys() if mine[k]["pixels"]==other[k]["pixels"] and mine[k]["pixels"]]
                left,right=(pool(data[k] for k in matching)["psnr"] for data in (mine,other))
                metrics[method][region]=dict(**pool(mine.values()),paired=contrast(mine,other),
                    pooled_delta=(left-right) if left is not None and right is not None else None)
        edges={}
        for arm in EDGE:
            joined={}
            for field in ("edge_full","edge_target"):
                active=[dict(region=r[field][arm]) for r in part if arm in r[field]]
                pooled=accumulate(active,"region")
                # Net SSE is additive and is reported on the exact common support.
                counts=defaultdict(lambda:dict(sse_reference=0.,sse_replaced=0.))
                for r in active:
                    for region,value in r["region"].items():
                        counts[region]["sse_reference"]+=value["sse"]["F2"]
                        counts[region]["sse_replaced"]+=value["sse"][arm]
                joined[field]={region:dict(pixels=value["pixels"],psnr=value["psnr"],
                    **counts[region],sse_delta=counts[region]["sse_replaced"]-counts[region]["sse_reference"])
                    for region,value in pooled.items()}
            if any(joined.values()):
                edges[arm]=joined
        output[key]=dict(cases=len(part),metrics=metrics,
            decomposition=dict(full=accumulate(part,"full"),target=accumulate(part,"target")),edge_replacements=edges)
    return output


def zero_values(rows):
    totals={}
    for arm in ("F2",*EDGE):
        exact={}
        reference={}
        for row in rows:
            if arm in row["zero"]:
                key=(row["scene"],row["frame"])
                exact[key]=row["zero"][arm]
                reference[key]=row["zero"]["F2"]
        if not exact:
            continue
        current,base=pool(exact.values()),pool(reference.values())
        totals[arm]=dict(current=current,reference=base,delta_db=current["psnr"]-base["psnr"],frames=len(exact),
            case_drop_below_0p01=sum(v["psnr"]<reference[k]["psnr"]-.01 for k,v in exact.items()))
    return totals


def write_table(lines,title,values,focus,methods):
    region_keys=(REGIONS[focus],*REGIONS[2:])
    lines.extend(["",f"### {title}","", "| 方法 | 焦点区 PSNR | 边界 ±2 px | 全图 | 相对 F2 配对焦点／边界／全图 |",
                  "|---|---:|---:|---:|---|"])
    for arm in methods:
        if arm not in values:
            continue
        v=values[arm]
        delta="／".join(text_pair(v[k]["paired"]) for k in region_keys)
        lines.append("| "+" | ".join([arm,*[n(v[k]["psnr"]) for k in region_keys],delta])+" |")


def report(output):
    rows,failures,edge_panels=collect_rows(output)
    results=quantitative_tables(rows)
    zeros=zero_values(rows)
    qual=read(output/"cards/qualification.json")
    ratio=read(output/"camera-ratios.json")["percent_excess_min_median_max"]
    totals=defaultdict(Counter)
    for row in rows:
        for arm,values in row["brightness"].items():
            totals["near" if row["focus_index"]==0 else "far",arm].update(values)
    bright={k:{arm:dict(totals[k,arm]) for arm in EDGE if (k,arm) in totals} for k in ("near","far")}
    archive=read(output/"archived-four.json")
    counts=dict(Counter(arm for r in rows for arm in r["available"]))
    supported_frames={(r["scene"],r["frame"]):r["area"] for r in rows}
    area_support={k:int(sum(x.get(k,0) for x in supported_frames.values())) for k in
        ("pixels","good_gt_mixture_pixels","contour_mixture_pixels","different_ordered_v2_sides")}
    area_support["nonempty_frames"]=sum(x["pixels"]>0 for x in supported_frames.values())
    result=dict(at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        protocol=dict(development_scenes=15,frames=[1,30,60],stops=[1.4,2.],test=0,
            domain="Three mutually exclusive contour-distance partitions. Gap and hidden-background labels overlap.",
            hidden="Stage 3 same-frame peeled depth and RGB, same placement; Query uses adopted checkpoint and observed source memory.",
            ideal_focus="Identical P/G, one render, same GT center axial depth and one measured RGB.",
            report="Near/far are separated, including for full-image and boundary aggregation.",
            area="Zero-preserving differential area transport. Both GT component colors receive the same pinhole residual. "
                 "Two signed terms cancel at pinhole and use neighboring v2@4k side depths.",
            bright_threshold_display=BRIGHTNESS,
            background="Replace only the F2 lookup colors with valid GT peeled colors on hidden pixels; preserve F2 depth and A-color."
        ), aperture_ratio_percent=ratio, cards=qual, render=read(output/"render.json"),
        archive=dict(full=archive["full"],target=archive["target"],panels=archive["panels"],failures=archive["failures"]),
        coverage=counts,tables=results,zero_aperture=zeros,bright_edges=bright,edge_panels=edge_panels,
        skipped_cases=len(failures), area_support=area_support,
        area_correction=read(output/"area-render.json") if (output/"area-render.json").is_file() else None,
        reuse=dict(f2_from_archive=sum(r["F2_source"].startswith("E-Query") for r in rows),query_cached=counts.get("Query",0)))
    write(output/"cases.json",dict(rows=rows,failures=failures))
    lines=["# BokehMe 同深度归因","","## 怎么读","",
        "理想深度的四行共用真值中心轴向深度、观测 RGB 和主体焦距。P/G 共用一张图。"
        "GT_peeled 用同帧剥离深度和颜色，GT_Query 用实际 20k Query，分别减 GT_F2 可读出隐藏信息增量。",
        "同深度拆解以 v2@4k 的同一 P 焦距计算。近焦与远焦皆分开。合并 PSNR 使用 SSE/(3×像素数)，括号是配对改善／下降场景数。",
        "边缘真值替换单独量相对 F2 的 SSE 与零光圈。其中 (a) 以面积权重传输两种 GT 颜色的差，保留原 RGB 的针孔面积和，"
        "前后输运深度取 v2@4k 邻近纯表面。亮边定义为轮廓 ±3 px 内亮度比 Cycles 高 0.02。"
        "只有 (a) 去掉同位置亮边且零光圈无下降才支持提前模块三。",
        "", "## 散焦标定", "", "| 卡片 | 案例 | Cycles 10–90 px | Route3 | BokehMe | BokehMe 原生 512 |",
        "|---|---|---:|---:|---:|---:|"]
    for row in qual["rows"]:
        cells=[n(row["measures"].get(k,{}).get("width_px"),3) for k in ("Cycles","Route3","BokehMe","BokehMe_native512")]
        lines.append("| "+" | ".join([row["card"],row["case"],*cells])+" |")
    lines.extend(["",f"对齐方向为 `{qual['projection_alignment']}`，只在一侧改薄透镜因子。"
        "逐案例的米制焦距和半径对照存于 [camera-ratios.json](camera-ratios.json)。",
        "", "## 同一真值深度"])
    for label,table in results.items():
        focus=int(label.endswith("far"))
        opts=[*IDEAL,*sorted(a for a in table["metrics"] if a.startswith("GT_") and a not in IDEAL)]
        write_table(lines,label,table["metrics"],focus,opts)
    lines.extend(["","## v2@4k 同深度与边缘替换"])
    for label,table in results.items():
        focus=int(label.endswith("far"))
        write_table(lines,label,table["metrics"],focus,MATCHED)
        write_breakdown(lines,label+" 轮廓分区，全图",table["decomposition"]["full"])
        write_breakdown(lines,label+" 轮廓分区，焦点区",table["decomposition"]["target"])
        lines.extend(["","| 方案 | 轮廓分区／交叉标签 | 像素 | 焦点区 SSE 变动 | 全图 SSE 变动 |",
                      "|---|---|---:|---:|---:|"])
        for arm,both in table["edge_replacements"].items():
            for region,metric in both["edge_target"].items():
                wide=both["edge_full"][region]
                lines.append(f"| {arm} | {region} | {metric['pixels']:,} | {metric['sse_delta']:+.3f} | {wide['sse_delta']:+.3f} |")
    lines.extend(["","## 零光圈与同位置亮边","",
                  f"(a) 使用与分层颜色配套的轴向亚像素面积标签，{area_support['nonempty_frames']} 帧共 {area_support['pixels']:,} 个混合像素。"
                  "前后分别选取邻近纯表面的 v2@4k 深度，并要求两者保持前后顺序。"
                  "初次归因读了只有 0/1 的中心前景标记，原 (a) 零支持结果只保留在原输出中。",
                  "", "| 方法 | 计分帧 | 零光圈 dB | 同支持 F2 dB | 差值 dB |",
                    "|---|---:|---:|---:|---:|"])
    for arm,v in zeros.items():
        lines.append(f"| {arm} | {v['frames']} | {n(v['current']['psnr'])} | {n(v['reference']['psnr'])} | {v['delta_db']:+.4f} |")
    for focus,arms in bright.items():
        for arm,v in arms.items():
            lines.append(f"\n{focus} 的 {arm} 移除 {v['removed']:,}/{v['baseline_bright']:,} 个原亮边像素，新增 {v['introduced']:,} 个。")
    lines.extend(["","## 对照图","","[四帧初表](四帧初表.md) 同框比较 F2、Query 和 BokehMe。", "",
                  *[f"- [{Path(p).stem}]({p})" for p in edge_panels],
                  "", "逐例 SSE、零光圈和失败原因见 [cases.json](cases.json)。"])
    (output/"汇总.md").write_text("\n".join(lines)+"\n")
    write(output/"summary.json",result)
    write(RECORD,result)
    print("ATTRIBUTION_COMPLETE",counts,len(failures),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    report(parser.parse_args().output)
