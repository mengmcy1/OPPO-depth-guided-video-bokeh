"""Render H1 evidence panels and aggregate scores without pooling different focus tasks."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import route3_v2data_prior_metrics as metrics
from route3_ovg_subpixel import save_json
from route3_v2data_B_inputs import cameras,formal_unit
from route3_v2data_da3_conditioning_report import (
    arrays, compact_floats, num, percent, scalar_crop, score_pool, slug, table,
)
from route3_v2data_e1_scale import OUT as SCALE_ARCHIVE
from route3_v2data_ffgs_report import draw_grid,image_scalar
from route3_v2data_hidden_h1 import ARMS,FOOTPRINT,OUT,PAIR,ROOT,SCENES,SEED,SOURCE_FRAMES,WEIGHT_THRESHOLD,W,q,read
from route3_v2data_hidden_h1_rays import MIXED_RULE, pixel_scores, repair_mixed_groups, summaries
from route3_v2data_stage1_visualize import largest_error_crop,rgb_image

RECORD=ROOT/"03_实验记录/records/route3-v2data-hidden-h1-2026-12-15.json"
METHODS=("H0","H1","H1-shuffle","H1-S2","oracle13","oracle14","wide")
REGION_NAMES={"near_in_focus":"近焦焦内","far_recoverable":"远焦可恢复区",
              "full_image":"全图","boundary_2px":"边界 ±2 px","textured":"非纯色主评分区","pure":"纯色主评分区"}
WINDOW_NAMES={"confirmed_inside":"确认窗口内可见","confirmed_outside_only":"确认仅窗口外可见","unknown":"来源范围未知"}
RAY_NAMES={"reveal_observed":"应露出且全 60 帧中可见","reveal_unobserved":"应露出且全 60 帧未观察",
           "should_block":"应被前景挡住","mixed_or_unknown":"混合／不确定","ordinary_background":"正常可见背景"}


def difference(a,b):
    return a-b if a is not None and b is not None else None


def condition_tables(records,read_rays=True):
    groups=defaultdict(list)
    for path,row in records:
        arm=path.parent.parent.name
        scene=path.parent.parent.parent.name
        group="near" if row["focus_index"]==0 else "far"
        groups[scene,arm,group].append((path,row))
    results=defaultdict(dict)
    for (scene,arm,kind),rows in groups.items():
        all_scores={a:{area:score_pool([r["scores"][a][area] for _,r in rows if a in r["scores"] and area in r["scores"][a]])
                       for area in REGION_NAMES} for a in METHODS}
        primary=rows[0][1]["region"]
        values={a:all_scores[a][primary]["psnr"] for a in METHODS}
        comparable_s2=[r for _,r in rows if "H1-S2" in r["scores"]]
        h0_s2=score_pool([r["scores"]["H0"][primary] for r in comparable_s2])["psnr"]
        match=all_scores["H1"][primary]["psnr"]
        texture={a:all_scores[a]["textured"]["psnr"] for a in ("H1","H1-shuffle")}
        wide_res=sum(r["wide_limit"][primary]["legal_residual_sse"] for _,r in rows)
        wide_h0=sum(r["wide_limit"][primary]["legal_H0_sse"] for _,r in rows)
        alpha=[];weight=[]
        if read_rays:
            for path,_ in rows:
                with np.load(path.parent/"images.npz") as image:
                    mask=image["mask/"+primary]
                with np.load(path.parent/"rays.npz") as data:
                    weight.append(data["w_H"][:,mask].copy().ravel())
                    alpha.append(data["alpha_H"][:,mask].copy().ravel())
        weights=q(np.concatenate(weight)) if weight else None
        result=dict(region=primary,scores=all_scores,available_stops=sorted({r["stop"] for _,r in rows}),
                    wide_minus_H0=difference(values["wide"],values["H0"]),
                    wide_minus_oracle14=difference(values["wide"],values["oracle14"]),
                    oracle14_minus_H1=difference(values["oracle14"],match),
                    H1_minus_shuffle=difference(match,values["H1-shuffle"]),
                    H1_minus_shuffle_textured=difference(texture["H1"],texture["H1-shuffle"]),
                    oracle14_minus_oracle13=difference(values["oracle14"],values["oracle13"]),
                    H1_S2_minus_paired_H0=difference(values["H1-S2"],h0_s2),
                    legal_residual_fraction=wide_res/wide_h0 if wide_h0 else None,
                    legal_pixels=sum(r["wide_limit"][primary]["legal_pixels"] for _,r in rows),
                    illegal_pixels=sum(r["wide_limit"][primary]["illegal_pixels"] for _,r in rows),
                    w_H=weights,alpha=q(np.concatenate(alpha)) if alpha else None,
                    contributing_fraction=float((np.concatenate(weight)>WEIGHT_THRESHOLD).mean()) if weight and weights["n"] else None)
        results[scene]["/".join((arm,kind))]=result
    return results


def prior_pose_evidence():
    d=read(ROOT/"03_实验记录/records/route3-v2data-pose-condition-2026-12-13.json")["step0"]["scenes"]
    return {s:v.get("reprojection",{}).get("E1",{}) for s,v in d.items() if slug(s) in SCENES}


def bokeh_evidence(records):
    result={}
    for p,r in records:
        arm=p.parent.parent.name
        scene=p.parent.parent.parent.name
        if arm not in ("E0","E1"):
            continue
        data=read(SCALE_ARCHIVE/"evaluate"/scene/"f030/report.json")["arms"].get("BokehMe@"+arm,{})
        matched=next((v for v in data.get("optical",[]) if v["case"]==r["case"] and v["mode"]=="P"),None)
        if matched is None:
            continue
        score=matched["scores"][r["region"]]
        if abs(matched["对焦距离"]-r["focus"])>2e-5 or score["pixels"]!=r["scores"]["H0"][r["region"]]["pixels"]:
            raise ValueError(f"BokehMe archived focus or mask mismatch {scene}/{arm}/{r['case']}")
        result[f"{slug(scene)}/{arm}/{r['case']}"]=dict(BokehMe=score["psnr"],
                 H0=r["scores"]["H0"][r["region"]]["psnr"],H1=r["scores"]["H1"][r["region"]]["psnr"])
    return result


def candidate_tables(names):
    result={}
    scale_prior=read(SCALE_ARCHIVE/"summary.json")["f2"]["frames"]
    for scene in names:
        n=OUT/"candidates"/scene
        rows={}
        for arm in ("E0","E1"):
            data=read(n/arm/"report.json")
            with np.load(n/arm/"points.npz") as point:
                rgb=point["fused/colors_linear"]
                related=[point[k] for k in point.files if k.endswith("/colors_linear") and not k.startswith("fused/")]
                data["fused_source_color_range"]=[float(rgb.min()),float(rgb.max())] if len(rgb) else None
                data["outside_unit_interval_fused_points"]=int(((rgb<0)|(rgb>1)).any(-1).sum())
                data["outside_unit_interval_single_source_points"]=sum(int(((r<0)|(r>1)).any(-1).sum()) for r in related)
            rows[arm]=data
        result[scene]=dict(arms=rows,F2=scale_prior[f"{scene}/f030"],
                           scale=read(OUT/"evaluate"/scene/"scale-reuse.json"),
                           scene=read(OUT/"evaluate"/scene/"scene.json"))
    return result


def zero_tables():
    data={}
    for path in sorted((OUT/"evaluate").glob("*/*/zero.json")):
        key=path.parent.parent.name
        arm=path.parent.name
        rows=read(path)
        data.setdefault(key,{})[arm]={k:dict(**v,threshold=(50 if k=="visible" else 60),
                    pass_threshold=v["psnr"] is not None and v["psnr"]>=(50 if k=="visible" else 60)) for k,v in rows.items()}
    return data


def image_masks(records):
    result={}
    selection={}
    for path,r in records:
        if r["stop"]!=1.4:
            continue
        scene=path.parent.parent.parent.name
        arm=path.parent.parent.name
        key=scene,r["focus_index"]
        if arm=="E1":
            with np.load(path.parent/"images.npz") as v:
                area=v["mask/"+r["region"]]|v["mask/boundary_2px"]
                selection[key]=largest_error_crop(v["H0"],v["truth"],area)
    for path,r in records:
        if r["stop"]!=1.4:
            continue
        scene=path.parent.parent.parent.name
        arm=path.parent.parent.name
        focus=r["focus_index"]
        tag=slug(scene)
        key=scene,focus
        k=tag,"near" if focus==0 else "far"
        folder=OUT/"panels"
        d=arrays(path.parent/"images.npz")
        box=selection.get(key) or largest_error_crop(d["H0"],d["truth"],d["mask/"+r["region"]])
        title=f"dev{tag} f030 · {arm} · {k[1]} P f/1.4"
        columns=("truth","H0","H1","H1-shuffle","H1-S2","oracle14")
        names=("Cycles","H0","H1","H1-shuffle","H1-S2","候选集上限")
        values=[d.get(a) for a in columns]
        p=folder/f"dev{tag}-{arm}-{k[1]}.png"
        draw_grid(p,title,names,[
            ("整图",[rgb_image(v) if v is not None else None for v in values]),
            ("共同放大",[rgb_image(scalar_crop(v,box)) if v is not None else None for v in values]),
            ("|RGB 误差| 0–0.25",[None]+[
                image_scalar(scalar_crop(abs(v-d["truth"]).mean(-1),box),.25,cv2.COLORMAP_MAGMA)
                if v is not None else None for v in values[1:]])])
        diagnostic=folder/f"dev{tag}-{arm}-{k[1]}-diagnostic.png"
        wide=abs(d["wide"]-d["truth"]).mean(-1)
        draw_grid(diagnostic,title,("H1 实际权重","H1 本层覆盖","可见层透射","宽上限残差"),[
            ("整图 0–0.25",[image_scalar(v,.25,cv2.COLORMAP_MAGMA) for v in
                            (d["weight_mean"],d["alpha_mean"],d["T_mean"],wide)]),
            ("共同放大 0–0.25",[image_scalar(scalar_crop(v,box),.25,cv2.COLORMAP_MAGMA) for v in
                                (d["weight_mean"],d["alpha_mean"],d["T_mean"],wide)])])
        result.setdefault(tag,{})[f"{arm}/{k[1]}"]=dict(path=str(p.relative_to(OUT)),
                   diagnostic_path=str(diagnostic.relative_to(OUT)),crop_xyxy=box,
                   S2_present="H1-S2" in d)
    return result


def source_panels(names):
    out=OUT/"panels"
    out.mkdir(parents=True,exist_ok=True)
    colors=plt.colormaps.get_cmap("tab20")(np.linspace(0,1,len(SOURCE_FRAMES)))[...,:3]
    result=defaultdict(dict)
    for scene in names:
        for arm in ("E0","E1"):
            with np.load(OUT/"candidates"/scene/arm/"points.npz") as data:
                fig,axs=plt.subplots(3,4,figsize=(11,8.5),layout="constrained")
                for i,(ax,frame) in enumerate(zip(axs.flat,SOURCE_FRAMES,strict=True)):
                    ids=data[f"{frame}/pixel"]
                    raster=np.zeros((W*W,3),np.float32)+.095
                    raster[ids]=colors[i]
                    ax.imshow(raster.reshape(W,W,3))
                    ax.set_title(f"f{frame:03d}  {len(ids):,} / {W*W:,}",fontsize=9)
                    ax.axis("off")
                fig.suptitle(f"dev{slug(scene)} {arm} · retained H1 target pixels before lens rendering")
                path=out/f"dev{slug(scene)}-{arm}-sources.png"
                fig.savefig(path,dpi=145)
                plt.close(fig)
            result[slug(scene)][arm]=str(path.relative_to(OUT))
    return result


def window_occlusion(path,meta):
    """Reclassify observed reveals by the 12-frame scope, preserving undecidable rays."""
    with np.load(path/"K16-groups.npz") as arrays_:
        types=arrays_["types"]
        window=arrays_["window"]
        supports={
            "reveal_observed":(types==1)&(window==1),
            "reveal_unobserved":(types==2)|((types==1)&(window==2)),
            "should_block":types==3,
            "mixed_or_unknown":(types==4)|((types==1)&(window==3)),
            "ordinary_background":types==5,
        }
        weight_data=(arrays_["alpha_H"],arrays_["w_H"]) if "w_H" in arrays_ else None
    with np.load(path/"images.npz") as im:
        truth=im["truth"]; images={a:im[a] for a in METHODS if a in im}
        principal="near_in_focus" if "focus0" in meta["case"] else "far_recoverable"
        main=im["mask/"+principal]
    return {k:dict(rays=int(m.sum()),pixel_scores=pixel_scores(images,truth,m.any(0)&main),
                   weight=summaries(*weight_data,m) if weight_data is not None else None)
            for k,m in supports.items()}


def collect(partial=False):
    records=[(p,read(p)) for p in sorted((OUT/"evaluate").glob("*/*/*/report.json"))]
    skipped=[read(p) for p in sorted((OUT/"evaluate").glob("*/skipped.json"))]
    if not partial and not records:
        raise ValueError("No completed H1 case")
    names=sorted({p.parent.parent.parent.name for p,_ in records})
    edges={}
    for p,row in records:
        name=p.parent.parent.parent.name
        if name not in edges:
            unit=formal_unit(name)
            k,_=cameras(unit)
            edges[name]=metrics.reference(unit,name,30,k)["edge2"]
        with np.load(PAIR/"optical-support"/name/"f030.npz") as reference, np.load(p.parent/"images.npz") as actual:
            if (not np.array_equal(actual["mask/"+row["region"]],reference[row["case"]+"/support"])
                    or not np.array_equal(actual["mask/boundary_2px"],edges[name])
                    or not actual["mask/full_image"].all()):
                raise ValueError(f"Saved scoring mask mismatch {name}/{row['case']}")
    validations=[r["H0_validation"] for _,r in records]
    images=[r for r in validations if "image_bitwise" in r]
    stats=dict(cases=len(records),exact_scoring_mask_cases=len(records),image_cases=len(images),bitwise=sum(r["image_bitwise"] for r in images),
               max_pixel_diff=max((r["max_pixel_diff"] for r in images),default=None),
               max_psnr_diff=max((d["abs_psnr_diff"] for r in validations for d in r["scores"].values()),default=None),
               max_sse_diff=max((d["abs_sse_diff"] for r in validations for d in r["scores"].values()),default=None))
    tables=condition_tables(records,not partial)
    cases={f"{p.parent.parent.parent.name}/{p.parent.parent.name}/{p.parent.name}":r for p,r in records}
    ray={}
    scene_refs={}
    for p,_ in records:
        if p.with_name("K16-audit.json").is_file():
            meta=read(p.with_name("K16-audit.json"))
            if not partial:
                if meta.get("mixed_rule")!=MIXED_RULE:
                    name=p.parent.parent.parent.name
                    if name not in scene_refs:
                        unit=formal_unit(name)
                        k,_=cameras(unit)
                        ref=metrics.reference(unit,name,30,k)
                        valid=ref["valid"]&np.isfinite(ref["gt"])&(ref["gt"]>0)
                        scene_refs[name]=(unit,ref,metrics.regions(name,unit,ref,valid))
                    meta=repair_mixed_groups(p.parent,*scene_refs[name],meta)
                meta["window_relative_occlusion"]=window_occlusion(p.parent,meta)
            ray[f"{p.parent.parent.parent.name}/{p.parent.parent.name}/{p.parent.name}"]=meta
    elapsed=[float(s.split()[-1]) for s in (OUT/"evaluate.log").read_text().splitlines() if s.startswith("H1_CASE ")]
    pilot=[float(s.split()[-1]) for s in (OUT/"pilot.log").read_text().splitlines() if s.startswith("H1_CASE ")]
    return dict(baseline=stats,groups=tables,cases=cases,K16=ray,scenes=candidate_tables(names),
                zero=zero_tables(),pose_archive=prior_pose_evidence(),BokehMe=bokeh_evidence(records),skipped=skipped,
                panels=image_masks(records) if not partial else {},
                source_panels=source_panels(names) if not partial else {},
                timing=dict(pilot_elapsed_seconds=max(pilot,default=None),elapsed_through_last_case=max(elapsed,default=None),
                            case_seconds=q([r["seconds"] for _,r in records]),
                            ray_export_gib=sum(p.with_name("rays.npz").stat().st_size for p,_ in records)/2**30))


def config():
    return dict(revision="3878625",archive_commits=["1f39d66","e0d24f3"],
      frame=30,scenes=list(SCENES),aperture_f_numbers=[1.4,2.0],focus_mode="P",expected_cases=42,
      conditions=dict(E0="provided target/source camera, frozen A",
                      E1="estimated DA3 poses in native gauge, sensor intrinsics, frozen A",
                      E1_M="reuses E1 selection and scales model Gaussian centres, standard deviations and P focus by fixed s_gt"),
      visible="1b 30k A EMA, d_full 18k EMA with native V0 subdivisions",
      hidden_footprint={k:FOOTPRINT[k] for k in ("sigma_pixels","subdivisions","opacity")},
      H1="12 source frames, observed linear RGB, source A depth/predicted tear, source tear endpoints dilated by one pixel. "
         "Target-camera axial depth > 1.03 z_visible, nearest per source and target cell; median depth and RGB of nearest 3% layer",
      H1_projection="After the per-source z-buffer, centre footprint on target cell. "
                    "Record forward cell rounding and reverse rounding residuals. Coplanar RGB disagreement is a proxy for alignment",
      source_frames=list(SOURCE_FRAMES),composite="V + T * [H + (1 - alpha_H) * F2]",
      display="Clamp per linear ray, sum in groups of four, divide by 64, then project to display sRGB",
      F2="registered v2 on sensor camera, original asset gauge. Render at each arm's actual lens and P focus",
      S2="Cached S2@0.90 rgb/keep and archived target-coordinate metric depth, passed through the same after-visible composite. "
         "Uses GT and wider witness range. No scale fit to E1/F2, no newly traced f/2 cache",
      shuffle=dict(seed=SEED,rule="permute fused RGB triplets only",pure="3×3 GT display RGB range ≤ 1/255 in every channel"),
      wide="Intersect target RGB with the interval from after-visible fill 0 and 1. Interpret residual fraction on legal H0 pixels",
      oracle13="one RGB image per pixel from H0 and 12 fully rendered sources",
      oracle14="oracle13 plus fully rendered fused H1. Independent pixel choices may be optimistic",
      K16="Replay label aperture offsets and physical focus in sensor camera for E0 and scaled E1-M. "
          "Mixed boundaries use valid subpixel front-mode alpha in (0,1). "
          "Native E1 uses pixel-level partitions only. f/2 uses K64 archived masks only",
      contribution_threshold=WEIGHT_THRESHOLD,
      tests="No additional tracing and no independent test scenes")


def case_rows(data):
    for key,r in data["cases"].items():
        scene,arm,_=key.split("/")
        for area in (r["region"],"boundary_2px","full_image"):
            base=r["scores"]["H0"][area]["psnr"]
            values=[]
            for a in METHODS:
                x=r["scores"].get(a,{}).get(area,{}).get("psnr")
                values.append(num(x,2) if a=="H0" else f"{num(x,2)} ({num(difference(x,base),2,True)})")
            yield (slug(scene),arm,f"{r['stop']:g}",r["focus_index"],REGION_NAMES[area],r["coverage"][area]["pixels"],*values)


def md_report(d,obs):
    out=["# 怎么读","",
      "每个组合固定 A 可见层、撕裂、焦距、物理光圈和 F2。H0 是原 F2。H1 把 12 个邻帧的观测背景按最近层规则融合，再用可见层剩余透射率合成。H1-shuffle 仅置换融合点的 RGB 三元组。H1-S2 使用缓存的真值辅助干净见证颜色及其目标相机深度，来源范围比 H1 大。它保留原始公制深度，原始 E1 与 S2 存在尺度混用，按诊断读数解释。",
      "",
      "13 张最优从 H0 和 12 张单来源成片中逐像素选一整组 RGB。候选集上限还可选融合 H1。逐像素选择会偏乐观，连续融合仍有超出该上限的空间。宽上限允许可见层后的颜色在 [0,1] 任取，仅在 F2 合法的像素上解释剩余误差比例。",
      "",
      "成片评分以显示色域 RGB 的总 SSE 除以 3 × 像素数计算合并 PSNR。括号内是同光圈、同焦点、同掩码下相对 H0 的 dB 差。近焦和远焦分别汇总，两档光圈的汇总值按像素合并。K16 的逐光线读数来自独立同焦重放，成片误差只按其对应像素分组。",
      "",
      "## 冻结条件和复现","",
      f"完成 {d['baseline']['cases']}／42 个组合。18 张现存归档中复现 {d['baseline']['image_cases']} 张，"
      f"逐元素一致 {d['baseline']['bitwise']} 张，最大 |RGB 差| {num(d['baseline']['max_pixel_diff'],8)}。"
      f"所有已评组合的最大 PSNR 差 {num(d['baseline']['max_psnr_diff'],8)} dB，"
      f"最大 SSE 差 {num(d['baseline']['max_sse_diff'],8)}。主评分掩码直接读取冻结的 optical-support，边界和全图复用同一评分入口。",
      "",
      "12 个来源是 f001、f006、f011、f016、f021、f026、f035、f040、f045、f050、f055、f060。每来源先去掉预测撕裂边及其 ±1 px 邻域，再投影到目标帧、用 1.03 深度门限筛选并按像素取最近点。"
      "同目标像素的最近 3% 深度层取深度和 RGB 中位。前向残差指投影位置到目标格中心的偏移，反向残差指取整后回投到来源格的偏移，两者均为像素单位。目标撕裂只用于分层。",
      "",
      "E1-M 复用 E1 的来源和筛选。缩放可见层及 H1 的中心、标准差和 P 焦距，保留 F2 原坐标。S2 使用归档目标传感器坐标与公制深度。所有背景均在 V 和 T 计算完成后合成。",
      ""]
    table(out,["场景","E1-M 倍率","筛选一致","F2 映射","F2 方式"],
          [(slug(s),num(v["scale"]["scale"]),v["scale"]["identical"],str(v["F2"]["v2_mapping"]),v["F2"]["policy"])
           for s,v in d["scenes"].items()])
    out.extend(["## 每场、每条件、每光圈与焦点的成片",""])
    table(out,["场景","条件","f/","焦点","区域","像素",*METHODS],case_rows(d))
    out.extend(["f/2 没有逐组合保存的 S2 见证缓存。H1-S2 的缺项以 N/A 表示，复用原 f/2 评分掩码。dev010 近焦沿用无有效主体的跳过规则。",
                "","同深度 BokehMe 沿用尺度收尾轮归档。下表仅列已归档的 E0、E1 同焦点主评分区。",
                ""])
    table(out,["组合","BokehMe@A","H0","H1"],
          [(k,num(v["BokehMe"]),num(v["H0"]),num(v["H1"])) for k,v in d["BokehMe"].items()])
    out.extend(["",
                "","## 上限差距、融合与对应","",
                "每场每条件按近焦、远焦分别合并。对应关系的区分力参考非纯色主评分区，纯色读数仍保留在明细中。",""])
    table(out,["场景","条件／焦点","宽 − H0","宽 − 候选14","候选14 − H1","H1 − shuffle","非纯色 H1 − shuffle",
               "候选14 − 候选13","w_H p50","w_H p90","有效 w_H 比例","S2 − 同案例 H0","宽上限残余 SSE 比例"],
          [(slug(s),key,num(v["wide_minus_H0"]),num(v["wide_minus_oracle14"]),num(v["oracle14_minus_H1"]),
            num(v["H1_minus_shuffle"]),num(v["H1_minus_shuffle_textured"]),num(v["oracle14_minus_oracle13"]),
            num((v["w_H"] or {}).get("p50")),num((v["w_H"] or {}).get("p90")),percent(v["contributing_fraction"]),
            num(v["H1_S2_minus_paired_H0"]),percent(v["legal_residual_fraction"]))
           for s,groups in d["groups"].items() for key,v in groups.items()])
    table(out,["组合","主评分区","F2 合法像素","F2 越界像素","宽上限剩余 SSE","合法 H0 SSE","合法剩余比例"],
          [(f"{slug(k.split('/')[0])}/{k.split('/',1)[1]}",REGION_NAMES[r["region"]],m["legal_pixels"],m["illegal_pixels"],
            num(m["legal_residual_sse"],5),num(m["legal_H0_sse"],5),percent(m["legal_residual_fraction"]))
           for k,r in d["cases"].items() if (m:=r["wide_limit"][r["region"]])])
    out.extend(["## 候选覆盖与实际贡献","",
      "投影候选覆盖按目标格计数。α_H 和 w_H 按 K64 子光线计数，包含零值。贡献比例使用 w_H > 0.001 的描述阈值，阈值用于统计。",""])
    table(out,["场景／条件／案例","评分区域","覆盖目标格／像素","α_H p50／p90","w_H p50／p90","w_H >0.001"],
          [(f"{slug(s.split('/')[0])}/{s.split('/',1)[1]}",REGION_NAMES.get(k,k),f"{p['projected_candidates']}/{p['pixels']}",
            f"{num(p['alpha']['p50'])}／{num(p['alpha']['p90'])}",f"{num(p['w_H']['p50'])}／{num(p['w_H']['p90'])}",
            percent(p["weight_active_fraction"])) for s,r in d["cases"].items() for k,p in r["coverage"].items()])
    table(out,["场景／条件","融合目标格","覆盖率","来源数 p50／p90","深度跨度 p90","颜色跨度 p90",
               "单源 RGB 超 [0,1] 点","融合 RGB 超 [0,1] 点","E1 局部两邻帧归档重投影 p50／p90"],
          [(f"{slug(s)}/{arm}",v["points"],percent(v["candidate_coverage"]),
            f"{num(v['n_sources']['p50'])}／{num(v['n_sources']['p90'])}",num(v["depth_span"]["p90"]),num(v["color_span"]["p90"]),
            v["outside_unit_interval_single_source_points"],v["outside_unit_interval_fused_points"],
            "／".join(num(d["pose_archive"].get(s,{}).get("local2/all",{}).get(x)) for x in ("p50","p90")) if arm=="E1" else "—")
            for s,p in d["scenes"].items() for arm,v in p["arms"].items()])
    out.extend(["近层成员数、深度跨度和颜色跨度逐点保存在候选文件。下表的反向残差使用取整后的目标格中心回投，近深度颜色差是无真值的接近同深度处的 RGB 差。"
                "它们与归档的真值辅助相机重投影分别测量不同量。",""])
    table(out,["场景／条件","来源帧","排除撕裂附近","投影在画内","满足 3% 深度门槛","z-buffer 后",
               "前向格偏移 p50／p90","反投偏移 p50／p90","近深度 RGB L1 p50"],
          [(f"{slug(s)}/{arm}",r["source_frame"],r["excluded_tear"],r["inside"],r["behind"],r["z_buffered"],
            f"{num(r['projection_residual_px']['p50'])}／{num(r['projection_residual_px']['p90'])}",
            f"{num(r['reverse_pixel_residual_px']['p50'])}／{num(r['reverse_pixel_residual_px']['p90'])}",
            num(r["near_depth_color_l1"]["p50"]))
           for s,p in d["scenes"].items() for arm,v in p["arms"].items() for r in v["sources"]])
    out.extend(["深度四分位和目标撕裂距离小于 0.5、0.5–1.5、1.5–3.5、至少 3.5 px 的交叉计数在机器明细的 scenes 字段。E1-M 的 E1 分箱边界按等比变换，成员数量相同。 [机器明细](summary.json)",
                "","## 上限中的来源份额","",
                "这里显示主评分区的候选集上限选择率。13 张与 14 张版本在全部区域的选择率均保存在明细。",""])
    table(out,["组合","H0",*[f"f{f:03d}" for f in SOURCE_FRAMES],"融合 H1"],
          [(f"{slug(s.split('/')[0])}/{s.split('/',1)[1]}",percent(a["H0"]["fraction"]),
            *[percent(a[f"H1[f{f:03d}]"]["fraction"]) for f in SOURCE_FRAMES],percent(a["H1"]["fraction"]))
           for s,r in d["cases"].items() if (a:=r["selected14"][r["region"]])])
    out.extend(["## K16 归因","",
                "窗口范围分类由首个见证帧、可见次数和后续可用帧数约束。E0 按标签焦距和光圈位置重放。"
                "E1-M 在缩放几何上做同样的诊断。原始 E1 只报告对应像素的成片分组；其原生尺度没有经过物理位移核对。"
                "成片分组以像素包含该类 K16 光线为条件，可以重叠。表中 SSE 为 K64 P 成片对应像素的 RGB 误差。",""])
    table(out,["组合","K16 标签焦点 m","K64 P 焦点 m","窗口内确认","仅窗口外确认","窗口不确定","光线权重口径"],
          [(f"{slug(s.split('/')[0])}/{s.split('/',1)[1]}",num(v["physical_focus_m"]),num(v["K64_P_focus_m"]),
            *v["window_counts"].values(),v["ray_status"]) for s,v in d["K16"].items()])
    table(out,["组合","光线类","光线数","覆盖数","贡献数","权重和","权重 p50/p90","主评分区对应像素","H1−H0 SSE"],
          [(f"{slug(s.split('/')[0])}/{s.split('/',1)[1]}",title,n,
            v.get("ray_groups",{}).get(g,{}).get("alpha_hits","N/A"),
            v.get("ray_groups",{}).get(g,{}).get("contributing","N/A"),
            num(v.get("ray_groups",{}).get(g,{}).get("weight_sum"),4),
            "／".join(num(v.get("ray_groups",{}).get(g,{}).get("w_H",{}).get(t),5) for t in ("p50","p90")),
            v["pixel_regions"]["occlusion"][g]["primary"]["pixels"],
            num(v["pixel_regions"]["occlusion"][g]["primary"]["incremental_SSE"],5))
           for s,v in d["K16"].items() for g,title in RAY_NAMES.items() if (n:=v["ray_counts"][g]) is not None])
    table(out,["组合","应遮挡的局部区域","光线数","错误透出数","错误权重和","对应像素","H1−H0 SSE"],
          [(f"{slug(s.split('/')[0])}/{s.split('/',1)[1]}",region,
            v.get("block_ray_regions",{}).get(region,{}).get("rays","N/A"),
            v.get("block_ray_regions",{}).get(region,{}).get("contributing","N/A"),
            num(v.get("block_ray_regions",{}).get(region,{}).get("weight_sum"),5),
            p["pixels"],num(p["incremental_SSE"],5))
           for s,v in d["K16"].items() for region,p in v["block_pixel_regions"].items()])
    out.extend(["以下按 12 个实际来源帧重分光线。确认只在窗口外可见的光线归入窗口内无观测，无法确定来源范围的光线归入不确定。",""])
    table(out,["组合","窗口内光线类","光线数","贡献数","权重和","对应主评分区像素","H1−H0 SSE"],
          [(f"{slug(s.split('/')[0])}/{s.split('/',1)[1]}",g,v["rays"],
            v["weight"]["contributing"] if v["weight"] else "N/A",
            num(v["weight"]["weight_sum"],5) if v["weight"] else "N/A",
            v["pixel_scores"]["pixels"],num(v["pixel_scores"]["incremental_SSE"],5))
           for s,r in d["K16"].items() for g,v in r.get("window_relative_occlusion",{}).items()])
    out.extend(["窗口组贡献权重、三类窗口对应像素误差、遮挡组的完整分区 PSNR 及逐光线数值见 [机器明细](summary.json)。"
        "所有分组像素保留未知射线和混合边界，正常可见的背景单列。",
        "","## 零光圈、时间和图",""])
    table(out,["场景","条件","层","PSNR dB","阈值","过线"],
          [(slug(s),a,k,num(v["psnr"]),v["threshold"],"是" if v["pass_threshold"] else "否")
           for s,arms in d["zero"].items() for a,rows in arms.items() for k,v in rows.items()])
    timing=d["timing"]
    out.extend([f"首个组合的候选准备和成片累计 {num(timing['pilot_elapsed_seconds'],1)} 秒。"
                f"全量运行至最后一个成片组合用时 {num(timing['elapsed_through_last_case'],1)} 秒。"
                f"每组合成片处理时间中位 {num(timing['case_seconds']['p50'],1)} 秒。"
                f"原始 K64 V、T、F、H、α_H 和 w_H 采用无损 FP32 保存，共 {num(timing['ray_export_gib'],1)} GiB。",
                "",f"记录 {len(d['skipped'])} 个场景异常，详见 [机器明细](summary.json)。",""])
    for s,panels in d["panels"].items():
        for a,v in panels.items():
            out.append(f"- dev{s} {a}　[成片]({v['path']}) · [贡献、透射与宽上限残差]({v['diagnostic_path']})")
    for s,v in d["source_panels"].items():
        out.append(f"- dev{s} 候选按来源帧着色　"+" · ".join(f"[{a}]({k})" for a,k in v.items()))
    if obs:
        out.extend(["","## 看图记录","",*["- "+r for r in obs["images"]],
                    "","## 判读","",*["- "+r for r in obs["findings"]]])
    (OUT/"汇总.md").write_text("\n".join(out)+"\n",encoding="utf-8")


def compact(data,obs):
    def score(v):
        return [v["psnr"],v["sse"],v["pixels"]]
    cases={}
    for s,r in data["cases"].items():
        parts=s.split("/")
        cases[f"{slug(parts[0])}/"+"/".join(parts[1:])]=dict(
            focus=r["focus"],S2=r["S2"],region=r["region"],
            H0=dict(image_bitwise=r["H0_validation"].get("image_bitwise"),pixels_diff=r["H0_validation"].get("max_pixel_diff"),
                    max_sse_diff=max(v["abs_sse_diff"] for v in r["H0_validation"]["scores"].values())),
            scores={m:{a:score(v) for a,v in areas.items()} for m,areas in r["scores"].items() if m in METHODS},
            main_coverage=r["coverage"][r["region"]],wide_limit=r["wide_limit"],F2_outside=r["F2_outside_unit_interval_rays"],
            primary_select13={k:v["pixels"] for k,v in r["selected13"][r["region"]].items()},
            primary_select14={k:v["pixels"] for k,v in r["selected14"][r["region"]].items()})
    groups={slug(s):{k:dict({a:x for a,x in v.items() if a!="scores"},
                        scores={a:{key:score(row) for key,row in r.items()} for a,r in v["scores"].items()})
                      for k,v in d.items()} for s,d in data["groups"].items()}
    source={}
    for s,v in data["scenes"].items():
        base={a:{k:r[k] for k in ("points","candidate_coverage","n_sources","depth_span","color_span",
                                   "outside_unit_interval_fused_points","projection_residual_px")} for a,r in v["arms"].items()}
        for a,r in v["arms"].items():
            base[a]["source_counts"]=[[x["source_frame"],x["behind"],x["z_buffered"]] for x in r["sources"]]
        source[slug(s)]=dict(arms=base,scale=v["scale"],F2=v["F2"]["v2_mapping"],F2_policy=v["F2"]["policy"])
    K16={}
    for key,r in data["K16"].items():
        k=slug(key.split("/")[0])+"/"+key.split("/",1)[1]
        K16[k]=dict(counts=r["ray_counts"],windows=r["window_counts"],K64_P_m=r["K64_P_focus_m"],
                    physical_focus_m=r["physical_focus_m"],status=r["ray_status"],
                    blocks={a:[v.get("rays"),v.get("contributing"),v.get("weight_sum"),
                               r["block_pixel_regions"][a]["incremental_SSE"]]
                            for a,v in r.get("block_ray_regions",{}).items()},
                    pixel_groups={a:{group:[v["primary"]["pixels"],v["primary"]["incremental_SSE"]] for group,v in x.items()}
                                  for a,x in r["pixel_regions"].items()},
                    window_relative_counts={a:v["rays"] for a,v in r.get("window_relative_occlusion",{}).items()})
    return dict(config=config(),baseline=data["baseline"],groups=groups,scored_combinations=cases,
                K16=K16,candidates=source,zero=data["zero"],timing=data["timing"],BokehMe=data["BokehMe"],
                skips=data["skipped"],results=obs,
                score_schema=["PSNR_dB","SSE","pixels"],block_schema=["rays","contributing","weight_sum","incremental_pixel_SSE"],
                artifacts=dict(root=str(OUT.relative_to(ROOT)),summary="汇总.md",details="summary.json",
                               candidate_per_point="candidates/*/*/points.npz",rays="evaluate/*/*/*/rays.npz",
                               K16_labels="evaluate/*/*/*/K16-groups.npz",panels=data["panels"],
                               source_panels=data["source_panels"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("collect","register"))
    args=p.parse_args()
    if args.stage=="collect":
        data=collect()
        save_json(OUT/"summary.json",data)
        md_report(data,{})
    else:
        if RECORD.exists():
            raise FileExistsError(f"Record already exists: {RECORD}")
        data=read(OUT/"summary.json")
        obs=read(OUT/"observations.json")
        payload=json.dumps(compact_floats(compact(data,obs)),ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n"
        size=len(payload.encode())
        if size>300_000:
            raise ValueError(f"Record exceeds 300,000 bytes: {size}")
        md_report(data,obs)
        RECORD.write_text(payload,encoding="utf-8")
        print(f"Registered {RECORD.name}: {size} bytes")
