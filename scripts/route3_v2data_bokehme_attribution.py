"""Localize the matched-depth BokehMe comparison on the sealed dev cases."""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from route3_v2data_B_inputs import library_unit_paths
from route3_v2data_bokeh_dev15 import CAMFIX, OUT as BASELINE, ROOT, output_frame, packets, read, write
from route3_v2data_ffgs_report import draw_grid, image_scalar, pool
import route3_v2data_stage1_visualize as gallery
from route3_v2data_stage3a import thin_surface_ids
from route3_v2data_stage3a_prior_diagnostic import gt_regions, thin_regions
from route3_v2data_optics import ray_fields


OUT = ROOT / "outputs/route3-v2data-bokehme-attribution-2026-12-01"
RECORD = ROOT / "03_实验记录/records/route3-v2data-bokehme-attribution-2026-12-01.json"
ARCHIVE = ROOT / "outputs/route3-v2data-E-query-2026-11-27-01/C/frames"
REGIONS = ("near_in_focus","far_recoverable","boundary_2px","full_image")
FOUR = ("003","004","005","008")
MAIN = ("F2","Query","BokehMe")
EDGE = ("outside_0_3","inside_0_3","remaining")
CROSS = ("all","gap","hidden_background","gap_and_hidden")
LOCAL = ((-0.06,0.06),(.0,.25))


def camera_ratios(output):
    from route3_v2data_baseline_dev3 import coc_slope

    rows = []
    for scene,frame,file,meta in packets(BASELINE):
        with np.load(file.with_suffix(".npz")) as a:
            fx = float(a["K"][0,0])
        for case in meta["cases"]:
            physical = fx*.05/(2*case["fstop"])
            for mode,focus in (("P",case["our_focus"]),("G",case["gt_focus"])):
                ratio = focus/(focus-.05)
                slope = coc_slope(np.array([[fx]]),case["fstop"],focus)
                if abs(slope/physical-ratio)>1e-12:
                    raise ValueError("Aperture control arithmetic is inconsistent")
                rows.append(dict(scene=scene,frame=frame,case=case["id"],focus_index=case["focus_index"],fstop=case["fstop"],
                    mode=mode,focus_m=focus,bokehme_px_per_inverse_m=slope,subcamera_px_per_inverse_m=physical,
                    radius_ratio=ratio,delta_percent=100*(ratio-1)))
    summary={}
    for focus,label in ((0,"near"),(1,"far")):
        summary[label]={kind:[float(q) for q in np.quantile(
            [r["delta_percent"] for r in rows if r["focus_index"]==focus and r["mode"]==kind],(0,.5,1))]
            for kind in ("P","G")}
    write(output/"camera-ratios.json",dict(rows=rows,percent_excess_min_median_max=summary,
        formula="BokehMe / subcamera = s / (s - 0.05), using s evaluated per case"))
    print("COC_CONTROL_RATIO",summary,flush=True)


def reference_labels(unit,frame):
    folder=unit/"labels"
    with np.load(folder/f"f{frame:03d}-pinhole.npz") as a:
        ref=dict(gt=a["depth_axial_m"],valid=a["valid"]&a["center_visible"],object_id=a["object_id"])
    with np.load(folder/"scene-geometry.npz") as a:
        ref["foreground"]=a["foreground_object_ids"]
    return ref


def label_regions(unit,frame,case,ref):
    fg=ref["valid"] & np.isin(ref["object_id"],ref["foreground"])
    inside=(distance_transform_edt(fg)<=3.)&fg
    outside=(distance_transform_edt(~fg)<=3.)&~fg&ref["valid"]
    simple=unit.name.split("-")[1]
    thin=thin_surface_ids(unit)
    if simple in FOUR:
        gap=thin_regions("dev"+simple,unit,ref)[0]["gap_background"]
    elif thin:
        gap=gt_regions(ref,thin)[0]["gap_background"]
    else:
        gap=np.zeros_like(fg)
    raydata=ray_fields(dict(tiers="B",unit=unit,frame=frame,focus=case["focus_m"],fstop=case["fstop"],
        label=unit/"labels"/f"f{frame:03d}-focus{case['focus_index']}-K16.npz" if case["fstop"]==1.4 else None))
    hidden=(raydata["known"] & raydata["hidden"] & ~raydata["foreground"]).any(axis=0)
    partitions=dict(zip(EDGE,(outside,inside,~(inside|outside)),strict=True))
    cross={"all":np.ones_like(fg),"gap":gap,"hidden_background":hidden,"gap_and_hidden":gap&hidden}
    return partitions,cross


def map_sse(images,target):
    return {k:np.square(np.asarray(v,dtype=np.float64)-target).sum(axis=-1) for k,v in images.items()}


def breakdown(images,truth,partitions,cross, domain):
    if any(a.shape != truth.shape or not np.isfinite(a).all() for a in images.values()):
        raise ValueError("A participant differs from the registered RGB frame or is nonfinite")
    mse=map_sse(images,truth)
    results={}
    for name,part in partitions.items():
        for k,mask in cross.items():
            active=domain&part&mask
            n=int(active.sum())
            error={key:float(img[active].sum()) for key,img in mse.items()}
            result=dict(pixels=n,sse=error)
            if set(MAIN).issubset(mse):
                result["wins"]={k:int(((mse["BokehMe"]<mse[k])&active).sum()) for k in ("F2","Query")}
            results[f"{name}/{k}"]=result
    return results


def bokeh_rgb(scene,frame,key):
    file=output_frame(BASELINE,"bokehme-shared-depth",scene,frame).with_suffix(".npz")
    with np.load(file) as a:
        return a[f"{key}/P"]


def cached_case(scene,frame,key):
    file=CAMFIX/"optical-support"/scene/f"f{frame:03d}.npz"
    with np.load(file) as a:
        masks={name:a[f"{key}/{name}"] for name in REGIONS if f"{key}/{name}" in a}
        return a[f"{key}/truth"],masks


def difference_image(value,maximum):
    from PIL import Image
    amount=np.clip(value/maximum,-1,1)
    rgb=np.stack((.5+.5*amount,.5-.5*np.abs(amount),.5-.5*amount),-1)
    return Image.fromarray(np.rint(rgb*255).astype(np.uint8))


def panel(output,scene,key,images,truth,region):
    name="dev"+scene.split("-")[1]
    crop=gallery.largest_error_crop(images["Query"],truth,region)
    errs=map_sse(images,truth)
    pictures=[gallery.rgb_image(x).crop(crop) for x in (truth,*[images[k] for k in MAIN])]
    errors=[None,*[image_scalar(np.abs(images[k]-truth).mean(axis=-1),.25,cv2.COLORMAP_INFERNO).crop(crop) for k in MAIN]]
    differences=[None,difference_image(errs["Query"]-errs["F2"],.06).crop(crop),
                 difference_image(errs["F2"]-errs["BokehMe"],.06).crop(crop),None]
    dest=output/"panels"/f"{name}-{key}.png"
    draw_grid(dest,f"{name} {key} · 同深度 · P",("Cycles",*MAIN),[
        ("局部，同框",pictures),("显示 RGB 绝对差 0–0.25",errors),("Query−F2／F2−BokehMe SSE",differences),
    ])
    return str(dest.relative_to(output))


def format_cell(total):
    n=total["pixels"]
    ps={k:pool([dict(pixels=n,sse=v)])["psnr"] for k,v in total["sse"].items()}
    wins={k:v/n if n else None for k,v in total.get("wins",{}).items()}
    sse=total["sse"]
    return dict(pixels=n,psnr=ps,wins=wins,query_minus_f2=sse.get("Query",0.)-sse.get("F2",0.),
                f2_minus_bokehme=sse.get("F2",0.)-sse.get("BokehMe",0.))


def accumulate(rows,field):
    acc=defaultdict(lambda:dict(pixels=0,sse=defaultdict(float),wins=defaultdict(int)))
    for row in rows:
        for key,values in row[field].items():
            target=acc[key]
            target["pixels"]+=values["pixels"]
            for item,v in values["sse"].items():
                target["sse"][item]+=v
            for item,v in values.get("wins",{}).items():
                target["wins"][item]+=v
    return {k:format_cell(v) for k,v in acc.items()}


def write_breakdown(lines,title,data):
    lines.extend(["",f"## {title}","","| 分区／交叉标签 | 像素数 | F2／Query／BokehMe dB | BokehMe 胜 F2／Query | Query−F2 SSE | F2−BokehMe SSE |",
                  "|---|---:|---:|---:|---:|---:|"])
    for name,row in data.items():
        ps="／".join(f"{row['psnr'][k]:.2f}" if row["psnr"].get(k) is not None else "—" for k in MAIN)
        wins="／".join(f"{row['wins'][k]:.1%}" if row["wins"].get(k) is not None else "—" for k in ("F2","Query"))
        lines.append(f"| {name} | {row['pixels']:,} | {ps} | {wins} | {row['query_minus_f2']:+.3f} | {row['f2_minus_bokehme']:+.3f} |")


def archived_four(output):
    units={p.name:p for p in library_unit_paths("dev")}
    rows,figures,failures=[],[],[]
    for scene,frame,_,meta in packets(BASELINE):
        if frame!=30 or scene.split("-")[1] not in FOUR:
            continue
        key="f030-focus1-N1.4"
        try:
            case=next(c for c in meta["cases"] if c["id"]==key)
            truth,masks=cached_case(scene,frame,key)
            with np.load(ARCHIVE/scene/"f030.npz") as a:
                if np.max(np.abs(a["P/truth"].astype(np.float32)-truth))>5e-4 or not np.array_equal(a["P/area"],masks["far_recoverable"]):
                    raise ValueError("Archived f030 RGB differs from the common Cycles case or score support")
                images={k:a[f"P/{k}"].astype(np.float32) for k in ("F2","Query")}
            images["BokehMe"]=bokeh_rgb(scene,frame,key)
            ref=reference_labels(units[scene],frame)
            partitions,cross=label_regions(units[scene],frame,case,ref)
            data=dict(scene=scene,case=key,frame=frame,focus_m=case["our_focus"],
                full=breakdown(images,truth,partitions,cross,masks["full_image"]),
                target=breakdown(images,truth,partitions,cross,masks["far_recoverable"]))
            rows.append(data)
            figures.append(panel(output,scene,key,images,truth,masks["far_recoverable"]))
            print("BOKEH_ARCHIVE",scene,frame,flush=True)
        except (ValueError, KeyError, OSError, RuntimeError, StopIteration) as exc:
            failures.append(dict(scene=scene,case=key,reason=str(exc)))
    result=dict(rows=rows,panels=figures,failures=failures,
        full=accumulate(rows,"full"),target=accumulate(rows,"target"))
    write(output/"archived-four.json",result)
    lines=["# 四个已归档的 f030 远焦案例","","## 怎么读","",
        "所有行使用同一个 P 焦距和 Cycles RGB。F2/Query 来自 E-Query 的半精度 RGB 缓存，BokehMe 来自同深度对照。"
        "三种轮廓分区互斥，缝隙和隐藏背景列与分区交叉。PSNR 按 SSE/(3×像素数) 合并。"
        "差额为正表示左边的方法误差更大，胜率按每像素 RGB SSE 比较。"]
    write_breakdown(lines,"全图",result["full"])
    write_breakdown(lines,"远焦可恢复区",result["target"])
    lines.extend(["","## 图像","",*[f"- [{Path(file).stem}]({file})" for file in figures]])
    (output/"四帧初表.md").write_text("\n".join(lines)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("ratios","archive"))
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    (camera_ratios if args.action=="ratios" else archived_four)(args.output)


if __name__=="__main__":
    main()
