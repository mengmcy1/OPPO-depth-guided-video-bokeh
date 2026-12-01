"""Measure Any-to-Bokeh with ideal disparity and with zero blur on B development."""
import argparse
import hashlib
import subprocess
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from route3_v2data_B_inputs import FORMAL_DATA, observed_rgb, to_srgb8
from route3_v2data_bokeh_dev15 import (
    SHAPE, arrays, central_square, coc_slope, configure_gpu, model_canvas, q8,
)
from route3_v2data_existing_B310 import ATB, DEV15, OUT as B310, RECORD as B310_RECORD, REGIONS, packets, read, write
from route3_v2data_existing_B310_report import bootstrap, n, score_cell
from route3_v2data_existing_B310_video import LOCAL_FRAME, SOURCE_FRAMES
from route3_v2data_bokeh_dev15_video import DECODE, WINDOW
import route3_v2data_baseline_dev3_video as video


OUT = B310.with_name("route3-v2data-any2bokeh-ideal-depth-dev15-2026-12-01")
RECORD = B310_RECORD.with_name(OUT.name+".json")
GROUPS = ("A", "B", "C", "input")
PANELS = ("000", "005", "008")
READOUT = (
    "B 的焦内接近 C → 主因是深度和焦点，扩散保真是次要上限。",
    "B 仍明显低于 C → 理想控制下虚化本身也需核查。",
    "C 远低于 39 dB → 扩散模型和画布处理有固定的保真上限，记下具体数值。",
)


def scene_list():
    names = [row["scene"] for row in read(B310/"plan.json")["scenes"] if row["partition"]=="development"]
    return [(name, meta) for name, _, _, meta in packets(B310,names)]


def fill_inverse(depth, valid):
    if not valid.any():
        raise ValueError("Center rays hit no valid depth")
    value = np.divide(1., depth, out=np.zeros_like(depth, dtype=np.float64), where=valid)
    if valid.all():
        return value
    from scipy.ndimage import distance_transform_edt

    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return value[tuple(nearest)]


def prep_scene(job):
    from route3_v2data_B_labels import StaticWorld

    output, name, meta, response = job
    cv2.setNumThreads(1)
    unit = FORMAL_DATA/"units/development"/name
    folder = output/"controls"/name
    stamp = folder/"protocol.json"
    if stamp.is_file():
        return read(stamp)
    folder.mkdir(parents=True,exist_ok=True)
    with np.load(unit/"labels/f030-pinhole.npz") as label:
        saved_depth, saved_hit = label["depth_axial_m"].astype(np.float32), label["center_visible"]
        world = StaticWorld(unit/"labels/scene-geometry.npz", 512)
        try:
            if not np.allclose(label["K"],world.K,atol=1e-4) or not np.allclose(
                    label["camera_c2w"],world.cameras[29],atol=1e-5):
                raise ValueError("Sealed mesh camera differs from the saved f030 geometry")
            control = [world.center(f, 1) for f in SOURCE_FRAMES]
        finally:
            world.d.close()
    replay = control[LOCAL_FRAME-1]
    matched = (saved_hit==replay["center_visible"]) & (
        ~saved_hit | np.isclose(saved_depth,replay["depth_axial_m"],rtol=1e-3,atol=1e-3))
    if matched.mean()<.999:
        raise ValueError(f"f030 ground truth replay did not align for {name}: {matched.mean():.4%}")
    replay["depth_axial_m"], replay["center_visible"] = saved_depth, saved_hit
    filled, samples, invalid = [], [], []
    for label in control:
        depth = label["depth_axial_m"]
        good = label["center_visible"] & np.isfinite(depth) & (depth > 0)
        inv = fill_inverse(depth,good)
        filled.append(inv)
        samples.append(inv[good])
        invalid.append(int((~good).sum()))
    low, high = np.quantile(np.concatenate(samples),[.01,.99])
    extent = float(high - low)
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError(f"Degenerate shared inverse depth for {name}")
    encoded = q8(np.stack([model_canvas(np.clip((img-low)/extent,0,1)) for img in filled]))
    for i, frame in enumerate(SOURCE_FRAMES,1):
        png = folder/f"{i:05d}.png"
        rgb = to_srgb8(observed_rgb(unit,frame)).astype(np.float32)/255
        if not cv2.imwrite(str(png),q8(model_canvas(rgb))[...,::-1]):
            raise OSError(png)
    with np.load(B310/"inputs"/name/"f030.npz") as original:
        K = original["K"]
    audits = []
    for case in meta["cases"]:
        focus = case["gt_focus"]
        mapped_focus = float((1./focus-low)/extent)
        zf = float(np.clip(mapped_focus, 0, 1))
        width = coc_slope(K,case["fstop"],focus)*extent
        scale = width*(SHAPE[0]/512)/response
        f0 = int(q8(zf))/255
        audits.append(dict(case=case["id"],focus_index=case["focus_index"],gt_focus_m=focus,
                           zf=zf,zf_before_clipping=mapped_focus,K_native=scale,zero_zf=f0,
                           radius_per_disparity_original_px=width,
                           quantization_step_radius_px=width/255,
                           maximum_rounding_radius_error_px=width/510))
    arrays(folder/"disparity.npz", canvas=encoded)
    result = dict(scene=name, source_frames=list(SOURCE_FRAMES), inverse_depth_m=[float(low),float(high)],
                  f030_geometry_matched=int(matched.sum()),f030_pixels=matched.size,
                  invalid_pixels_nearest_filled=invalid,
                  f030_clipped_pixels=int(((filled[LOCAL_FRAME-1]<low)|(filled[LOCAL_FRAME-1]>high)).sum()),
                  cases=audits)
    write(stamp,result)
    return result


def protocol():
    previous = read(DEV15/"inventory"/f"{ATB}.json")
    return dict(arms={"A":"Archived B310 eight-frame native predictions",
                      "B":"Ground-truth axial center depth in all frames and f030 P2 ground-truth focus",
                      "C":"Constant disparity exactly equal to encoded zf, with B's strength K"},
                source_frames=list(SOURCE_FRAMES),target=30,development=15,test=0,fstop=1.4,
                focal_controls="One f030 ground-truth focal distance for each clip and focus setting",
                depth_source="Archived f030 depth_axial_m. For seven unlabeled frames, sealed mesh and camera "
                             "replayed with the identical StaticWorld.center(frame, 1) CPU geometry path.",
                normalization="Use the eight-frame 1st/99th percentiles over pooled valid inverse depths. "
                              "Apply the same [0,1]-clipped map to disparity and the scalar focal inverse depth.",
                invalid_depth="Nearest valid center ray within the same frame",
                canvas="512x512 to 576x576, horizontal reflect101 pad to 1024, center-crop and area resize to 512",
                window=WINDOW,overlap=WINDOW//2,decode_chunk=DECODE,
                native_response=previous["radius_per_native_strength"],calibration="w4-d2 reused",
                author_commit=previous["author_commit"],config_sha256=previous["config_sha256"],
                readout=list(READOUT))


def prepare(output):
    registered = protocol()
    file = output/"protocol.json"
    if file.is_file() and read(file) != registered:
        raise ValueError("The preregistered design changed")
    write(file,registered)
    with ProcessPoolExecutor(max_workers=4) as workers:
        jobs = [(output,name,meta,registered["native_response"]) for name,meta in scene_list()]
        for row in workers.map(prep_scene,jobs):
            print("ATB_IDEAL_PREP",row["scene"],row["f030_geometry_matched"],flush=True)


def render(output):
    import torch

    configure_gpu(26)
    cv2.setNumThreads(2)
    frozen = read(output/"protocol.json")
    version = subprocess.check_output(["git","-C",str(video.REPO),"rev-parse","HEAD"],text=True).strip()
    checksum = hashlib.sha256(video.REFERENCE.read_bytes()).hexdigest()
    if version != frozen["author_commit"] or checksum != frozen["config_sha256"]:
        raise ValueError("Any-to-Bokeh weights adapter or configuration differs from B310")
    pipe = video.get_pipeline()
    started = monotonic()
    peaks = []
    for name,_ in scene_list():
        folder = output/"controls"/name
        loaded = read(folder/"protocol.json")
        sources = [folder/f"{i:05d}.png" for i in range(1,len(SOURCE_FRAMES)+1)]
        with np.load(folder/"disparity.npz") as a:
            disparity = a["canvas"]
        for case in loaded["cases"]:
            for arm in ("B","C"):
                cid = case["case"]
                dest = output/"predictions"/arm/name/f"{cid}.npz"
                if dest.with_suffix(".json").is_file():
                    peaks.append(read(dest.with_suffix(".json"))["peak_reserved_gib"])
                    continue
                if arm == "B":
                    control, zf = disparity, case["zf"]
                else:
                    zf = case["zero_zf"]
                    control = np.full_like(disparity,int(q8(zf)))
                    if not np.allclose(control[0,0,0]/255,zf,atol=1e-12):
                        raise ValueError("Zero blur must use identical decoded disparity and focus")
                pictures, usage = video.run_clip(pipe,folder/f"{arm}-{cid}",sources,control,
                    [zf]*len(sources),[case["K_native"]]*len(sources),WINDOW,DECODE,[LOCAL_FRAME])
                rgb = central_square(pictures[LOCAL_FRAME].astype(np.float32)/255)
                if rgb.shape != (512,512,3) or not np.isfinite(rgb).all():
                    raise ValueError(f"Invalid canonical ATB RGB {name}/{cid}/{arm}")
                arrays(dest,rgb=rgb)
                write(dest.with_suffix(".json"),usage)
                peaks.append(usage["peak_reserved_gib"])
                print("ATB_IDEAL_RENDER",name,cid,arm,round(usage["clip_render_s"],2),flush=True)
    torch.cuda.synchronize()
    write(output/"render-receipt.json",dict(cases=len(peaks),peak_reserved_gib=max(peaks),
                                           wall_seconds=monotonic()-started))


def init_score():
    from route3_ldr_u1r import model
    import torch

    global LPIPS
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    LPIPS = model()


def score_scene(job):
    from route3_upper_bound_evaluate import score

    output,name,meta = job
    folder = output/"controls"/name
    settings = read(folder/"protocol.json")
    images = {}
    native = B310/"predictions"/ATB/name/"f030.npz"
    if native.is_file():
        with np.load(native) as data:
            images = {k:data[k] for k in data.files}
    with np.load(B310/"inputs"/name/"f030.npz") as packet, np.load(folder/"disparity.npz") as arrays_:
        source = packet["rgb"]
        disparity = arrays_["canvas"][LOCAL_FRAME-1].astype(np.float32)/255
    cases = {r["id"]:r for r in meta["cases"]}
    rows = []
    with np.load(B310/"optical-support"/name/"f030.npz") as support:
        for case in settings["cases"]:
            cid, focus = case["case"], case["focus_index"]
            if cases[cid]["focus_index"] != focus:
                raise ValueError("Focus identity changed")
            masks = {k:support[f"{cid}/{k}"] for k in (REGIONS[focus],*REGIONS[2:])}
            truth = support[f"{cid}/truth"]
            native_arr = images.get(f"{cid}/P")
            by_group = {}
            for arm in GROUPS:
                if arm == "A":
                    image = native_arr
                elif arm=="input":
                    image = source
                else:
                    with np.load(output/"predictions"/arm/name/f"{cid}.npz") as a:
                        image = a["rgb"]
                if image is not None:
                    by_group[arm] = score(image,truth,masks,LPIPS)
                    if any(by_group[arm][k]["pixels"]!=int(m.sum()) for k,m in masks.items()):
                        raise ValueError("The rendering did not score exactly the archived pixels")
                if arm == "C":
                    fidelity = score(image,source,masks,LPIPS)
            requested = central_square(np.abs(disparity-case["zf"])*case["radius_per_disparity_original_px"])
            mask = masks[REGIONS[focus]]
            pixels, hits = (int(mask.sum()),int((mask & (requested<=1.)).sum())) if focus==0 else (0,0)
            rows.append(dict(scene=name,case=cid,focus=focus,scores=by_group,C_fidelity=fidelity,
                             ideal_in_focus_pixels=pixels,ideal_in_focus_hits=hits, controls=case))
    return rows


def pooled_rows(rows,group,focus,region):
    from route3_v2data_ffgs_report import pool

    groups = defaultdict(list)
    for row in rows:
        if group not in row["scores"] or (focus is not None and row["focus"]!=focus):
            continue
        groups[row["scene"]].append(row["scores"][group][region])
    return bootstrap([pool(v) for v in groups.values()])


STATS = (
    ("near_in_focus",0,REGIONS[0]),("far_recoverable",1,REGIONS[1]),
    ("boundary",None,"boundary_2px"),
    ("full_near",0,"full_image"),("full_far",1,"full_image"),("full_combined",None,"full_image"),
)


def table(rows):
    return {g:{key:pooled_rows(rows,g,focus,region) for key,focus,region in STATS} for g in GROUPS}


def panels(output):
    from route3_v2data_ffgs_report import draw_grid
    import route3_v2data_stage1_visualize as gallery

    figures = []
    for name,meta in scene_list():
        if name.split("-")[1] not in PANELS:
            continue
        folder = output/"controls"/name
        with np.load(folder/"disparity.npz") as f, np.load(B310/"inputs"/name/"f030.npz") as packet, \
             np.load(B310/"optical-support"/name/"f030.npz") as support, \
             np.load(B310/"predictions"/ATB/name/"f030.npz") as native:
            source = packet["rgb"]
            disp = central_square(f["canvas"][LOCAL_FRAME-1].astype(np.float32)/255)
            for case in meta["cases"]:
                cid = case["id"]
                truth = support[f"{cid}/truth"]
                local = [source,truth,native[f"{cid}/P"]]
                for arm in ("B","C"):
                    with np.load(output/"predictions"/arm/name/f"{cid}.npz") as p:
                        local.append(p["rgb"])
                region = REGIONS[case["focus_index"]]
                crop = gallery.largest_error_crop(local[2],truth,support[f"{cid}/{region}"])
                images = [gallery.rgb_image(x) for x in local]+[gallery.Image.fromarray(q8(disp)).convert("RGB")]
                file = output/"panels"/f"{name}-{cid}.png"
                draw_grid(file,f"{name} · {cid} · 光学真值掩码",("输入","Cycles","A 原生","B 理想深度","C 零模糊","B 视差"),
                          [("整图",images),("共同裁块",[img.crop(crop) for img in images])])
                with gallery.Image.open(file) as img:
                    img.verify()
                figures.append(str(file.relative_to(output)))
    if len(figures)!=6:
        raise ValueError("Expected three pairs of panels")
    return figures


def make_report(output):
    with ProcessPoolExecutor(max_workers=5,initializer=init_score) as workers:
        records = [r for scene in workers.map(score_scene,((output,name,meta) for name,meta in scene_list()))
                   for r in scene]
    shared = [r for r in records if "A" in r["scores"]]
    if len(records)!=29 or len(shared)!=22:
        raise ValueError("The expected all-scene and archived-native support counts changed")
    fidelity = [dict(r,scores={"C":r["C_fidelity"]}) for r in records]
    near = [r for r in records if r["ideal_in_focus_pixels"]]
    counts = [r["ideal_in_focus_pixels"] for r in near]
    hit = [r["ideal_in_focus_hits"] for r in near]
    in_focus = dict(pixels=sum(counts),hits=sum(hit),pooled_fraction=sum(hit)/sum(counts),
                    scene_median=float(np.median(np.divide(hit,counts))),
                    per_scene={r["scene"]:h/c for r,h,c in zip(near,hit,counts,strict=True)})
    missing = sorted({r["scene"] for r in records if "A" not in r["scores"]})
    clipped_focuses = [dict(scene=r["scene"],case=r["case"],zf=r["controls"]["zf"],
                            zf_before_clipping=r["controls"]["zf_before_clipping"])
                       for r in records if r["controls"]["zf"] != r["controls"]["zf_before_clipping"]]
    result = dict(protocol=read(output/"protocol.json"),evaluation_cases=len(records),matched_native_cases=len(shared),
        native_missing_scenes=missing, all_supported=table(records),common_native_support=table(shared),
        C_against_input=dict(full=pooled_rows(fidelity,"C",None,"full_image"),
                             near_in_focus=pooled_rows(fidelity,"C",0,"near_in_focus")),
        ideal_in_focus_classification=in_focus, clipped_focuses=clipped_focuses,
        quantization_max_px=max(r["controls"]["maximum_rounding_radius_error_px"] for r in records),
        quantization_full_step_max_px=max(r["controls"]["quantization_step_radius_px"] for r in records),
        depth_audit=[read(output/"controls"/name/"protocol.json") for name,_ in scene_list()],
        render=read(output/"render-receipt.json"),panels=panels(output))
    lines=["# Any-to-Bokeh 理想深度归因","","## 怎么读","",
           "每格为合并 PSNR（dB）／patch LPIPS、逐场景中位与场景自助采样 95% CI。PSNR 越高越好，LPIPS 越低越好。"
           "两个全图焦点合并时先在每个场景内累加 SSE 和像素数。",
           "A 复用 B310 原生短片。B 使用同一段连续 RGB 和真值几何控制。C 把视差全设为精确可编码的焦点值，保留 B 的强度 K。"
           "所有方法在 f030、f/1.4 评价。近焦和远焦统一用 B310 掩码以及 Cycles K64 真值。"
           "输入原图一行使用相同评分掩码。",
           "B 的 8 帧共用有效逆深度 1%～99% 的归一化范围。f030 使用原标签，其余 7 帧用封存网格和相机补算中心深度。"
           "无效深度用同帧最近有效像素填充。", "",
           f"A 缺 {len(missing)} 场。A/B/C 的直接比较使用原生输出齐全的 11 场、22 格。"
           "15 场表中 A 仍只列已有结果。",
           "原生缺场为 "+"、".join(missing)+"。development-010 的近焦缺少共同对焦主体，因此 B/C 各有 29 个可评分格。"]
    titles=dict(A="A 原生",B="B 理想深度",C="C 零模糊",input="输入原图")
    for key, title in (("common_native_support","共同 11 场主表"),("all_supported","15 场附表")):
        lines.extend(["",f"## {title}","",
            "| 方法 | 近焦焦内 | 远焦可恢复区 | 边界 ±2 px | 全图近焦 | 全图远焦 | 全图合并 |",
            "|---|---|---|---|---|---|---|"])
        for arm,row in result[key].items():
            lines.append("| "+" | ".join([titles[arm],*(score_cell(row[k]) for k,_,_ in STATS)])+" |")
    lines.extend(["","## 控制和保真检查","",
        f"- B 在真值焦内区的控制半径 ≤1 px 比例为 {in_focus['pooled_fraction']:.1%}（像素合并），"
        f"逐场景中位数 {in_focus['scene_median']:.1%}。",
        f"- 8 位视差整步 1/255 最大折合 {result['quantization_full_step_max_px']:.4f} px。"
        f"四舍五入的最大误差为 {result['quantization_max_px']:.4f} px。两者均是在已裁剪的连续视差与编码视差之间比较。",
        "焦点 zf 与视差共同裁剪到 [0,1]。触及近端上限的格子为 "+
        "、".join(f"{r['scene']} {r['case']}（裁剪前 {r['zf_before_clipping']:.3f}）" for r in clipped_focuses)+"。",
        f"- C 对输入的全图合并 PSNR 为 {n(result['C_against_input']['full']['psnr'])} dB，"
        f"近焦焦内为 {n(result['C_against_input']['near_in_focus']['psnr'])} dB。",
        "","## 判读（先于渲染登记）","",*(f"- {v}" for v in READOUT)])
    common = result["common_native_support"]
    a,b,c,i = (common[g]["near_in_focus"]["psnr"] for g in GROUPS)
    lines.extend(["",f"共同场景近焦焦内，B−A 为 {b-a:+.2f} dB，B−C 为 {b-c:+.2f} dB，"
                  f"C 与同掩码输入原图相差 {c-i:+.2f} dB。B 与 C 的距离用同一组场景计算。"])
    lines.extend(["","## 对照图","",*(f"- [{Path(p).stem}]({p})" for p in result["panels"])])
    write(output/"summary.json",result)
    write(RECORD,result)
    (output/"汇总.md").write_text("\n".join(lines)+"\n")
    print("ATB_IDEAL_REPORT",len(records),len(shared),[round(v,3) for v in (a,b,c,i)],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","render","report"))
    parser.add_argument("--output",type=Path,default=OUT)
    args = parser.parse_args()
    {"prepare":prepare,"render":render,"report":make_report}[args.action](args.output)
