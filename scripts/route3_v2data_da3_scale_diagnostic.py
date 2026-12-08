"""Diagnose the multiplicative scale in archived A, R6 and R6b evaluation."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import monotonic

import numpy as np

from route3_ovg_subpixel import save_npz
from route3_v2data_B_batch import write_json
from route3_v2data_B_inputs import cameras, library_unit_paths, observed_rgb
from route3_v2data_E_labels import inverse, stats
from route3_v2data_ffgs import FRAMES, reference
from route3_v2data_ffgs_report import contrast, pool
from route3_v2data_prior_metrics import REGION_NAMES, regions
from route3_v2data_stage1_da3_farhyp import ABLATION, OUT as PAIR, RECORD as PAIR_RECORD, read


OUT = PAIR.with_name("route3-v2data-da3-scale-diagnostic-2026-12-01")
RECORD = PAIR_RECORD.with_name(OUT.name+".json")
ARMS = ("A", "R6", "R6b")
MODES = ("raw", "frame_aligned", "scene_aligned")
ARCHIVES = {"A":PAIR, "R5":ABLATION, "R6":ABLATION, "R6b":PAIR}
OPTICAL_REGIONS = ("near_in_focus", "far_recoverable")
PROTOCOL = {
    "frame_ids": list(FRAMES),
    "development_scenes": 15,
    "test_scenes": 0,
    "valid_support": "Same positive, finite GT and valid masks used in the published DA3 evaluations.",
    "scale": "Multiply predicted inverse depth by median(GT inverse depth / predicted inverse depth). "
             "Scene medians use all valid pixels in the three frames, with no per-frame reweighting.",
    "time_variation": "Maximum / minimum of the three per-frame inverse-depth alignment factors.",
    "regions": "Existing rod/gap/normal/boundary masks, including their existing overlaps.",
    "optics": "Native frozen fixed surfels and original F2 assets, recomputed at the new P focus. "
              "Scale axial depth by 1 / scene inverse-depth factor with fixed intrinsics. "
              "f/1.4, 64 sub-apertures, same target images and score masks, A and unscaled R6b reused.",
    "interpretation": "R6b approaching A after alignment supports a global scale error. "
                      "A substantial residual supports persistent depth shape error.",
}


def archived_frame(arm, scene, frame, *, archives=ARCHIVES):
    return archives[arm]/"evaluation"/arm/scene/f"f{frame:03d}"


def residual_from_archive(folder, valid, masks):
    residual = np.full(valid.shape, np.nan, np.float32)
    with np.load(folder/"errors.npz") as source:
        for key, mask in masks.items():
            values = source[key]
            seen = np.isfinite(residual[mask])
            if len(values) != seen.size or not np.array_equal(residual[mask][seen],values[seen]):
                raise ValueError(f"Archived region mismatch in {folder}/{key}")
            residual[mask] = values
    if not np.array_equal(np.isfinite(residual),valid):
        raise ValueError(f"Archived residuals do not cover evaluation support in {folder}")
    row = read(folder/"report.json")
    if row["inverse_pixels"] != int(valid.sum()) or not np.isclose(
            np.square(residual[valid],dtype=np.float64).sum(),row["inverse_sse"],rtol=1e-10):
        raise ValueError(f"Reconstructed unaligned SSE differs from archive at {folder}")
    return residual


def save_scale_inputs(output, scene, frame, predicted, valid):
    folder = output/"render-input"/scene
    folder.mkdir(parents=True,exist_ok=True)
    save_npz(folder/f"f{frame:03d}.npz", inverse_depth=predicted, valid=valid)


def analyze(output, *, arms=ARMS, archives=ARCHIVES):
    units = library_unit_paths("dev")
    if len(units)!=15:
        raise ValueError("Expected the registered set of 15 development scenes")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/"protocol.json",PROTOCOL)
    started = monotonic()
    results = {arm:dict(scenes={},rmse={},regions={}) for arm in arms}
    errors = defaultdict(list)
    totals = defaultdict(float)
    counts = defaultdict(int)
    for unit in units:
        scene = unit.name
        K, _ = cameras(unit)
        frames = []
        for frame in FRAMES:
            ref = reference(unit,scene,frame,K)
            valid = ref["valid"] & np.isfinite(ref["gt"]) & (ref["gt"]>0)
            masks = regions(scene,unit,ref,valid)
            truth = inverse(ref["gt"])
            frames.append((frame,truth,valid,masks))

        for arm in arms:
            frame_data = []
            for frame, truth, valid, masks in frames:
                folder = archived_frame(arm,scene,frame,archives=archives)
                residual = residual_from_archive(folder,valid,masks)
                predicted = truth + residual
                if (predicted[valid]<=0).any():
                    raise ValueError(f"Nonpositive reconstructed inverse depth in {arm}/{scene}/f{frame:03d}")
                ratio = truth[valid].astype(np.float64)/predicted[valid]
                scale = float(np.median(ratio))
                frame_data.append((frame,truth,valid,masks,residual,predicted,ratio,scale))
                if arm=="R6b":
                    save_scale_inputs(output,scene,frame,predicted,valid)
            scene_scale = float(np.median(np.concatenate([r[-2] for r in frame_data])))
            scale_list = [r[-1] for r in frame_data]
            frame_rows = []
            for frame,truth,valid,masks,residual,predicted,_,frame_scale in frame_data:
                row = dict(frame=frame,inverse_multiplier=frame_scale,
                           depth_multiplier=1/frame_scale,valid_pixels=int(valid.sum()),rmse={})
                counts[arm] += row["valid_pixels"]
                for mode, error in zip(MODES,(residual,predicted.astype(np.float64)*frame_scale-truth,
                                            predicted.astype(np.float64)*scene_scale-truth),strict=True):
                    sse = float(np.square(error[valid],dtype=np.float64).sum())
                    row["rmse"][mode] = float(np.sqrt(sse/row["valid_pixels"]))
                    totals[arm,mode] += sse
                    for region,mask in masks.items():
                        errors[arm,mode,region].append(error[mask].astype(np.float32))
                frame_rows.append(row)
            results[arm]["scenes"][scene] = dict(
                inverse_multiplier=scene_scale,depth_multiplier=1/scene_scale,
                frame_inverse_max_over_min=max(scale_list)/min(scale_list),frames=frame_rows)
        print("SCALE_ANALYSIS",scene,round(monotonic()-started,1),flush=True)

    for arm in arms:
        for mode in MODES:
            results[arm]["rmse"][mode] = float(np.sqrt(totals[arm,mode]/counts[arm]))
            results[arm]["regions"][mode] = {k:stats(errors.pop((arm,mode,k))) for k in REGION_NAMES}
        results[arm]["valid_pixels"] = counts[arm]
        ratios = [v["frame_inverse_max_over_min"] for v in results[arm]["scenes"].values()]
        results[arm]["temporal_scale_ratio"] = dict(median=float(np.median(ratios)),max=max(ratios))
    write_json(output/"geometry.json",results)


def recover_exterior(net, unit, frame, predicted, valid):
    from route3_ovg_1c import aligned_sample
    from route3_ovg_data import TRAIN_FRAMES
    from route3_v2data_da3_translation import rescaled_input
    from route3_v2data_prior_ablation import adapted

    item = ("B",unit.name,TRAIN_FRAMES.index(frame))
    original, _ = aligned_sample(item,"cuda")
    inputs = rescaled_input(adapted(original,item,"R6",ABLATION),item,PAIR)
    replay = net(inputs,protect_residual=True,render_heads=False)["inverse1"][0].cpu().numpy()
    if not np.allclose(replay[valid],predicted[valid],rtol=1e-6,atol=2e-7):
        raise ValueError(f"Frozen R6b replay differs from archived valid pixels in {unit.name}/{frame}")
    return np.where(valid,predicted,replay)


def optical_cases(unit,frame):
    saved = {a:read(archived_frame(a,unit.name,frame)/"report.json")["rows"] for a in ("A","R6b")}
    result = {}
    for row in saved["R6b"]:
        if row["fstop"]==1.4 and row["focus_mode"]=="P":
            result[row["case"]] = dict(unscaled=row)
    for row in saved["A"]:
        if row["fstop"]==1.4 and row["focus_mode"]=="P":
            result[row["case"]]["A"] = row
    if any(z["A"]["pixels"] != z["unscaled"]["pixels"] for z in result.values()):
        raise ValueError(f"Archived optical score support differs in {unit.name}/{frame}")
    return result


def render(output):
    import torch

    from route3_v2data_ffgs import aperture_image
    from route3_v2data_stage1_da3_farhyp_eval import load_net
    from route3_v2data_stage1_evaluate import p2_focus
    from route3_v2data_stage2_eval import f2_for
    from route3_v2data_stage3a import gpu_setup
    from src.aperture_renderer import aperture_disk
    from src.c1_bokehme import region_sse
    from src.ovg_optics import fixed_visible_surfels

    gpu_setup(dict(training=dict(max_process_gpu_gib=17)))
    geometry = read(output/"geometry.json")["R6b"]["scenes"]
    scaled = {}
    replayed = []
    net = None
    start = monotonic()
    with torch.inference_mode():
        for unit in library_unit_paths("dev"):
            scene = unit.name
            source_k,_ = cameras(unit)
            K = torch.as_tensor(source_k,device="cuda")
            offsets = aperture_disk(64,.05/(2*1.4),device="cuda",dtype=K.dtype)
            factor = geometry[scene]["inverse_multiplier"]
            scene_results = {}
            for frame in FRAMES:
                with np.load(output/"render-input"/scene/f"f{frame:03d}.npz") as cached:
                    rho, valid = cached["inverse_depth"],cached["valid"]
                if not valid.all():
                    if net is None:
                        net = load_net(PAIR,"R6b")
                    rho = recover_exterior(net,unit,frame,rho,valid)
                    replayed.append(dict(scene=scene,frame=frame,pixels=int((~valid).sum())))
                rgb = torch.as_tensor(observed_rgb(unit,frame),device="cuda").permute(2,0,1)[None]
                inputs = dict(K=K[None],rgb=rgb)
                depth = np.reciprocal(rho)
                aligned = depth/factor
                cloud = fixed_visible_surfels(dict(depth1=torch.as_tensor(aligned,device="cuda")[None]),inputs)
                uses = optical_cases(unit,frame)
                with np.load(PAIR/"optical-support"/scene/f"f{frame:03d}.npz") as support:
                    ids = {key.removesuffix("/subject") for key in support if key.endswith("/subject")
                           and key.removesuffix("/subject").endswith("-N1.4")}
                    if ids != uses.keys():
                        raise ValueError(f"Archived P cases do not match shared K64 masks in {scene}/{frame}")
                    for cid, row in sorted(uses.items()):
                        subject = support[f"{cid}/subject"]
                        prior = p2_focus(depth,subject)
                        focus = p2_focus(aligned,subject)
                        if not np.isclose(prior,row["unscaled"]["focus_m"],rtol=2e-6):
                            raise ValueError(f"Reconstructed unaligned focus differs in {scene}/{cid}")
                        fill = f2_for(unit,None,frame,inputs,focus,offsets, version="v1")
                        prediction = aperture_image(cloud,K,focus,offsets,fill)
                        score = region_sse(prediction,support[f"{cid}/truth"],support[f"{cid}/support"])
                        if score["pixels"] != row["unscaled"]["pixels"]:
                            raise ValueError(f"Scaled render lost pixels in {scene}/{cid}")
                        scene_results[cid] = dict(row, scene_aligned=dict(score,focus_m=focus))
                del cloud
                print("SCALE_K64",scene,frame,round(monotonic()-start,1),flush=True)
            scaled[scene] = scene_results
    write_json(output/"optics.json",dict(
        scenes=scaled,recovered_exterior_pixels=replayed,wall_seconds=monotonic()-start))


def optical_summary(optics):
    table = {}
    for region in OPTICAL_REGIONS:
        rows = {(scene,cid):v for scene,cases in optics["scenes"].items() for cid,v in cases.items()
                if v["unscaled"]["region"]==region}
        if len(rows)!={"near_in_focus":42,"far_recoverable":45}[region]:
            raise ValueError(f"Unexpected scored optics count for {region}")
        aligned = {k:v["scene_aligned"] for k,v in rows.items()}
        against_a = {k:v["A"] for k,v in rows.items()}
        unscaled = {k:v["unscaled"] for k,v in rows.items()}
        table[region] = dict(A=pool(against_a.values()),R6b_raw=pool(unscaled.values()),
                             R6b_scene_aligned=pool(aligned.values()),
                             aligned_vs_A=contrast(aligned,against_a),
                             aligned_vs_raw=contrast(aligned,unscaled))
    return table


def region_span(m):
    return "—" if m["p50"] is None else f"{m['p50']:.4f}／{m['p95']:.4f}"


def report(output):
    geometry = read(output/"geometry.json")
    optics = read(output/"optics.json")
    optical = optical_summary(optics)
    markdown = ["# DA3 尺度与深度形状诊断", "", "## 怎么读", "",
        "开发集 15 场，每场 f001、f030、f060。逆深度单位为 m⁻¹，RMSE 和分区绝对误差越小越好。",
        "对齐因子是有效像素的真值逆深度除以预测逆深度的中位数。逐场景因子用三帧的有效像素一起计算，"
        "逐帧因子的最大值除以最小值给出场景内的尺度变化幅度。",
        "光学沿用 f/1.4、K64、固定可见层、相同掩码和原 F2 缓存。"
        "只对 R6b 输出的可见几何作场景尺度校正，按校正后的深度重新计算 P 焦距。A 和原 R6b 光学数值来自存档。",
        "", "## 逆深度 RMSE 与分区误差", "",
        "| 组 | 对齐 | RMSE | 杆 p50／p95 | 缝 p50／p95 | 普通 p50／p95 | 边界 p50／p95 |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        g = geometry[arm]
        for mode,label in zip(MODES,("原始","逐帧","逐场景"),strict=True):
            buckets = " | ".join(region_span(g["regions"][mode][k]) for k in REGION_NAMES)
            markdown.append(f"| {arm} | {label} | {g['rmse'][mode]:.4f} | {buckets} |")
    markdown.extend(["", "## 对齐因子及跨帧变化", "",
        "| 组 | 场景 | f001 | f030 | f060 | 共用因子 | 跨帧最大／最小 |",
        "|---|---|---:|---:|---:|---:|---:|"])
    for arm in ARMS:
        for scene,row in geometry[arm]["scenes"].items():
            frames = " | ".join(f"{f['inverse_multiplier']:.4f}" for f in row["frames"])
            markdown.append(f"| {arm} | {scene} | {frames} | {row['inverse_multiplier']:.4f} "
                            f"| {row['frame_inverse_max_over_min']:.4f} |")
    markdown.extend(["", "## K64 光学", "",
        "| 区域 | 格数 | A | 原 R6b | 校正 R6b | 校正 R6b − A |",
        "|---|---:|---:|---:|---:|---:|"])
    for region,label in zip(OPTICAL_REGIONS,("近焦焦内","远焦可恢复区"),strict=True):
        m = optical[region]
        a, raw, aligned = (m[key]["psnr"] for key in ("A","R6b_raw","R6b_scene_aligned"))
        markdown.append(f"| {label} | {m['A']['cases']} | {a:.2f} | {raw:.2f} | {aligned:.2f} | {aligned-a:+.2f} |")
    rmse_a = geometry["A"]["rmse"]
    rmse_r6b = geometry["R6b"]["rmse"]
    remaining = {key:rmse_r6b[key]/rmse_a[key] for key in MODES}
    absorbed = {key:1-(rmse_r6b[key]/rmse_r6b["raw"])**2 for key in MODES[1:]}
    markdown.extend(["", f"为补齐 {len(optics['recovered_exterior_pixels'])} 帧的无标签区域，"
                     "仅用冻结的 R6b 权重恢复该区。有效区以及原始 P 焦距均与存档核对。",
                     "", "## 判读", "",
                     "按预定判据，校正后若接近 A，剩余误差主要由全局尺度说明。"
                     "若仍明显落后于 A，结果支持深度形状误差。",
                     f"逐场景对齐消掉 R6b 的 {absorbed['scene_aligned']:.1%} 逆深度 SSE。"
                     f"同样按场景对齐后，R6b 的 RMSE 为 {rmse_r6b['scene_aligned']:.4f}，"
                     f"A 为 {rmse_a['scene_aligned']:.4f} m⁻¹。"
                     f"剩余 RMSE 为 A 的 {remaining['scene_aligned']:.2f} 倍，"
                     f"逐帧对齐后仍为 A 的 {remaining['frame_aligned']:.2f} 倍。"
                     "残余形状误差支持重新设计自估位姿路线。"])
    (output/"汇总.md").write_text("\n".join(markdown)+"\n")
    result = dict(protocol=PROTOCOL,geometry=geometry,optical=optical,
                  R6b_over_A_rmse_ratio=remaining,R6b_removed_inverse_depth_sse_fraction=absorbed,
                  recovered_exterior_pixels=optics["recovered_exterior_pixels"],
                  optical_wall_seconds=optics["wall_seconds"])
    write_json(output/"summary.json",result)
    write_json(RECORD,result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("analyze","render","report"))
    parser.add_argument("--output",type=Path,default=OUT)
    args = parser.parse_args()
    {"analyze":analyze,"render":render,"report":report}[args.action](args.output)
