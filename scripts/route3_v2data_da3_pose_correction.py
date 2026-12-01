"""Frozen DA3 pose-scale inference and development-set reporting."""
import argparse
from pathlib import Path

import numpy as np
import torch

import route3_v2data_prior_metrics as metrics
from route3_ovg_data import TRAIN_FRAMES
from route3_v2data_B_batch import write_json
from route3_v2data_B_inputs import cameras
from route3_v2data_da3_pose_audit import OUT, PAIR, PROTOCOL, RECORD, TARGETS, dev_units
from route3_v2data_da3_scale_diagnostic import (
    ABLATION, ARCHIVES, REGION_NAMES, analyze, archived_frame, inverse, reference,
    region_span, regions, residual_from_archive,
)
from route3_v2data_da3_scale_supplement import scene_slug
from route3_v2data_prior_ablation import adapted, neighbor_ids, read
from route3_v2data_stage1_da3_farhyp_eval import load_net
from route3_v2data_stage1_evaluate import development_cases


CORRECTED = {"A_blind": "A", "R6b_blind": "R6b"}
BASELINES = ("A", "R6b")
REGIONS = ("near_in_focus", "far_recoverable")
PROBE_DIR = "dev006-probes-depth-head"


def set_scale(sample, scale):
    scaled = {}
    for key in ("pose", "neighbor_pose"):
        pose = sample[key].clone()
        pose[..., :3, 3] *= scale
        scaled[key] = pose
    return dict(sample, **scaled)


def dev_jobs():
    for unit in dev_units():
        cases = [r for r in development_cases(unit) if r["fstop"] == 1.4]
        for frame in TARGETS:
            yield "development", unit.name, frame, unit, None, [r for r in cases if r["frame"] == frame]


def with_oracle_poses(sample, item, unit, gauge):
    """Dev006-only input replacement in the estimated depth gauge."""
    tier, key, index = item
    _, poses = cameras(unit)
    aligned = []
    for i in [index, *neighbor_ids(tier, key, index)]:
        pose = poses[TRAIN_FRAMES[i]-1].copy()
        pose[:3, 3] *= gauge
        aligned.append(pose)
    return dict(sample, pose=sample["pose"].new_tensor(np.stack(aligned[:1])),
                neighbor_pose=sample["neighbor_pose"].new_tensor(np.stack(aligned[1:])[None]))


def zero_primary_residual(_module, _inputs, logits):
    result = logits.clone()
    result[:, 0] = 0
    return result


def dev006_probe(net, item, unit, frame, estimated, blind, truth, valid, masks, known_old):
    source = set_scale(estimated, known_old["archived_sensor"]["used_scale"])
    old = net(source, protect_residual=True, render_heads=False)
    rho_old = old["inverse1"][0].cpu().numpy()
    saved = residual_from_archive(archived_frame("R6b", unit.name, frame), valid, masks)
    if not np.allclose(rho_old[valid] - truth[valid], saved[valid], rtol=1e-5, atol=1e-6):
        raise ValueError("Dev006 frozen R6b replay differs from its original archive")
    no_views = dict(source, neighbors=source["neighbors"][:, :0])
    oracle = with_oracle_poses(source, item, unit, known_old["raw_da3_depth"]["scene_scale"])
    variations = {"no_local_cost": no_views, "oracle_full_poses": oracle}
    rho = {
        "raw_fused_prior": old["fused_depth"][0].reciprocal().cpu().numpy(),
        "old_output": rho_old,
        "blind_output": blind["inverse1"][0].cpu().numpy(),
        **{key: net(value, protect_residual=True, render_heads=False)["inverse1"][0].cpu().numpy()
           for key, value in variations.items()},
    }
    hook = net.geometry.register_forward_hook(zero_primary_residual)
    try:
        for name, sample in (("zero_depth_head", source), ("zero_depth_head_and_cost", no_views)):
            rho[name] = net(sample, protect_residual=True, render_heads=False)["inverse1"][0].cpu().numpy()
    finally:
        hook.remove()
    known = estimated["prior_conf"][0, 1].cpu().numpy() > 0
    return dict(frame=frame, truth=truth, valid=valid, prior_valid=known, **rho)


@torch.inference_mode()
def evaluate(output):
    from route3_v2data_stage3a import gpu_setup

    gpu_setup(dict(training=dict(max_process_gpu_gib=17)))
    torch.set_num_threads(2)
    blind = read(output / "blind-scales.json")
    audit = read(output / "audit.json")["scenes"]
    for arm, source in CORRECTED.items():
        net = load_net(PAIR, source).requires_grad_(False)
        for job in dev_jobs():
            _, scene, frame, unit, _, _ = job
            probe_path = output / PROBE_DIR / f"f{frame:03d}.npz"
            check = source == "R6b" and scene_slug(scene) == "006"
            dest = output / "evaluation" / arm / scene / f"f{frame:03d}" / "report.json"
            if dest.is_file() and (not check or probe_path.is_file()):
                continue
            if not (PAIR / "optical-support" / scene / f"f{frame:03d}.npz").is_file():
                raise FileNotFoundError("Existing optical support is required")
            data = metrics.area_data(job, PAIR)
            item, observed, _, ref, valid, masks, _, _ = data
            estimated = adapted(observed, item, "R6", ABLATION)
            scaled = set_scale(estimated, blind[scene]["multiplier"])
            prediction = net(scaled, protect_residual=True, render_heads=False)
            if check and not probe_path.is_file():
                probes = dev006_probe(net, item, unit, frame, estimated, prediction,
                                      inverse(ref["gt"]), valid, masks, audit[scene])
                metrics.save_npz(probe_path, **probes)
            if not dest.is_file():
                metrics.evaluate_job(net, arm, job, output, data, prediction=prediction,
                                     panel=False, focus_modes=("P",))
            print("BLIND_SCALE_EVAL", arm, scene, frame, flush=True)
        del net
        torch.cuda.empty_cache()


def scene006_probe_metrics(output):
    variables = ("raw_fused_prior", "old_output", "no_local_cost", "oracle_full_poses", "blind_output",
                 "zero_depth_head", "zero_depth_head_and_cost")
    records = []
    for f in TARGETS:
        with np.load(output / PROBE_DIR / f"f{f:03d}.npz") as data:
            records.append({k: data[k] for k in data.files})
    results = {}
    for key in variables:
        value = {}
        for tag in ("valid", "valid_with_prior", "valid_without_prior"):
            masks = [r["valid"] if tag=="valid" else r["valid"] &
                     (r["prior_valid"] if tag=="valid_with_prior" else ~r["prior_valid"]) for r in records]
            truth = np.concatenate([r["truth"][m] for r,m in zip(records,masks,strict=True)]).astype(np.float64)
            pred = np.concatenate([r[key][m] for r,m in zip(records,masks,strict=True)]).astype(np.float64)
            if not len(pred):
                continue
            scale = float(np.median(truth / pred))
            value[tag] = dict(pixels=len(pred), rmse=float(np.sqrt(np.mean((pred-truth)**2))),
                              sse=float(np.sum((pred-truth)**2)),
                              aligned_rmse=float(np.sqrt(np.mean((pred*scale-truth)**2))),
                              inverse_multiplier=scale)
        results[key] = value
    # Use one full-support scale for the attribution of old aligned SSE.
    rate = results["old_output"]["valid"]["inverse_multiplier"]
    sse_valid = sum(np.square((r["old_output"].astype(np.float64)*rate-r["truth"])[r["valid"]]).sum() for r in records)
    sse_missing = sum(np.square((r["old_output"].astype(np.float64)*rate-r["truth"])[r["valid"] & ~r["prior_valid"]]).sum()
                      for r in records)
    return dict(arms=results, missing_prior_aligned_sse_fraction=float(sse_missing/sse_valid))


def dev006_figure(output, scene):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font_manager.fontManager.addfont(font)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    unit = next(p for p in dev_units() if p.name == scene)
    K, _ = cameras(unit)
    ref = reference(unit, scene, 30, K)
    gt = inverse(ref["gt"])
    valid = ref["valid"] & (gt > 0)
    masks = regions(scene, unit, ref, valid)
    path = PAIR.with_name("route3-v2data-da3-scale-supplement-2026-12-01")/"summary.json"
    geometry = read(path)["geometry"]
    previous = read(path.parent / "r5-geometry/geometry.json")
    scale_original = read(PAIR.with_name("route3-v2data-da3-scale-diagnostic-2026-12-01") / "geometry.json")
    baselines = {"R5": previous["R5"], "R6b": scale_original["R6b"]}
    if not np.isclose(geometry["R5"]["rmse"]["scene_aligned"], baselines["R5"]["rmse"]["scene_aligned"]):
        raise ValueError("R5 scale receipt changed")
    estimates = {"GT": gt}
    for arm in ("R5", "R6b"):
        estimate = gt + residual_from_archive(archived_frame(arm, scene, 30), valid, masks)
        estimates[arm] = estimate * baselines[arm]["scenes"][scene]["inverse_multiplier"]
    view = [np.where(valid, value, np.nan) for value in estimates.values()]
    err = [np.abs(x - view[0]) for x in view]
    depth_top = max(float(np.nanquantile(x, .995)) for x in view)
    err_top = max(float(np.nanquantile(x, .995)) for x in err)
    fig, ax = plt.subplots(2, 3, figsize=(11, 7.6), layout="constrained")
    for i, (names, images, cmap, high) in enumerate((("逆深度", view, "viridis", depth_top),
                                                     ("绝对误差", err, "inferno", err_top))):
        for a, key, picture in zip(ax[i], estimates, images, strict=True):
            display = a.imshow(picture, vmin=0, vmax=high, cmap=cmap)
            a.set_title(f"{key} · {names}")
            a.set_axis_off()
        fig.colorbar(display, ax=list(ax[i]), extend="max", shrink=.92, pad=.025).set_label(r"$\mathrm{m}^{-1}$")
    fig.suptitle("dev006 f030 · 原有检查点，逐场景尺度对齐")
    filename = "dev006-f030-inverse-depth.png"
    fig.savefig(output / filename, dpi=150)
    plt.close(fig)
    return filename


def geometry_tables(output):
    previous = PAIR.with_name("route3-v2data-da3-scale-diagnostic-2026-12-01")
    sources = {arm: output for arm in CORRECTED}
    analyze(output / "geometry", arms=CORRECTED, archives=dict(ARCHIVES, **sources))
    baseline = read(previous / "geometry.json")
    geometry = {a: baseline[a] for a in BASELINES}
    geometry.update(read(output / "geometry/geometry.json"))
    stable = {entry["valid_pixels"] for entry in geometry.values()}
    if len(stable) != 1 or any(len(r["scenes"]) != 15 for r in geometry.values()):
        raise ValueError("The diagnostic arms must cover identical geometry support")
    return geometry


def optics_tables(output):
    parents = dict(ARCHIVES, **{arm: output for arm in CORRECTED})
    rows = {}
    for arm in (*BASELINES, *CORRECTED):
        rows[arm] = {}
        for _, scene, frame, _, _, _ in dev_jobs():
            report = read(archived_frame(arm, scene, frame, archives=parents) / "report.json")
            rows[arm].update({(scene, r["case"]):r for r in report["rows"] if r["fstop"] == 1.4
                              and r["focus_mode"] == "P"})
    anchor = rows["A"]
    tables = {}
    for arm, results in rows.items():
        if set(anchor) != set(results) or any(results[k]["pixels"] != a["pixels"] for k,a in anchor.items()):
            raise ValueError(f"Optical support changed for {arm}")
        tables[arm] = {}
        for region in REGIONS:
            table = [r for r in results.values() if r["region"] == region]
            tables[arm][region] = metrics.pool(table)
    return tables


def fmt(x, count=3):
    return "—" if x is None else f"{x:.{count}f}"


def write_report(output):
    audit = read(output / "audit.json")
    scene006 = next(n for n in audit["scenes"] if scene_slug(n) == "006")
    geometry = geometry_tables(output)
    optics = optics_tables(output)
    probe = scene006_probe_metrics(output)
    image = dev006_figure(output, scene006)
    improved = {
        key: sum(r["blind"]["held_after_fit"][key] < r["blind"]["held_at_one"][key]
                 for r in audit["scenes"].values())
        for key in ("objective", "pixel_median", "log_depth_median")
    }
    deltas = {
        arm: {region: optics[arm][region]["psnr"] - optics[base][region]["psnr"]
              for region in REGIONS} for arm, base in CORRECTED.items()
    }
    summary = dict(protocol=PROTOCOL, archived_audit=audit, optics=optics, dev006_probes=probe,
                   blind_holdout_improved_scenes=improved, optical_deltas_db_vs_source=deltas,
                   dev006_figure=image, geometry={a: {k:v for k,v in r.items() if k!="scenes"} for a,r in geometry.items()})
    write_json(output / "summary.json", summary)
    write_json(RECORD, summary)

    lines = [
        "# DA3 平移校准核查与零训练推理", "", "## 怎么读", "",
        "开发表共 15 场 × 3 帧。逆深度单位为 m⁻¹，RMSE 和绝对误差越小越好。"
        "逐场景对齐沿用真值／预测逆深度比的中位数。K64 PSNR 越大越好。",
        "盲校准使用估计 DA3 内参、旋转、平移、深度和置信度，以及相邻 RGB。"
        "它用两端深度对同一 RGB 跟踪点作双向重投影，拟合全场景单一平移倍率。"
        "目标为像素误差和目标对数深度误差的 soft-L1 相加，归一化量分别为 2 px 与 log(1.1)。"
        "用全轨迹拟合正式倍率，并另做交替帧对拟合与留出验证。"
        "所有真值相机尺度以及 dev006 真值位姿替换属于诊断，正式倍率和两组正式推理均取盲校准结果。",
        "A 给定位姿使用给定相机条件下的 DA3 深度，A 修正自估位姿和两行 R6b 使用自估条件下的 DA3 深度。"
        "同一自估条件下，R6b 两行只换平移倍率。",
        "", "## 原校准对照", "",
        "原 calibrate_window 在相邻 RGB 上用 Shi–Tomasi 检出至多 600 个点，再用金字塔 LK 跟踪。"
        "保留前后向误差至多 1 px 且来源 DA3 深度和置信度有效的对应点。"
        "反投影只用来源帧深度，拟合目标只看目标图像的像素误差，沿交替帧对拟合与留出。"
        "旧倍率在 0.25–4 内最小化 2·(sqrt(1+e²)−1) 的均值。留出中位像素误差须改善至少 0.1 px 且至少 5%，否则用 1。"
        "R6b 实际使用传感器内参拟合的倍率。DA3 预测内参另存为对照。",
        "原始深度尺度为 DA3 深度／真值深度的合并中位数，漂移为三帧 max/min。"
        "乘上深度尺度的 Sim(3) 提供 DA3 深度单位内的诊断尺度。",
        "", "| 场景 | R6b 倍率 | 真值 Sim(3) | R6b／Sim(3) | DA3 原始深度尺度 | 深度漂移 | 深度单位内 Sim(3) | 盲倍率 | 盲留出损失前／后 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for scene, v in audit["scenes"].items():
        b = v["blind"]
        old, new = [b[k]["objective"] for k in ("held_at_one", "held_after_fit")]
        values = (v["archived_sensor"]["used_scale"], v["sim3_metric_scale"], v["old_over_sim3"],
                  v["raw_da3_depth"]["scene_scale"], v["raw_da3_depth"]["max_over_min"],
                  v["sim3_in_da3_depth_units"], b["multiplier"])
        lines.append("| " + " | ".join([f"dev{scene_slug(scene)}", *map(fmt,values), f"{old:.3f}／{new:.3f}"]) + " |")
    lines.extend(["", "### 原倍率／真值 Sim(3) 偏离最大的三场", "",
                  "按绝对对数比排序。像素代价区分拟合值、留出判定和深度单位差异。",
                  "", "| 场景 | 旧拟合与接受 | R6b／深度单位 Sim(3) | 传感器拟合旧值／米制 Sim(3)／深度单位 Sim(3) | 留出旧值／米制 Sim(3)／深度单位 Sim(3) px | DA3 内参拟合／采用 |",
                  "|---|---|---:|---:|---:|---:|"])
    for scene in audit["largest_ratio_deviations"]:
        v = audit["scenes"][scene]
        sensor = v["archived_sensor"]
        n = v["archived_da3_intrinsics"]
        comps = v["replayed_old_pixel_loss"]["sensor"]
        keys = ("old_used","metric_sim3","depth_gauge_sim3")
        lines.append(f"| dev{scene_slug(scene)} | {fmt(sensor['fitted_scale'])}，{'接受' if sensor['accepted'] else '留出拒绝'} "
                     f"| {fmt(v['old_over_depth_gauge_sim3'])} | "
                     + "／".join(fmt(comps[k]["fit_objective"]) for k in keys)
                     + " | " + "／".join(fmt(comps[k]["held_median_px"]) for k in keys)
                     + f" | {fmt(n['fitted_scale'])}／{fmt(n['used_scale'])} |")
    lines.extend(["",
                  "dev005 的旧拟合压到 0.25 下界，留出接受。换算到 DA3 深度单位后的 Sim(3) 倍率仍会增大旧目标的拟合和留出误差。"
                  "盲拟合同样停在 0.05 下界，该场倍率缺乏稳定解的证据。",
                  "dev000 的旧拟合接近 1，留出误差略升，实际回退到 1。深度单位内的 Sim(3) 超出旧搜索上界，留出误差也更大。",
                  "dev001 的旧拟合解在区间内部，留出接受。深度单位换算解释了大部分差异，剩余部分与目标函数、内参有关。"
                  "改用 DA3 内参重放旧拟合，倍率由 1.665 变为 1.379。",
                  "dev002 的米制 Sim(3) 为 3.834，换到 DA3 深度单位后为 1.242，接近旧倍率 1.327 和盲倍率 1.245。"
                  "dev004 换算后为 0.312，旧倍率为 0.706，仍差 2.26 倍。",
                  f"盲校准留出中，联合目标改善 {improved['objective']}/15 场，"
                  f"像素中位误差改善 {improved['pixel_median']}/15 场，"
                  f"对数深度中位误差改善 {improved['log_depth_median']}/15 场。",
                  "", "## dev006 位移和空间残差", ""])
    motion = audit["dev006_motion"]
    lines.append(f"真值相邻基线中位数 {motion['gt_baseline_median_m']:.4f} m，"
                 f"路径 {motion['gt_path_m']:.4f} m，首尾 {motion['gt_endpoint_m']:.4f} m，"
                 f"目标帧场景深度中位数 {motion['median_scene_depth_m']:.3f} m。"
                 f"按中位深度近似，平移视差 {motion['translation_proxy_px']:.2f} px，"
                 f"旋转量折合 {motion['rotation_proxy_px']:.2f} px。该窗口为有可测视差的小基线运动。"
                 f"Sim(3) 对齐后 f001 的绝对旋转误差为 {motion['f001_aligned_absolute_rotation_error_deg']:.2f}°。")
    lines.extend(["", "| 帧对 | 基线 m | 局部／世界方向误差 ° | 原生／R6b／Sim(3) 长度比 | 相对转角误差 ° | 全局对齐后该帧旋转误差 ° |",
                  "|---|---:|---:|---:|---:|---:|"])
    for x in motion["steps"]:
        lines.append(f"| f{x['prev']:03d}→f{x['frame']:03d} | {fmt(x['gt_baseline_m'],4)} | "
                     f"{fmt(x['local_direction_error_deg'])}／{fmt(x['world_direction_error_deg'])} | "
                     f"{fmt(x['native_length_ratio'])}／{fmt(x['r6b_length_ratio'])}／{fmt(x['sim3_length_ratio'])} | "
                     f"{fmt(x['rotation_error_deg'])} | {fmt(x['aligned_absolute_rotation_error_deg'])} |")
    lines.extend(["", f"[dev006 f030 相同色标逆深度及误差图]({image})", "",
        "图中 R6b 在主体内大幅高估逆深度，轮廓也有外溢。R5 的误差集中在轮廓和右下角小块。",
        "以下为冻结 R6b 的三帧探针，各臂保持原 DA3 先验。真值位姿换算到估计深度的量纲，仅供本节诊断。"
        "zero_depth_head 仅将前层乘性逆深度修正置零，保留网络其余输出和局部多视角代价。",
        "", "| dev006 探针 | 原始 RMSE | 场景对齐 RMSE | 有原先验像素的对齐 RMSE | 缺先验像素的对齐 RMSE |",
        "|---|---:|---:|---:|---:|"])
    for arm, result in probe["arms"].items():
        main = result["valid"]
        other = [result.get(k,{}).get("aligned_rmse") for k in ("valid_with_prior","valid_without_prior")]
        lines.append("| " + " | ".join([arm,fmt(main["rmse"],4),fmt(main["aligned_rmse"],4),*(fmt(v,4) for v in other)]) + " |")
    lines.append(f"原 R6b 在无 DA3 先验的像素上产生 {probe['missing_prior_aligned_sse_fraction']:.1%} 的 dev006 对齐 SSE。")
    lines.append("dev006 的对齐形状误差主要由学习到的前层乘性修正放大。保留局部代价、关闭该修正后，"
                 f"对齐 RMSE 为 {probe['arms']['zero_depth_head']['valid']['aligned_rmse']:.4f} m⁻¹。"
                 "只关闭局部代价或只替换位姿时，主体误差仍然很大。")
    lines.extend(["", "## 冻结权重推理 · 开发集", "",
        "| 组 | 原始 RMSE | 逐场景对齐 RMSE | P 近焦 dB | P 远焦 dB |",
        "|---|---:|---:|---:|---:|"])
    for arm, g in geometry.items():
        values = [fmt(g["rmse"][m],4) for m in ("raw","scene_aligned")]
        values += [fmt(optics[arm][k]["psnr"],2) for k in REGIONS]
        lines.append("| " + " | ".join([arm,*values]) + " |")
    lines.extend(["", "| 组 | 尺度 | 杆 p50／p95 | 缝 p50／p95 | 普通 p50／p95 | 边界 p50／p95 |",
                  "|---|---|---:|---:|---:|---:|"])
    for arm, g in geometry.items():
        for mode,label in (("raw","原始"),("scene_aligned","逐场景对齐")):
            lines.append("| " + " | ".join([arm,label,*(region_span(g["regions"][mode][k]) for k in REGION_NAMES)]) + " |")
    lines.extend(["", "## 预定判读", "",
        "A 权重加修正自估位姿若接近 A 给定位姿，结果支持仅校准平移尺度。若仍有明显差距，再考虑训练改动。",
        f"实测 A 的逐场景对齐 RMSE 接近给定位姿结果，原始 RMSE 仍为给定位姿的 "
        f"{geometry['A_blind']['rmse']['raw']/geometry['A']['rmse']['raw']:.2f} 倍，"
        f"P 近／远焦相差 {deltas['A_blind']['near_in_focus']:+.2f}／{deltas['A_blind']['far_recoverable']:+.2f} dB。"
        f"R6b 换倍率后 P 近／远焦差为 {deltas['R6b_blind']['near_in_focus']:+.2f}／"
        f"{deltas['R6b_blind']['far_recoverable']:+.2f} dB。"
        "单一平移倍率未能恢复给定位姿下的光学表现，符合预定判读中继续检查训练改动的分支。"])
    (output / "汇总.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("evaluate","report"))
    cli.add_argument("--output", type=Path, default=OUT)
    parsed = cli.parse_args()
    {"evaluate":evaluate, "report":write_report}[parsed.action](parsed.output)
