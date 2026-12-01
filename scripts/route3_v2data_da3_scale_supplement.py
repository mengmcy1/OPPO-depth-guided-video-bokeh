"""Compare DA3 scale-aligned residuals and archived camera motion on CPU."""
import argparse
from pathlib import Path

import numpy as np

from route3_ovg_data import TRAIN_FRAMES
from route3_v2data_B_batch import write_json
from route3_v2data_B_inputs import cameras, library_unit_paths
from route3_v2data_da3_scale_diagnostic import (
    ABLATION, MODES, OUT as ORIGINAL, PAIR, RECORD as ORIGINAL_RECORD, REGION_NAMES,
    analyze, archived_frame, inverse, read, reference, region_span, regions, residual_from_archive,
)
from route3_v2data_da3_translation import destination
from route3_v2data_ffgs_export import align_estimated_poses
from route3_v2data_prior_ablation import cache_dir, load_da3


OUT = ORIGINAL.with_name("route3-v2data-da3-scale-supplement-2026-12-01")
RECORD = ORIGINAL_RECORD.with_name(OUT.name + ".json")
SHORT_ARMS = ("R5", "R6", "R6b")
SSE_ARMS = ("R5", "R6b", "A")
FOCUS = ("002", "004", "005")
TARGET_FRAMES = (1, 30, 60)
REGISTRATION = {
    "development_scenes": 15,
    "diagnostic_frames": list(TARGET_FRAMES),
    "training": False,
    "criterion": [
        "If scale-aligned R6b approaches scale-aligned R5, the difference from A mainly reflects training duration; proceed with the A schedule for R6b in a later experiment.",
        "If scale-aligned R6b remains clearly worse than R5, the self-estimated pose setting harms depth shape; locate the affected scenes before choosing the next design.",
    ],
    "calibration": "Median GT/predicted inverse depth as in 1ac5361, with the same geometry evaluation masks.",
    "translation": "Consecutive archived DA3 observations. Compare each displacement in its own left camera's axes, and in a common world after a single existing scene Sim(3). Ratios are DA3 translation length divided by ground truth.",
    "prior_depth": "Unmodified cached DA3 axial depth on the shared, valid inverse-depth evaluation mask.",
}


def scene_slug(scene):
    return scene.split("-")[1]


def scene_sse(geometry):
    by_arm = {}
    for arm in SSE_ARMS:
        scores = {}
        for scene, row in geometry[arm]["scenes"].items():
            pixels = sum(frame["valid_pixels"] for frame in row["frames"])
            sse = sum(frame["rmse"]["scene_aligned"] ** 2 * frame["valid_pixels"] for frame in row["frames"])
            scores[scene] = dict(
                pixels=pixels, sse=sse, max_over_min=row["frame_inverse_max_over_min"])
        total = sum(r["sse"] for r in scores.values())
        n = sum(r["pixels"] for r in scores.values())
        if not np.isclose(total, geometry[arm]["rmse"]["scene_aligned"] ** 2 * n, rtol=1e-12):
            raise ValueError(f"Scene SSE does not reconstruct the pooled RMSE for {arm}")
        for item in scores.values():
            item["share"] = item["sse"] / total
        by_arm[arm] = scores
    return by_arm


def angles(a, b):
    length_product = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    cosine = np.sum(a * b, axis=-1) / length_product
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def pose_and_prior(unit, geometry):
    scene = unit.name
    K, true_trajectory = cameras(unit)
    source = cache_dir(ABLATION, "B", scene)
    estimated = load_da3(source / "estimated.npz")
    provided = load_da3(source / "provided.npz")
    frames = [TRAIN_FRAMES[i] for i in estimated["indices"]]
    if frames != list(TRAIN_FRAMES) or not np.array_equal(estimated["indices"], provided["indices"]):
        raise ValueError(f"DA3 poses and depth frame ids are inconsistent in {scene}")
    pos = {frame: index for index, frame in enumerate(frames)}
    pred_pose = estimated["pose"].astype(np.float64)
    gt_pose = true_trajectory[np.array(frames) - 1].astype(np.float64)
    (sim3, rotation, _, residual), _ = align_estimated_poses(pred_pose, gt_pose)
    calibrated = read(destination(PAIR, "B", scene))["sensor"]["used_scale"]
    pred_v = np.diff(pred_pose[:, :3, 3], axis=0)
    gt_v = np.diff(gt_pose[:, :3, 3], axis=0)
    pred_d, gt_d = (np.linalg.norm(t, axis=-1) for t in (pred_v, gt_v))
    if min(pred_d.min(), gt_d.min()) <= 1e-9:
        raise ValueError(f"Zero adjacent camera baseline in {scene}")

    def camera_displacement(v, p):
        return np.einsum("bi,bij->bj", v, p[:-1, :3, :3])

    local = angles(camera_displacement(pred_v, pred_pose), camera_displacement(gt_v, gt_pose))
    world = angles(pred_v @ rotation.T, gt_v)
    raw_length = pred_d / gt_d
    translations = [
        dict(from_frame=start, to_frame=end, local_direction_deg=float(local[i]),
             sim3_world_direction_deg=float(world[i]), native_length_ratio=float(raw_length[i]),
             r6b_length_ratio=float(calibrated * raw_length[i]),
             sim3_length_ratio=float(sim3 * raw_length[i]), gt_length_m=float(gt_d[i]))
        for i, (start, end) in enumerate(zip(frames[:-1], frames[1:], strict=True))
    ]

    priors = []
    for frame in TARGET_FRAMES:
        ref = reference(unit, scene, frame, K)
        truth = inverse(ref["gt"])
        p = pos[frame]
        masks = [np.isfinite(d["depth"][p]) & (d["depth"][p] > 0) & (d["confidence"][p] > 0)
                 for d in (estimated, provided)]
        valid = ref["valid"] & (truth > 0)
        support = valid & masks[0] & masks[1]
        if not support.any():
            raise ValueError(f"No common valid DA3 depth in {scene}/f{frame:03d}")
        priors.append(dict(frame=frame, pixels=int(support.sum()), evaluation_pixels=int(valid.sum()),
             estimated=float(np.median(truth[support].astype(np.float64) / inverse(estimated["depth"][p])[support])),
             provided=float(np.median(truth[support].astype(np.float64) / inverse(provided["depth"][p])[support]))))
    prior_drift = {}
    for key in ("estimated", "provided"):
        values = [entry[key] for entry in priors]
        prior_drift[key] = max(values) / min(values)

    return dict(translations=translations, scene_pose_scale=sim3, scene_pose_residual_m=residual,
                r6b_translation_multiplier=calibrated, raw_depth_scales=priors,
                raw_depth_max_over_min=prior_drift,
                result_depth_max_over_min={arm:geometry[arm]["scenes"][scene]["frame_inverse_max_over_min"]
                                           for arm in SSE_ARMS})


def rod_figure(output, unit, geometry):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font_manager.fontManager.addfont(font)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()

    scene, frame = unit.name, 30
    K, _ = cameras(unit)
    ref = reference(unit, scene, frame, K)
    truth = inverse(ref["gt"])
    valid = ref["valid"] & (truth > 0)
    masks = regions(scene, unit, ref, valid)
    with np.load(unit / "labels/scene-geometry.npz") as scene_data:
        wall_id, = scene_data["object_ids"][scene_data["object_names"] == "background_wall"]
    rod, wall = masks["rod"], masks["gap"] & (ref["object_id"] == wall_id)
    rho = {"GT": truth}
    for arm in ("A", "R6b"):
        raw = truth + residual_from_archive(archived_frame(arm, scene, frame), valid, masks)
        rho[arm] = raw * geometry[arm]["scenes"][scene]["inverse_multiplier"]

    ratios = {}
    for label, depth in rho.items():
        z_rod, z_wall = (float(np.median(1.0 / depth[m])) for m in (rod, wall))
        ratios[label] = dict(rod_m=z_rod, wall_m=z_wall, rod_over_wall=z_rod / z_wall)
    for item in ratios.values():
        for key in ("rod_m", "wall_m", "rod_over_wall"):
            item[f"{key}_over_gt"] = item[key] / ratios["GT"][key]

    fig = plt.figure(figsize=(13, 5.7))
    grid = fig.add_gridspec(2, 3, height_ratios=(4, 1))
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    fig.subplots_adjust(left=.035, right=.9, bottom=.08, top=.9, hspace=.14, wspace=.055)
    yy, xx = np.where(rod)
    crop = np.s_[max(0, yy.min()-12):yy.max()+13, max(0, xx.min()-12):xx.max()+13]
    high = max(float(np.quantile(v[valid], .995)) for v in rho.values())
    labels = ("真值", "A · 逐场景对齐", "R6b · 逐场景对齐")
    for label, ax, panel in zip(labels, axes, rho.values(), strict=True):
        image = ax.imshow(np.where(valid, panel, np.nan)[crop], cmap="viridis", vmin=0, vmax=high)
        ax.set_title(label)
        ax.set_axis_off()
    color = fig.colorbar(image, ax=axes, fraction=.035, pad=.025, extend="max")
    color.set_label(r"逆深度 ($\mathrm{m}^{-1}$)")
    ax = fig.add_axes((.05, .02, .84, .16))
    ax.set_axis_off()
    table = ax.table(
        colLabels=["组", "杆深／GT", "墙深／GT", "杆／墙深度比", "杆墙比／GT"],
        cellText=[[key, *(f"{row[column]:.3f}" for column in
                        ("rod_m_over_gt", "wall_m_over_gt", "rod_over_wall", "rod_over_wall_over_gt"))]
                  for key, row in ratios.items()],
        cellLoc="center", loc="upper center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.2)
    fig.suptitle("dev005 f030 · 同一裁块，背景墙仅取杆间标为墙体的像素")
    path = output / "dev005-f030-rod-wall.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return dict(image=path.name, rod_pixels=int(rod.sum()), wall_pixels=int(wall.sum()), ratios=ratios)


def markdown(result):
    g, sse, motion = (result[k] for k in ("geometry", "aligned_scene_sse", "camera_and_prior"))
    scene_rows = sse["R6b"]
    worst = result["largest_r6b_sse_scene"]
    omit = result["rmse_excluding_largest_r6b_sse_scene"]
    lines = [
        "# DA3 自估位姿的同训练量残差对照", "", "## 怎么读", "",
        "R5、R6、R6b 都用 10k 总步数配方。A 使用 30k 每阶段的完整配方。",
        "误差单位 m⁻¹。逐帧或逐场景对齐采用旧诊断的真值逆深度／预测逆深度中位数。"
        "每个场景的 SSE 占比以本组对齐后的汇总 SSE 为分母。跨帧比为 f001、f030、f060 对齐因子的最大值除以最小值。",
        "相机平移按 DA3 归档相邻输入的有序位移计算。局部方向在各自起始相机坐标系比较，"
        "世界方向先用一套全场景相似变换对齐坐标。长度比大于 1 表示该位移比真值长。"
        "原生列保留 DA3 自身尺度，R6b 列乘原校准倍率，Sim(3) 列用全场景拟合的单一尺度。f001 为起始帧。",
        "", "## 10k 同训练量对照", "",
        "| 组 | 对齐 | RMSE | 杆 p50／p95 | 缝 p50／p95 | 普通 p50／p95 | 边界 p50／p95 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for arm in SHORT_ARMS:
        for mode, label in zip(MODES, ("原始", "逐帧", "逐场景"), strict=True):
            fields = [region_span(g[arm]["regions"][mode][k]) for k in REGION_NAMES]
            lines.append("| " + " | ".join([arm, label, f"{g[arm]['rmse'][mode]:.4f}", *fields]) + " |")
    lines.extend(["", "## 逐场景残差与尺度漂移", "",
        "| 场景 | R5 SSE 占比 | R5 max/min | R6b SSE 占比 | R6b max/min | A SSE 占比 | A max/min |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for scene in scene_rows:
        cells = [f"dev{scene_slug(scene)}"]
        for arm in SSE_ARMS:
            row = sse[arm][scene]
            cells.extend([f"{row['share']:.2%}", f"{row['max_over_min']:.3f}"])
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["",
        f"dev002、004、005 合计占 R6b SSE 的 {result['focus_sse_share']['R6b']:.1%}。"
        f"dev{scene_slug(worst)} 单场占 {scene_rows[worst]['share']:.1%}，尺度比 {scene_rows[worst]['max_over_min']:.3f}。"
        f"作为集中度核查，去掉该场后 R6b／R5 的场景对齐 RMSE 为 {omit['R6b']:.4f}／{omit['R5']:.4f} m⁻¹。",
        "", "## 相机与原始深度尺度", "",
        "| 场景 | DA3 原始估计深度 max/min | DA3 给定位姿深度 max/min | R6b 输出 max/min | 局部方向最大误差 | Sim(3) 长度比范围 |",
        "|---|---:|---:|---:|---:|---:|"])
    for scene, row in motion.items():
        values = row["translations"]
        length = [v["sim3_length_ratio"] for v in values]
        prior = row["raw_depth_max_over_min"]
        lines.append(f"| dev{scene_slug(scene)} | {prior['estimated']:.3f} | {prior['provided']:.3f} | "
                     f"{row['result_depth_max_over_min']['R6b']:.3f} | "
                     f"{max(v['local_direction_deg'] for v in values):.1f}° | {min(length):.3f}–{max(length):.3f} |")
    lines.extend(["",
        "三个场景的 DA3 原始估计深度，全局帧尺度在交给后端之前较稳定。较大的尺度漂移出现在 R6b 输出，"
        "同时自估相机的位移方向和长度存在随帧变化的误差。"
        "这些观测将漂移定位到后续多视角深度处理。位姿与先验空间形状各自的贡献仍待隔离。"])
    for scene, row in motion.items():
        lines.extend(["", f"### dev{scene_slug(scene)} 逐帧有序平移", "",
                      f"R6b 使用的原校准倍率 {row['r6b_translation_multiplier']:.4f}，共同坐标系相似变换尺度 {row['scene_pose_scale']:.4f}。",
                      "",
                      "| 帧对 | 局部方向误差 ° | 世界方向误差 ° | 原生长度比 | R6b 长度比 | Sim(3) 长度比 |",
                      "|---|---:|---:|---:|---:|---:|"])
        for item in row["translations"]:
            key = f"f{item['from_frame']:03d} → f{item['to_frame']:03d}"
            values = [f"{item[k]:.3f}" for k in ("local_direction_deg", "sim3_world_direction_deg",
                         "native_length_ratio", "r6b_length_ratio", "sim3_length_ratio")]
            lines.append("| " + " | ".join([key, *values]) + " |")
    rod = result["rod_wall_dev005"]
    b = rod["ratios"]["R6b"]
    raw = g["R6b"]["regions"]["raw"]["rod"]["p50"]
    aligned = g["R6b"]["regions"]["scene_aligned"]["rod"]["p50"]
    lines.extend(["", "## dev005 f030 细杆与背景墙", "",
        f"沿用 {rod['rod_pixels']:,} 个杆像素，背景墙取杆间 {rod['wall_pixels']:,} 个墙体像素。"
        f"R6b 的杆深和墙深分别为真值的 {b['rod_m_over_gt']:.2f} 和 {b['wall_m_over_gt']:.2f} 倍，"
        f"杆／墙深度比是真值的 {b['rod_over_wall_over_gt']:.2f} 倍。"
        f"全开发集杆误差 p50 从 {raw:.3f} 升到 {aligned:.3f} m⁻¹。",
        "", f"[同色标逆深度与前景杆、背景墙深度比]({rod['image']})",
        "", "## 预定判读", "",
        "同训练量下，场景对齐后接近 R5 则将差距主要归于训练量。明显差于 R5 则支持自估位姿设置下的形状受损。",
        f"R6b／R5 的逐场景 RMSE 比为 {result['r6b_over_r5_aligned_rmse']['scene_aligned']:.2f}。"
        "结果符合第二项，先定位场景和输入误差。"])
    return "\n".join(lines) + "\n"


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "protocol.json", REGISTRATION)
    r5 = output / "r5-geometry"
    if not (r5 / "geometry.json").is_file():
        analyze(r5, arms=("R5",))
    geometry = dict(read(ORIGINAL / "geometry.json"), **read(r5 / "geometry.json"))
    units = {scene_slug(unit.name): unit for unit in library_unit_paths("dev")}
    if len(units) != 15 or len({row["valid_pixels"] for row in geometry.values()}) != 1:
        raise ValueError("The four runs must cover the same development support")
    sse = scene_sse(geometry)
    worst = max(sse["R6b"], key=lambda scene: sse["R6b"][scene]["sse"])
    sensitivity = {}
    for arm in SSE_ARMS:
        rest = [value for scene, value in sse[arm].items() if scene != worst]
        sensitivity[arm] = float(np.sqrt(sum(r["sse"] for r in rest) / sum(r["pixels"] for r in rest)))
    result = dict(
        protocol=REGISTRATION, geometry=geometry, aligned_scene_sse=sse,
        largest_r6b_sse_scene=worst, rmse_excluding_largest_r6b_sse_scene=sensitivity,
        focus_sse_share={a: sum(sse[a][units[slug].name]["share"] for slug in FOCUS) for a in SSE_ARMS},
        r6b_over_r5_aligned_rmse={m: geometry["R6b"]["rmse"][m] / geometry["R5"]["rmse"][m] for m in MODES[1:]},
        camera_and_prior={units[slug].name: pose_and_prior(units[slug], geometry) for slug in FOCUS},
        rod_wall_dev005=rod_figure(output, units["005"], geometry),
    )
    write_json(output / "summary.json", result)
    concise_geometry = {arm: {k: v for k, v in row.items() if k != "scenes"}
                       for arm, row in geometry.items()}
    write_json(RECORD, dict(result, geometry=concise_geometry))
    (output / "汇总.md").write_text(markdown(result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    run(cli.parse_args().output)
