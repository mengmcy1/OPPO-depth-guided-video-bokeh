"""Diagnose archived DA3 translation, and refit its scale without truth."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

from route3_ovg_data import TRAIN_FRAMES
from route3_v2data_B_batch import write_json
from route3_v2data_B_inputs import cameras, library_unit_paths, observed_rgb, to_srgb8
from route3_v2data_da3_scale_diagnostic import inverse, reference
from route3_v2data_da3_scale_supplement import angles, scene_slug
from route3_v2data_da3_translation import destination, project_tracks, reprojection, track_pairs, tracks
from route3_v2data_ffgs_export import align_estimated_poses
from route3_v2data_prior_ablation import cache_dir, load_da3, read
from route3_v2data_stage1_da3_farhyp import ABLATION, OUT as PAIR, RECORD as PAIR_RECORD


OUT = PAIR.with_name("route3-v2data-da3-pose-correction-2026-12-01")
RECORD = PAIR_RECORD.with_name(OUT.name + ".json")
TARGETS = (1, 30, 60)
STEPS = (0.05, 8.0)
PIXEL_SCALE = 2.0
LOG_DEPTH_SCALE = np.log(1.1)
PROTOCOL = dict(
    scenes=15, frame_ids=list(TARGETS), training=False,
    fit_inputs="Only cached estimated DA3 depth, confidence, rotations, translations, and its own intrinsics, plus observed RGB.",
    correspondences="Adjacent RGB Shi–Tomasi/LK tracks, forward–backward consistency <=1 px, valid DA3 depth and confidence at both matched endpoints.",
    optimization="One positive translation multiplier per scene. Symmetric reprojection of both DA3 3D endpoints. "
                 "Optimize the mean sum of soft-L1 pixel reprojection (2px scale) and target log-depth consistency "
                 "(log(1.1) scale). Fit all pairs for inference. Independently fit even edges and measure odd edges.",
    scale_bounds=list(STEPS),
    inference="Change only the estimated translations for frozen A and R6b, relative to the self-estimated input condition. "
              "Both use the same estimated DA3 depth and confidence. The renderer retains sensor intrinsics and existing F2.",
    verdict="A with corrected estimated poses approaching A with provided poses supports translation calibration alone. "
            "A substantial gap motivates examining training changes.",
)


def dev_units():
    units = library_unit_paths("dev")
    if len(units) != 15:
        raise ValueError("Expected the registered 15 development scenes")
    return units


def camera_intrinsics(meta, estimated, shape):
    h, w = shape
    native_h, native_w = meta["native_shape"]
    intrinsics = estimated["predicted_K"].astype(np.float64).copy()
    intrinsics[:, :2] *= np.array([w / native_w, h / native_h])[None, :, None]
    return intrinsics


def observed_sequence(unit):
    folder = cache_dir(ABLATION, "B", unit.name)
    estimate = load_da3(folder / "estimated.npz")
    ids = list(estimate["indices"])
    if ids != list(range(len(TRAIN_FRAMES))):
        raise ValueError(f"DA3 frame indexes differ in {unit.name}")
    images = [to_srgb8(observed_rgb(unit, frame)) for frame in TRAIN_FRAMES]
    intrinsics = camera_intrinsics(read(folder / "estimated.json"), estimate, images[0].shape[:2])
    return estimate, images, intrinsics


def projected_endpoint(i, j, p, q, source_z, target_z, pose, K):
    point = np.column_stack((p, np.ones(len(p)))) @ np.linalg.inv(K[i]).T * source_z[:, None]
    point = point @ pose[i, :3, :3].T @ pose[j, :3, :3]
    move = (pose[i, :3, 3] - pose[j, :3, 3]) @ pose[j, :3, :3]
    return point @ K[j].T, move @ K[j].T, q, target_z


def symmetric_pairs(images, estimate, K):
    pose = estimate["pose"].astype(np.float64)
    pairs = []
    for i, (im, neighbor) in enumerate(zip(images[:-1], images[1:], strict=True)):
        j = i + 1
        p, q = tracks(im, neighbor)
        pi, pj = (np.rint(x).astype(np.int64).T for x in (p, q))
        zi = estimate["depth"][i, pi[1], pi[0]].astype(np.float64)
        zj = estimate["depth"][j, pj[1], pj[0]].astype(np.float64)
        ci = estimate["confidence"][i, pi[1], pi[0]]
        cj = estimate["confidence"][j, pj[1], pj[0]]
        good = np.isfinite(zi) & np.isfinite(zj) & (zi > 0) & (zj > 0) & (ci > 0) & (cj > 0)
        p, q, zi, zj = p[good] + .5, q[good] + .5, zi[good], zj[good]
        pairs.append((projected_endpoint(i, j, p, q, zi, zj, pose, K),
                      projected_endpoint(j, i, q, p, zj, zi, pose, K)))
    return pairs


def residuals(pairs, scale):
    pixels, depths = [], []
    for edge in pairs:
        for points, move, q, z in edge:
            target = points + scale * move
            in_front = target[:, 2] > 1e-5
            z_pred = np.maximum(target[:, 2], 1e-5)
            xy = target[:, :2] / z_pred[:, None]
            error = np.linalg.norm(xy - q, axis=1)
            pixels.append(np.where(in_front, np.minimum(error, 1e3), 1e3))
            depths.append(np.where(in_front, np.abs(np.log(z_pred / z)), 10.0))
    return np.concatenate(pixels), np.concatenate(depths)


def objective(pixels, depths):
    return float(np.mean(np.hypot(1., pixels / PIXEL_SCALE) - 1
                         + np.hypot(1., depths / LOG_DEPTH_SCALE) - 1))


def fit_scale(pairs):
    scales = np.geomspace(*STEPS, num=33)

    def loss(scale):
        return objective(*residuals(pairs, scale))

    losses = [loss(value) for value in scales]
    best = int(np.argmin(losses))
    bounds = scales[max(0, best-1)], scales[min(len(scales)-1, best+1)]
    optimum = minimize_scalar(loss, method="bounded", bounds=bounds, options={"xatol": 1e-4})
    return float(optimum.x if optimum.fun < losses[best] else scales[best])


def score_pairs(pairs, scale):
    p, d = residuals(pairs, scale)
    if not len(p) or not np.isfinite(p).all() or not np.isfinite(d).all():
        raise ValueError("No finite bidirectional DA3/RGB reprojection constraints")
    return dict(tracks_bidirectional=len(p), pixel_median=float(np.median(p)),
                log_depth_median=float(np.median(d)), objective=objective(p, d))


def calibrate_blind(output):
    """Fit from observed RGB and estimated caches, before loading labels or camera truth."""
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "protocol.json", PROTOCOL)
    cv2.setNumThreads(1)
    report = {}
    for unit in dev_units():
        estimate, rgbs, intrinsics = observed_sequence(unit)
        pairs = symmetric_pairs(rgbs, estimate, intrinsics)
        train, held = pairs[::2], pairs[1::2]
        crossval = fit_scale(train)
        scale = fit_scale(pairs)
        report[unit.name] = dict(
            multiplier=scale, trained_split_multiplier=crossval,
            held_at_one=score_pairs(held, 1.), held_after_fit=score_pairs(held, crossval),
            full_at_one=score_pairs(pairs, 1.), full_after_fit=score_pairs(pairs, scale),
            paired_depth_matches=[len(edge[0][0]) for edge in pairs])
        print("BLIND_SCALE", unit.name, round(scale, 6), flush=True)
    write_json(output / "blind-scales.json", report)


def target_depth(unit, frame, K):
    ref = reference(unit, unit.name, frame, K)
    truth = inverse(ref["gt"])
    valid = ref["valid"] & (truth > 0)
    return ref, truth, valid


def depth_gauge(unit, estimate, K):
    ratios, frame_scales = [], []
    for frame in TARGETS:
        _, truth, valid = target_depth(unit, frame, K)
        i = TRAIN_FRAMES.index(frame)
        raw = inverse(estimate["depth"][i])
        support = valid & (raw > 0) & (estimate["confidence"][i] > 0)
        relative = truth[support].astype(np.float64) / raw[support]
        ratios.append(relative)
        frame_scales.append(dict(frame=frame, z_da3_over_gt=float(np.median(relative)),
                                 pixels=int(relative.size), eval_pixels=int(valid.sum())))
    vals = [r["z_da3_over_gt"] for r in frame_scales]
    return dict(scene_scale=float(np.median(np.concatenate(ratios))), frames=frame_scales,
                max_over_min=max(vals) / min(vals))


def old_fit_debug(groups, values):
    measurements = {}
    for key, scale in values.items():
        on_train = reprojection(groups[::2], scale)
        on_held = reprojection(groups[1::2], scale)
        measurements[key] = dict(
            multiplier=scale, fit_objective=float(np.mean(2*(np.hypot(1, on_train)-1))),
            held_median_px=float(np.median(on_held)))
    return measurements


def dev006_poses(unit, predicted, gt, K, rotation, scale, old_scale):
    p = predicted[:, :3, :3]
    q = gt[:, :3, :3]
    dt = np.diff(predicted[:, :3, 3], axis=0)
    dg = np.diff(gt[:, :3, 3], axis=0)
    pred_local = np.einsum("bi,bij->bj", dt, p[:-1])
    gt_local = np.einsum("bi,bij->bj", dg, q[:-1])
    local_rot_pred = p[:-1].transpose(0, 2, 1) @ p[1:]
    local_rot_gt = q[:-1].transpose(0, 2, 1) @ q[1:]
    world_angle, local_angle = angles(dt @ rotation.T, dg), angles(pred_local, gt_local)
    rot_error = Rotation.from_matrix(local_rot_gt.transpose(0, 2, 1) @ local_rot_pred).magnitude()
    gt_turn = Rotation.from_matrix(local_rot_gt).magnitude()
    fitted_rotation_error = Rotation.from_matrix(q.transpose(0, 2, 1) @ rotation @ p).magnitude()
    lengths = np.linalg.norm(dg, axis=1)
    native_ratio = np.linalg.norm(dt, axis=1) / lengths
    steps = [dict(prev=TRAIN_FRAMES[i], frame=TRAIN_FRAMES[i+1], gt_baseline_m=float(lengths[i]),
                  local_direction_error_deg=float(local_angle[i]), world_direction_error_deg=float(world_angle[i]),
                  native_length_ratio=float(native_ratio[i]), r6b_length_ratio=float(native_ratio[i]*old_scale),
                  sim3_length_ratio=float(native_ratio[i]*scale),
                  rotation_error_deg=float(np.degrees(rot_error[i])), gt_turn_deg=float(np.degrees(gt_turn[i])),
                  aligned_absolute_rotation_error_deg=float(np.degrees(fitted_rotation_error[i+1])))
             for i in range(len(lengths))]
    ref, _, valid = target_depth(unit, 30, K)
    z = float(np.median(ref["gt"][valid]))
    return dict(steps=steps, f001_aligned_absolute_rotation_error_deg=float(np.degrees(fitted_rotation_error[0])),
                gt_path_m=float(lengths.sum()), gt_endpoint_m=float(np.linalg.norm(gt[-1,:3,3]-gt[0,:3,3])),
                gt_baseline_median_m=float(np.median(lengths)), median_scene_depth_m=z,
                gt_turn_median_deg=float(np.median(np.degrees(gt_turn))),
                translation_proxy_px=float(K[0,0]*np.median(np.linalg.norm(gt_local[:,:2], axis=1))/z),
                rotation_proxy_px=float(K[0,0]*np.median(gt_turn)))


def audit(output):
    blind = read(output / "blind-scales.json")
    report = {}
    motion = {}
    for unit in dev_units():
        K, poses = cameras(unit)
        estimate = load_da3(cache_dir(ABLATION, "B", unit.name) / "estimated.npz")
        predicted = estimate["pose"].astype(np.float64)
        gt = poses[np.array(TRAIN_FRAMES)-1].astype(np.float64)
        (sim3, rotation, _, residual), _ = align_estimated_poses(predicted, gt)
        gauge = depth_gauge(unit, estimate, K)
        old = read(destination(PAIR, "B", unit.name))
        used = old["sensor"]["used_scale"]
        report[unit.name] = dict(
            archived_sensor=old["sensor"], archived_da3_intrinsics=old["predicted_intrinsics"],
            sim3_metric_scale=sim3, sim3_camera_center_rmse_m=residual, old_over_sim3=used/sim3,
            raw_da3_depth=gauge, sim3_in_da3_depth_units=sim3*gauge["scene_scale"],
            old_over_depth_gauge_sim3=used/(sim3*gauge["scene_scale"]), blind=blind[unit.name])
        if scene_slug(unit.name) == "006":
            motion = dev006_poses(unit, predicted, gt, K, rotation, sim3, used)
    extreme = sorted(report, key=lambda name: -abs(np.log(report[name]["old_over_sim3"])))[:3]
    for unit in dev_units():
        if unit.name not in extreme:
            continue
        est, images, da_k = observed_sequence(unit)
        sensor_k, _ = cameras(unit)
        entry = report[unit.name]
        values = dict(old_used=entry["archived_sensor"]["used_scale"],
                      old_fit=entry["archived_sensor"]["fitted_scale"],
                      metric_sim3=entry["sim3_metric_scale"],
                      depth_gauge_sim3=entry["sim3_in_da3_depth_units"],
                      blind=entry["blind"]["multiplier"])
        correspondences = track_pairs(images, est)
        entry["replayed_old_pixel_loss"] = {
            name: old_fit_debug(project_tracks(correspondences, est["pose"], Ks), values)
            for name, Ks in (("sensor", np.repeat(sensor_k[None], len(images), axis=0)), ("da3", da_k))}
    write_json(output / "audit.json", dict(scenes=report, largest_ratio_deviations=extreme, dev006_motion=motion))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("calibrate", "audit"))
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    {"calibrate":calibrate_blind, "audit":audit}[args.action](args.output)
