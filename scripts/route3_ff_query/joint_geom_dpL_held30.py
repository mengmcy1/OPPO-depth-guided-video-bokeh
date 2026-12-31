"""P2 official DP2 L verification on held-30 (30 internal validation units of B-v2 training):
  - prepare : runs official frozen Depth Pro 2 L (dpL) + blind SAM 2.1 bidirectional tracking
              across 25 frames (f018..f042, center index 12 = f030), identical to Track A of the
              frozen sealed evaluation protocol, saving into a new derived directory.
  - run     : builds official frozen 25-frame `flat` and `net70` clips (ShutterPlate +
              ExposureQuery evidence-20261224 + give_back + repair_layers + ReliefNet 0.7 + Steady),
              then runs:
                1. f030 keyframe 2x2 ablation (flat_cam vs net70_cam x flat_opt vs net70_opt)
                   at unified reference aperture UNIT_RADIUS=6.4px, 90 steps (15/30/45/60/90)
                   + diagnostic GT camera geometry error on f030;
                2. Full clip-level refine_clip 2x2 (stride=4, doubt<=0.2, >=2 keyframes, UNIT_RADIUS=6.4px,
                   bidirectional carry) comparing A_clip/B_clip/C_clip/D_clip;
                3. ReliefNet `gate_diagnostic` under official DP2 L with scipy average-rank Spearman.

Strictly read-only with respect to frozen src/ code (eeced1e) and never touches the sealed test set.
"""

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.stats import rankdata
from torch.nn import functional as F

from src.ff_alpha import distance as signed_distance
from src.ff_background_store import agreement, pixels
from src.ff_disparity import RADIUS as CONTROL_STRENGTH
from src.ff_exposure_query import ExposureQuery
from src.ff_joint_motion import _warp_depth_change, lens_frames
from src.ff_layer_repair import repair_layers
from src.ff_motion_ownership import give_back, neighbours
from src.ff_near import NearLayer
from src.ff_parallax import RATE, SPREAD, STEEP, fit, left_out, mismatch, offset, rectify, verdict
from src.ff_quadrature import pupil
from src.ff_query_flow import raw_flow, source_indices, stream_banks
from src.ff_query_inference import RADIUS as UNIT_RADIUS
from src.ff_query_inference import layers, predict, restore
from src.ff_query_observations import sensor_channels
from src.ff_rack_near import use_blocker
from src.ff_relief import MODEST, ReliefNet, Steady, apply as raise_front, measured, predict as predict_relief
from src.ff_shutter import ShutterPlate
from src.ff_video_io import dump
from src.ff_video_models import dp2_disparity, load_dp2, load_raft, sammodel

from .assets import DEFAULT
from .relief_inputs import predictor as sam_image_predictor
from .relief_inputs import prompts as actor_prompts
from .sealed_eval_ours import load_zones, render_shot, score_image
from .sealed_prepare_inputs import (
    CENTER,
    FRAMES,
    compute_meta_and_zones,
    load_clip_rgb,
    safe_lens_profile,
    track_bidirectional_mask,
)
from src.ff_video_priors import quantize

RELIEF_WEIGHTS = Path("models/ours/relief/soft17-20261224/relief.pt")
PARTS_DEPTH = ("front", "back")
CHECKPOINTS = (15, 30, 45, 60, 90)


def clone_layers(sc):
    return replace(sc, **{k: getattr(sc, k).detach().clone().float() for k in ("fg", "bg", "alpha", "d", "gs")})


def held30_names(split_path: Path):
    sets = json.loads(split_path.read_text())
    hold = sets["validation"]
    if len(hold) != 30:
        raise ValueError(f"Expected 30 held-out dev units, got {len(hold)}")
    return hold


@torch.inference_mode()
def cmd_prepare(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    names = held30_names(args.split)[args.start : args.stop : args.step]
    third_party = args.third_party
    os.environ["SAM_BUNDLE"] = str(third_party / "ext-sam2-20261216")
    dp_net, dp_trans, _ = load_dp2("dpL", dp_root=third_party / "ext-depthpro2")
    sam_img = sam_image_predictor()
    sam_vid = sammodel(bundle=third_party / "ext-sam2-20261216")

    t0 = time.monotonic()
    for idx, name in enumerate(names, 1):
        unit = args.data / "units/training" / name
        dest = args.inputs_root / name
        if (dest / "meta.json").is_file() and (dest / "masks_ctrl.npy").is_file() and (dest / "dpL_25.npy").is_file():
            print(f"[SKIP] {name}", flush=True)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        rgb = load_clip_rgb(unit)
        np.save(dest / "rgb_25.npy", rgb)
        q = quantize(dp2_disparity(dp_net, dp_trans, rgb))
        np.save(dest / "dpL_25.npy", q)

        with np.load(unit / "labels/f030-pinhole.npz") as z:
            actor = z["foreground_alpha"].astype(np.float32) > 0.98
        pts, box = actor_prompts(actor)
        sam_img.set_image(np.ascontiguousarray(rgb[CENTER]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            found, rank, _ = sam_img.predict(
                pts if len(pts) else None,
                np.ones(len(pts), np.int32) if len(pts) else None,
                box=box,
                multimask_output=True,
            )
        mask_f030 = (found[int(np.argmax(rank))] > 0).astype(bool)
        if not mask_f030.any():
            mask_f030 = (found[int(np.argmax([f.sum() for f in found]))] > 0).astype(bool)

        masks = track_bidirectional_mask(sam_vid, rgb, mask_f030, dest)
        np.save(dest / "masks_ctrl.npy", masks)

        profile, near_curve, end_val, prof_fb = safe_lens_profile(q, masks)
        np.savez_compressed(dest / "profile_ctrl.npz", profile=profile, near=near_curve, end=np.float32(end_val))

        meta, zones = compute_meta_and_zones(unit, mask_f030)
        meta["profile_fallback"] = prof_fb
        meta["mask_clip_fg_frac"] = float(masks.mean())
        meta["disparity_source"] = "official_DP2_L"
        meta["mask_protocol"] = "blind_SAM2.1_bidirectional_25f (GT box + <=5 interior pts on f030 -> SAM argmax rank)"
        np.savez_compressed(dest / "zones.npz", **zones)
        dump(dest / "meta.json", meta)
        print(
            f"[dpL-prep {idx}/{len(names)}] {name[9:12]} sam_iou={meta['sam_f030_iou']:.3f} "
            f"span={meta['span']:.2f}px gf={meta['gauge_fallback']} pf={prof_fb} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )


def analytic_true_views_25(meta, unit: Path, centre):
    """Exact diagnostic GT camera plane & pupil offset for clip indices 0..24 (FRAMES[i]) relative to CENTER."""
    lens = float(meta["lens"])
    offset_g, strength_g, top_g, floor_g, gap_g = (
        float(meta["offset"]),
        float(meta["strength"]),
        float(meta["top"]),
        float(meta["floor"]),
        float(meta["gap"]),
    )
    a = (offset_g + strength_g * floor_g) / lens
    b = (strength_g * gap_g) / lens
    with np.load(unit / "labels/scene-geometry.npz") as z:
        cameras = np.linalg.inv(z["camera_c2w_opencv"])
        k = z["intrinsics"]
    half = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    inv_half, inv_k = np.linalg.inv(half), np.linalg.inv(k)
    f_center = FRAMES[CENTER]
    inv_c0 = np.linalg.inv(cameras[f_center - 1])
    truth = {}
    for idx, f_num in enumerate(FRAMES):
        if idx == CENTER:
            continue
        m = cameras[f_num - 1] @ inv_c0
        plane = inv_half @ k @ (m[:3, :3] + np.outer(m[:3, 3], [0.0, 0.0, 1.0]) * a) @ inv_k @ half
        direction = inv_half @ (k @ m[:3, 3] * b)
        sc = float(plane[2, 2])
        plane, direction = plane / sc, direction / sc
        truth[idx] = (plane, offset(plane, direction, centre))
    return truth


def _plane_reproj_err(h_est, h_true, size=512, grid_n=16):
    xs = np.linspace(16.0, size - 17.0, grid_n)
    yy, xx = np.meshgrid(xs, xs, indexing="ij")
    pts = np.stack([xx.ravel(), yy.ravel(), np.ones(grid_n * grid_n)], axis=1)
    q1 = pts @ h_est.T
    q1 = q1[:, :2] / q1[:, 2:3]
    q2 = pts @ h_true.T
    q2 = q2[:, :2] / q2[:, 2:3]
    return float(np.linalg.norm(q1 - q2, axis=1).mean())


def camera_err_stats(used, truth, span):
    if not used:
        return None
    pe, he, prel, pover = [], [], [], []
    for idx, h_est, p_est in used:
        if idx not in truth:
            continue
        h_true, p_true = truth[idx]
        e = float(np.linalg.norm(np.asarray(p_est) - np.asarray(p_true)))
        bt = float(np.linalg.norm(p_true))
        pe.append(e)
        prel.append(e / max(bt, 1e-6))
        pover.append(e / max(span, 1e-6))
        he.append(_plane_reproj_err(h_est, h_true))
    if not pe:
        return None
    return {
        "n": len(pe),
        "pupil_err_px_mean": round(float(np.mean(pe)), 4),
        "pupil_err_px_median": round(float(np.median(pe)), 4),
        "pupil_err_rel_mean": round(float(np.mean(prel)), 4),
        "pupil_err_over_span_mean": round(float(np.mean(pover)), 4),
        "plane_err_px_mean": round(float(np.mean(he)), 4),
    }


def fit_depth_trace(scene, views, distance, *, steps=90, prior=0.01, noise=0.012, seed=0, checkpoints=CHECKPOINTS):
    torch.manual_seed(seed)
    h, w = scene.alpha.shape[-2:]
    near = torch.ones_like(distance)
    region = torch.ones((h, w), device=scene.alpha.device, dtype=torch.float32)
    deep = torch.ones_like(scene.alpha)
    area = (near > 0).float().mean()
    v = {
        k: torch.zeros(1, 1, h // STEEP[k][1], w // STEEP[k][1], device=scene.alpha.device, requires_grad=True)
        for k in PARTS_DEPTH
    }
    opt = torch.optim.Adam([dict(params=[v[k]], lr=RATE[k]) for k in PARTS_DEPTH], betas=(0.9, 0.99))

    def build():
        get = lambda k: F.interpolate(v[k], (h, w), mode="bilinear", align_corners=False)
        front = scene.d[:, :1] + near * get("front")
        back = torch.minimum(scene.d[:, 1:] + near * deep * get("back"), torch.maximum(front - 0.02, scene.d[:, 1:]))
        return replace(scene, d=torch.cat([front, back], 1))

    def cost():
        total = 0.0
        for k in PARTS_DEPTH:
            q, n = STEEP[k]
            total = total + v[k].square().mean() / SPREAD[k] ** 2 + (
                v[k].diff(dim=-1).square().mean() + v[k].diff(dim=-2).square().mean()
            ) / (q * n) ** 2
        return total / area

    train = [u for i, u in enumerate(views) if i % 4 != 1]
    before = left_out(scene, views, distance, whole=True)
    snaps, times = {}, {}
    t0 = time.monotonic()
    for st in range(1, steps + 1):
        sc_cur = build()
        chosen = torch.randperm(len(train))[:3]
        loss = sum(mismatch(sc_cur, train[i], region, noise) for i in chosen) / len(chosen) + prior * cost()
        opt.zero_grad()
        loss.backward()
        opt.step()
        for g in opt.param_groups:
            g["lr"] *= 0.985
        if st in checkpoints:
            with torch.no_grad():
                snaps[st] = clone_layers(build())
                times[st] = time.monotonic() - t0
    final = snaps[steps]
    b_v, a_v = verdict(before, left_out(final, views, distance, whole=True))
    return snaps, times, float(b_v), float(a_v)


def _safe_spearman(a, b):
    if len(a) < 10 or np.unique(a).size <= 1 or np.unique(b).size <= 1:
        return None
    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return None
    ra, rb = rankdata(a, method="average"), rankdata(b, method="average")
    r = float(np.corrcoef(ra, rb)[0, 1])
    return r if np.isfinite(r) else None


def dpL_gate_diag(unit: Path, meta, dist_hw, h_prior, h_net, gate):
    with np.load(unit / "labels/f030-pinhole.npz") as z:
        d_m = z["depth_axial_m"].astype(np.float64)
        valid = z["valid"] & z["center_visible"] & (d_m > 0.05) & np.isfinite(d_m)
        fg = z["foreground_alpha"].astype(np.float32)
    z0 = np.divide(float(meta["lens"]), d_m, out=np.zeros_like(d_m), where=valid)
    z_norm = (z0 - float(meta["offset"])) / float(meta["strength"])
    true_h = (z_norm - float(meta["top"])) / float(meta["gap"])
    solid = (fg > 0.98) & valid
    m = solid & (dist_hw.cpu().numpy() > 2.5)
    if m.sum() < 50:
        m = solid
    g = gate[0, 0].cpu().numpy()[m].astype(np.float64)
    th = true_h[m].astype(np.float64)
    rh = h_prior[0, 0].cpu().numpy()[m].astype(np.float64)
    nh = (MODEST * h_net[0, 0]).cpu().numpy()[m].astype(np.float64)
    ep, en, ef = np.abs(rh - th), np.abs(nh - th), np.abs(th)
    return {
        "n_pixels": int(m.sum()),
        "gate_is_constant": bool(np.unique(g).size <= 1 or np.std(g) < 1e-12),
        "gate_mean": round(float(g.mean()), 4),
        "mae_flat": round(float(ef.mean()), 4),
        "mae_prior": round(float(ep.mean()), 4),
        "mae_net70": round(float(en.mean()), 4),
        "spearman_gate_vs_err_prior": _safe_spearman(g, ep),
        "spearman_gate_vs_err_net70": _safe_spearman(g, en),
        "spearman_gate_vs_abs_true": _safe_spearman(g, ef),
    }


def cmd_run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)

    plate = restore(ShutterPlate(), DEFAULT / "plate.pt")
    query = restore(ExposureQuery(), DEFAULT / "motion.pt")
    query.match_exposure = True
    near_net = restore(NearLayer(), DEFAULT / "near.pt")
    near_net.skip_own_rim = True
    relief = restore(ReliefNet(), RELIEF_WEIGHTS)
    raft, raft_trans = load_raft()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")

    names = held30_names(args.split)[args.start : args.stop : args.step]
    out_dir = args.out_root / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()

    for idx, name in enumerate(names, 1):
        t0 = time.monotonic()
        out_json = out_dir / f"{name}.json"
        if out_json.is_file():
            print(f"[SKIP] {name}", flush=True)
            continue

        unit = args.data / "units/training" / name
        inp_dir = args.inputs_root / name
        meta = json.loads((inp_dir / "meta.json").read_text())
        rgb = np.load(inp_dir / "rgb_25.npy")
        q = np.load(inp_dir / "dpL_25.npy")
        masks = np.load(inp_dir / "masks_ctrl.npy")
        with np.load(inp_dir / "profile_ctrl.npz") as pz:
            profile = pz["profile"]
            near_curve = pz["near"]

        # Cycles optical GT from cached batch optics.npy (indices 0=near f/1.4, 2=far f/1.4)
        opt_arr = np.load(args.batch / "batch" / name / "optics.npy")
        gt_imgs = {
            "near": torch.as_tensor(opt_arr[:, :, :3].copy(), device="cuda").permute(2, 0, 1).float() / 255.0,
            "far": torch.as_tensor(opt_arr[:, :, 6:9].copy(), device="cuda").permute(2, 0, 1).float() / 255.0,
        }
        zones = load_zones(inp_dir)
        occ, _ = use_blocker(profile, masks, near_curve)
        steady = Steady((raft, raft_trans))

        flat_scenes, net70_scenes = [], []
        f030_gate_info = None
        with torch.no_grad():
            for j, bank, *fields in stream_banks(
                rgb, q.astype(np.float32) / 255.0, masks, raft, raft_trans,
                reuse=True, compact=False, with_flow=True,
            ):
                x = rgb[j]
                guide = profile[j].astype(np.float32) / 255.0
                ref = predict(
                    plate, x[:, :, ::-1].copy(), masks[j], guide, float(near_curve[j]),
                    0.8 * CONTROL_STRENGTH, blocker=near_net if occ else None,
                )
                sensors = np.concatenate(sensor_channels(x, masks[j], q[j]), axis=2)
                signal = torch.as_tensor(sensors, device="cuda").permute(2, 0, 1)[None]
                base = layers(ref)
                current = query(base, signal, bank)[0]

                field = torch.as_tensor(signed_distance(masks[j]).clip(-120, 120), device="cuda")[None, None].float()
                near_nb = neighbours(rgb, masks, source_indices(j, len(rgb)), fields[0])
                signed = 0.8 * CONTROL_STRENGTH * (
                    torch.as_tensor(guide, device="cuda")[None, None].float() - float(near_curve[j])
                )
                current = give_back(current, field, bank, *near_nb, signed)[0]
                current = repair_layers(current, field, UNIT_RADIUS, bank)
                # Strip blocker for clean 2-layer depth refinement evaluation if present (record occ flag)
                flat_j = clone_layers(replace(current, blocker=None))

                shown = torch.as_tensor(x.copy(), device="cuda").permute(2, 0, 1)[None].float() / 255.0
                h_raw, gate_j = predict_relief(relief, current, shown, signed, field, UNIT_RADIUS, UNIT_RADIUS)
                h_smooth = MODEST * steady(x, h_raw, field)
                net70_j = clone_layers(replace(raise_front(current, h_smooth), blocker=None))

                flat_scenes.append(flat_j)
                net70_scenes.append(net70_j)
                if j == CENTER:
                    h_pr = measured(signed, field, UNIT_RADIUS)[2][:, :1]
                    f030_gate_info = dpL_gate_diag(unit, meta, field[0, 0], h_pr, h_raw, gate_j)

        def eval_scene(sc):
            out = {}
            for shot in ("near", "far"):
                fg_val, rad = meta["command"][shot]
                im = render_shot(sc, fg_val, rad, disk, use_prefilter=True)
                out[shot] = score_image(im, gt_imgs[shot], zones[shot])
            return out

        base_scores = {
            "flat": eval_scene(flat_scenes[CENTER]),
            "net70": eval_scene(net70_scenes[CENTER]),
        }

        # Precompute pictures & distances across all 25 frames for stride=4 keyframes (includes CENTER=12!)
        n = len(rgb)
        keyframes = sorted(set(range(0, n, 4)) | {n - 1})
        assert CENTER in keyframes
        cuda_im = lambda v: torch.as_tensor(v.copy(), device="cuda").permute(2, 0, 1).float() / 255.0
        pictures = {j: cuda_im(rgb[j]) for j in range(n)}
        uv = pixels(512, 512, "cuda")
        dists = {j: torch.as_tensor(signed_distance(masks[j]), device="cuda").float() for j in range(n)}

        # Solve cameras at all 7 keyframes for BOTH flat_cam and net70_cam using official UNIT_RADIUS=6.4px
        kf_solved = {"flat_cam": {}, "net70_cam": {}}
        f030_cam_info = {}
        f030_views = {}
        f030_used_raw = {}
        centre_f030 = (dists[CENTER].abs() < 4).nonzero().double().mean(0).cpu().numpy()[::-1]
        truth_f030 = analytic_true_views_25(meta, unit, centre_f030)

        for k in keyframes:
            others = [i for i in range(n) if i != k]
            with torch.no_grad():
                flows_raw = raw_flow(raft, raft_trans, rgb[k], rgb[others], pairs=2)
                f_map, w_map = {}, {}
                for i, (fwd, bwd) in zip(others, flows_raw):
                    fd, bd = fwd.double(), bwd.double()
                    f_map[i] = fd
                    w_map[i] = agreement(pictures[k], pictures[i], fd, bd, uv)
                del flows_raw

            for cam_key, sc_list in (("flat_cam", flat_scenes), ("net70_cam", net70_scenes)):
                tc = time.monotonic()
                with torch.no_grad():
                    used, doubt = lens_frames(sc_list[k], dists[k], k, pictures, f_map, w_map, UNIT_RADIUS)
                t_cam = time.monotonic() - tc
                d_val = float(doubt) if doubt is not None and np.isfinite(doubt) else None
                ok_geo = (d_val is not None) and (d_val <= 0.2) and (len(used) >= 4)
                kf_solved[cam_key][k] = {
                    "used": used,
                    "frames": [int(v[0]) for v in used],
                    "doubt": d_val,
                    "ok_geo": bool(ok_geo),
                    "cam_time_s": round(t_cam, 3),
                }
                if k == CENTER:
                    f030_used_raw[cam_key] = used
                    f030_cam_info[cam_key] = {
                        "k_ap": len(used),
                        "frames": [int(v[0]) for v in used],
                        "doubt": d_val,
                        "ok_geo": bool(ok_geo),
                        "cam_time_s": round(t_cam, 3),
                        "err_selected": camera_err_stats(used, truth_f030, float(meta["span"])),
                    }
                    if len(used) >= 4:
                        f030_views[cam_key] = [
                            (*(v.clone() for v in rectify(pictures[i].clone(), plane)), torch.as_tensor(p, device="cuda", dtype=torch.float32))
                            for i, plane, p in used
                        ]
                    else:
                        f030_views[cam_key] = None
            del f_map, w_map
            torch.cuda.empty_cache()

        # f030 common frame diagnostic
        ff, nf = f030_cam_info["flat_cam"]["frames"], f030_cam_info["net70_cam"]["frames"]
        common = sorted(set(ff) & set(nf))
        f_m = {int(v[0]): v for v in f030_used_raw["flat_cam"]}
        n_m = {int(v[0]): v for v in f030_used_raw["net70_cam"]}
        f030_cam_compare = {
            "same_frame_set": set(ff) == set(nf) and len(ff) > 0,
            "same_frame_order": ff == nf and len(ff) > 0,
            "n_common_selected": len(common),
            "flat_err_on_common": camera_err_stats([f_m[j] for j in common], truth_f030, float(meta["span"])),
            "net70_err_on_common": camera_err_stats([n_m[j] for j in common], truth_f030, float(meta["span"])),
        }

        # 1) Single-keyframe f030 2x2 (15/30/45/60/90 steps)
        f030_arms = {}
        d_center_4d = dists[CENTER].clone()[None, None]
        for arm_name, cam_key, opt_sc in (
            ("A_flatCam_flatOpt", "flat_cam", flat_scenes[CENTER]),
            ("B_flatCam_net70Opt", "flat_cam", net70_scenes[CENTER]),
            ("C_net70Cam_flatOpt", "net70_cam", flat_scenes[CENTER]),
            ("D_net70Cam_net70Opt", "net70_cam", net70_scenes[CENTER]),
        ):
            views = f030_views[cam_key]
            if views is None:
                f030_arms[arm_name] = {"ran": False, "held": None, "opt_time_s": None, "scores_steps": {}, "scores_final": None}
                continue
            snaps, times, b_v, a_v = fit_depth_trace(opt_sc, views, d_center_4d, steps=90, seed=0, checkpoints=CHECKPOINTS)
            st_scores = {str(st): eval_scene(sc_st) for st, sc_st in snaps.items()}
            f030_arms[arm_name] = {
                "ran": True,
                "held": [b_v, a_v],
                "opt_time_s": {str(st): round(times[st], 3) for st in CHECKPOINTS},
                "scores_steps": st_scores,
                "scores_final": st_scores["90"],
                "_final_scene": snaps[90],
            }

        # 2) Clip-level refine_clip 2x2 (stride=4, >=2 keyframes, doubt<=0.2, carry to CENTER if CENTER rejected!)
        clip_arms = {}
        for arm_name, cam_key, opt_list, base_key in (
            ("A_clip", "flat_cam", flat_scenes, "flat"),
            ("B_clip", "flat_cam", net70_scenes, "net70"),
            ("C_clip", "net70_cam", flat_scenes, "flat"),
            ("D_clip", "net70_cam", net70_scenes, "net70"),
        ):
            acc_kfs = sorted([k for k in keyframes if kf_solved[cam_key][k]["ok_geo"]])
            used_clip = len(acc_kfs) >= 2
            f030_map_key = {"A_clip": "A_flatCam_flatOpt", "B_clip": "B_flatCam_net70Opt", "C_clip": "C_net70Cam_flatOpt", "D_clip": "D_net70Cam_net70Opt"}[arm_name]
            if not used_clip:
                sc_res = base_scores[base_key]
                carried = False
            elif CENTER in acc_kfs:
                # Directly optimized at CENTER (exact same result as f030_arms 90-step!)
                sc_res = f030_arms[f030_map_key]["scores_final"]
                carried = False
            else:
                # CENTER was rejected, but >=2 other keyframes passed -> optimize nearest left/right accepted kfs and carry to CENTER!
                left = [k for k in acc_kfs if k < CENTER]
                right = [k for k in acc_kfs if k > CENTER]
                if left and right:
                    kl, kr = left[-1], right[0]
                    wl = (kr - CENTER) / float(kr - kl)
                    chosen = [(wl, kl), (1.0 - wl, kr)]
                elif left:
                    chosen = [(1.0, left[-1])]
                else:
                    chosen = [(1.0, right[0])]
                changes = {}
                for _, k_src in chosen:
                    views_k = [
                        (*(v.clone() for v in rectify(pictures[i].clone(), plane)), torch.as_tensor(p, device="cuda", dtype=torch.float32))
                        for i, plane, p in kf_solved[cam_key][k_src]["used"]
                    ]
                    sc_det = clone_layers(opt_list[k_src])
                    fixed_k, _, _ = fit(sc_det, views_k, dists[k_src].clone()[None, None], PARTS_DEPTH, whole=True)
                    changes[k_src] = (fixed_k.d - sc_det.d).detach()
                targets = [k_src for _, k_src in chosen]
                with torch.no_grad():
                    flows_to = raw_flow(raft, raft_trans, rgb[CENTER], rgb[targets], pairs=len(targets))
                    moved = sum(wt * _warp_depth_change(changes[k_src], fl[0].float()) for (wt, k_src), fl in zip(chosen, flows_to))
                    front = opt_list[CENTER].d[:, :1] + moved[:, :1]
                    back = torch.minimum(
                        opt_list[CENTER].d[:, 1:] + moved[:, 1:],
                        torch.maximum(front - 0.02, opt_list[CENTER].d[:, 1:]),
                    )
                    carried_sc = replace(opt_list[CENTER], d=torch.cat([front, back], 1))
                sc_res = eval_scene(carried_sc)
                carried = True
            clip_arms[arm_name] = {
                "used_clip": bool(used_clip),
                "accepted_keyframes": acc_kfs,
                "n_accepted_kfs": len(acc_kfs),
                "carried_to_f030": bool(carried),
                "scores": sc_res,
            }

        # Strip non-serializable scene object
        for v in f030_arms.values():
            v.pop("_final_scene", None)

        rec = {
            "scene": name,
            "disparity_source": "official_DP2_L",
            "occluder_flagged": bool(occ),
            "sam_f030_iou": meta["sam_f030_iou"],
            "span": meta["span"],
            "base": base_scores,
            "f030_cams": f030_cam_info,
            "f030_cam_compare": f030_cam_compare,
            "f030_arms": f030_arms,
            "clip_arms": clip_arms,
            "clip_kf_doubts": {
                ck: {str(k): {"ok": kf_solved[ck][k]["ok_geo"], "doubt": kf_solved[ck][k]["doubt"], "k_ap": len(kf_solved[ck][k]["frames"])} for k in keyframes}
                for ck in ("flat_cam", "net70_cam")
            },
            "dpL_gate_diag": f030_gate_info,
        }
        dump(out_json, rec)
        db = lambda v: -10.0 * np.log10(max(v[1], 1e-12) / max(v[0], 1e-12))
        print(
            f"[dpL-2x2 {idx}/{len(names)}] {name[9:12]} f030_ok(F/N)={int(f030_cam_info['flat_cam']['ok_geo'])}{int(f030_cam_info['net70_cam']['ok_geo'])} "
            f"clip_kfs(F/N)={clip_arms['B_clip']['n_accepted_kfs']}/{clip_arms['D_clip']['n_accepted_kfs']} "
            f"base=({db(base_scores['flat']['near']['full']):.2f}/{db(base_scores['net70']['near']['full']):.2f}) "
            f"clip(B/D)=({db(clip_arms['B_clip']['scores']['near']['full']):.2f}/{db(clip_arms['D_clip']['scores']['near']['full']):.2f}) "
            f"t={time.monotonic()-t0:.1f}s (tot {time.monotonic()-t_all:.1f}s)",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare")
    p1.add_argument("--data", type=Path, required=True)
    p1.add_argument("--split", type=Path, required=True)
    p1.add_argument("--inputs-root", type=Path, required=True)
    p1.add_argument("--third-party", type=Path, default=Path(__file__).resolve().parents[3] / "third_party")
    p1.add_argument("--start", type=int, default=0)
    p1.add_argument("--stop", type=int, default=30)
    p1.add_argument("--step", type=int, default=1)

    p2 = sub.add_parser("run")
    p2.add_argument("--data", type=Path, required=True)
    p2.add_argument("--batch", type=Path, required=True)
    p2.add_argument("--split", type=Path, required=True)
    p2.add_argument("--inputs-root", type=Path, required=True)
    p2.add_argument("--out-root", type=Path, required=True)
    p2.add_argument("--start", type=int, default=0)
    p2.add_argument("--stop", type=int, default=30)
    p2.add_argument("--step", type=int, default=1)

    args = p.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    else:
        cmd_run(args)


if __name__ == "__main__":
    main()
