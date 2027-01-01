"""P2: Controlled isolation of ExposureQuery cross-frame background recovery & joint coverage revision
on DP2 L held-30 (30 scenes, 25f official DP2 L + blind SAM 2.1 cache).

Strictly keeps IDENTICAL depth (dpL + identical ReliefNet 0.7 + Steady relief delta), SAM 2.1 masks,
optical flow pairs, aperture commands, and pinhole-consistency constraint (I = fg + (1-alpha)*bg)
across ALL arms so Steady / ReliefNet NEVER confounds the cross-frame background ablation!

Six arms:
  Q0_single          : Single-frame ShutterPlate only (no neighbor frames) + identical ReliefNet 0.7
  Q1_mono_mpv_ref    : Flow-based Background Aggregation reference (inspired by Layered Multiplane
                       Videos, Research Project 2021 / ICCV submission manuscript): mask-guided
                       multi-scale neighborhood diffusion of visible background flow + cycle-confidence
                       weighted neighbor aggregation (fixed alpha, pinhole-conserving feasible fg/bg;
                       distinct from the manuscript's flow-projection & iterative consistency search).
  Q2_bank_weighted   : Our exact global+local background bank + credible() check + fixed confidence-weighted
                       aggregation (fixed alpha, isolates candidate generation vs Q1 AND learned matching vs Q3)
  Q3_query_fixed_a   : Frozen ExposureQuery(mode="fixed_coverage") with d & gs held fixed to base
                       (learned candidate selection, null-slot rejection & exposure matching; alpha fixed!)
  Q4_query_joint_a   : Frozen ExposureQuery(mode="full") with d & gs held fixed to base
                       (adds learned joint alpha + fg/bg revision from retrieved background!)
  Q5_full_frozen     : Full frozen pipeline (ExposureQuery full + give_back + repair_layers + ReliefNet 0.7)

Evaluates:
  - Optical bokeh PSNR: NearFull, NearEdge, FarFull, FarEdge, FarRecoverable (K16 ray-weighted)
  - Non-recoverable background region error introduction (background pixels with hidden & ~recoverable)
  - Direct peeled GT background RGB PSNR/MAE on occluded regions (f030-peeled-color.npz)
  - Direct GT foreground alpha MAE near silhouette (f030-pinhole.npz)
  - Closed-aperture pinhole reconstruction check (exact conservation)
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from route3_ff_optics.data import srgb
from src.aperture_renderer import srgb_to_linear
from src.ff_alpha import distance as signed_distance
from src.ff_background_match import credible, exposure_match
from src.ff_disparity import RADIUS as CONTROL_STRENGTH
from src.ff_exposure_query import ExposureQuery
from src.ff_layer_repair import repair_layers
from src.ff_motion_ownership import give_back, neighbours
from src.ff_near import NearLayer
from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_query_flow import source_indices, stream_banks
from src.ff_query_inference import RADIUS as UNIT_RADIUS
from src.ff_query_inference import layers, predict, restore
from src.ff_query_observations import sensor_channels
from src.ff_rack_near import use_blocker
from src.ff_relief import MODEST, ReliefNet, Steady, apply as raise_front, predict as predict_relief
from src.ff_shutter import ShutterPlate, feasible
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .assets import DEFAULT
from .joint_geom_dpL_held30 import held30_names
from .p1_geom_ablation import clone_layers, render_with_op
from .sealed_eval_ours import load_zones, score_image
from .sealed_prepare_inputs import CENTER

RELIEF_WEIGHTS = Path("models/ours/relief/soft17-20261224/relief.pt")


def _warp_np(arr, flow):
    h, w = flow.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    return cv2.remap(arr, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def mono_mpv_alg1_aggregate(rgb, masks, j, ids, flows_j):
    """Flow-based Background Aggregation mechanism reference (inspired by Layered Multiplane
    Videos, Research Project 2021; uses mask-guided multi-scale neighborhood flow diffusion +
    cycle-confidence weighting rather than the original iterative consistency search):
    For each neighbor k in ids (exact same 4 neighbor frames as bank):
      1. Compute forward-backward flow cycle occlusion map Occ_k
      2. Initialize background flow F_bg^0 on visible non-occluded background (~mask_j & ~occ)
      3. Multi-scale normalized diffusion of background flow into occluded holes (3 box scales)
      4. Backward-warp neighbor I_k with F_bg, mask out pixels landing on foreground mask_k or OOB
      5. Aggregate valid neighbor contexts by inverse cycle/distance confidence weights.
    Returns (bg_lin [1,3,H,W], valid_weight [1,1,H,W]) on CUDA.
    """
    h, w = rgb.shape[1:3]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    acc_rgb = np.zeros((h, w, 3), dtype=np.float32)
    acc_w = np.zeros((h, w, 1), dtype=np.float32)
    bg_vis_j = (~masks[j]).astype(np.float32)

    for k, (fwd, bwd) in zip(ids, flows_j):
        fwd = fwd.astype(np.float32)
        bwd = bwd.astype(np.float32)
        # Forward-backward cycle error
        bwd_w = _warp_np(bwd, fwd)
        cycle = np.linalg.norm(fwd + bwd_w, axis=-1)
        in_ok = (xx + fwd[..., 0] >= 0) & (xx + fwd[..., 0] <= w - 1) & (yy + fwd[..., 1] >= 0) & (yy + fwd[..., 1] <= h - 1)
        # Reliable visible background flow seed
        seed_w = bg_vis_j * in_ok.astype(np.float32) / (1.0 + cycle * cycle)
        f_bg = fwd * seed_w[..., None]
        w_cur = seed_w.copy()
        # 3-iteration normalized propagation of background flow into occluded silhouette (Alg. 1 spirit)
        for ks in (15, 31, 61):
            num_x = cv2.boxFilter(f_bg[..., 0], -1, (ks, ks), borderType=cv2.BORDER_REFLECT_101)
            num_y = cv2.boxFilter(f_bg[..., 1], -1, (ks, ks), borderType=cv2.BORDER_REFLECT_101)
            den = cv2.boxFilter(w_cur, -1, (ks, ks), borderType=cv2.BORDER_REFLECT_101)
            est_x = num_x / np.maximum(den, 1e-5)
            est_y = num_y / np.maximum(den, 1e-5)
            fill = (w_cur < 0.05) & (den > 1e-3)
            f_bg[..., 0] = np.where(fill, est_x * np.minimum(den * 4.0, 1.0), f_bg[..., 0])
            f_bg[..., 1] = np.where(fill, est_y * np.minimum(den * 4.0, 1.0), f_bg[..., 1])
            w_cur = np.where(fill, np.minimum(den * 4.0, 1.0), w_cur)
        f_bg = f_bg / np.maximum(w_cur, 1e-5)[..., None]

        # Backward warp neighbor frame k & mask_k along F_bg
        tx = xx + f_bg[..., 0]
        ty = yy + f_bg[..., 1]
        ok = (tx >= 0) & (tx <= w - 1) & (ty >= 0) & (ty <= h - 1)
        m_k = cv2.remap(masks[k].astype(np.uint8), tx, ty, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1)
        ok &= (m_k == 0)
        bwd_at = cv2.remap(bwd, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        occ_err = np.linalg.norm(f_bg + bwd_at, axis=-1)
        w_k = np.where(ok, 1.0 / (1.0 + occ_err), 0.0).astype(np.float32)
        im_k = cv2.remap(rgb[k].astype(np.float32) / 255.0, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        acc_rgb += im_k * w_k[..., None]
        acc_w += w_k[..., None]

    valid = (acc_w > 1e-4).astype(np.float32)
    avg_srgb = np.where(valid > 0.5, acc_rgb / np.maximum(acc_w, 1e-5), 0.0)
    bg_t = torch.as_tensor(avg_srgb, device="cuda").permute(2, 0, 1)[None].clamp(0, 1)
    bg_lin = srgb_to_linear(bg_t)
    w_t = torch.as_tensor(valid, device="cuda").permute(2, 0, 1)[None]
    return bg_lin, w_t


def apply_fixed_alpha_bg(base, alt_bg_lin, valid_mask, distance, *, do_exposure=True):
    """Replace backing in silhouette support zone (same spatial gate as ExposureQuery: distance > -16)
    while keeping alpha, d, gs strictly fixed and preserving exact pinhole conservation."""
    obs = base.fg + (1.0 - base.alpha) * base.bg
    spatial = ((distance + 16.0) / 10.0).clamp(0, 1)
    blend = valid_mask * spatial
    alt = alt_bg_lin
    if do_exposure:
        vis = (base.alpha < 0.05) & (distance < -2) & (valid_mask > 0.5)
        if vis.sum() > 20:
            gain = exposure_match(obs, alt, vis)
            alt = (alt * gain).clamp(0, 1)
    preferred = torch.lerp(base.bg, alt, blend)
    updated, fg = feasible(obs, preferred, base.alpha)
    use = blend > 0
    return replace(base, bg=torch.where(use, updated, base.bg), fg=torch.where(use, fg, base.fg))


def bank_confidence_aggregate(base, bank, distance):
    """Q2: Fixed confidence-weighted aggregation directly on our exact `bank` (same global+local candidates
    & credible() check as ExposureQuery, NO learned attention/null-slot, fixed alpha)."""
    obs = base.fg + (1.0 - base.alpha) * base.bg
    keep = credible(display(obs), bank, distance).to(bank.dtype)
    bf = bank.float() / 255.0
    col_lin = srgb_to_linear(bf[:, :, :3])  # (1, S, 3, H, W)
    # Channel 5 = cycle confidence (0 when masked/invalid), channel 7 = depth gap agreement, channel 9 = motion model match
    w = (bf[:, :, 5:6] * keep.float()) * (0.5 + 0.5 * bf[:, :, 7:8]) * (0.5 + 0.5 * bf[:, :, 9:10])
    w_sum = w.sum(1)  # (1, 1, H, W)
    alt = (w * col_lin).sum(1) / w_sum.clamp_min(1e-6)
    valid = (w_sum > 1e-4).float()
    return apply_fixed_alpha_bg(base, alt, valid, distance, do_exposure=True)


def direct_layer_metrics(unit: Path, scene):
    """Direct GT peeled background RGB error (on occluded regions) & GT alpha MAE near contour."""
    with np.load(unit / "labels/f030-pinhole.npz") as z:
        fg_gt = z["foreground_alpha"].astype(np.float32)
        d_f = z["depth_axial_m"].astype(np.float32)
        v_f = z["valid"] & z["center_visible"] & (d_f > 0.05) & np.isfinite(d_f)
        edge = z["depth_boundary"].astype(bool)
    with np.load(unit / "labels/f030-peeled.npz") as z:
        d_b = z["depth_axial_m"].astype(np.float32)
        v_b = v_f & z["center_visible"] & (d_b > 0.05) & np.isfinite(d_b) & (d_b > d_f * 1.03)
    with np.load(unit / "labels/f030-peeled-color.npz") as z:
        bg_gt = srgb(z["rgb_linear"].astype(np.float32)).astype(np.float32) / 255.0  # (H,W,3)
    with np.load(unit / "labels/f030-focus1-K16.npz") as z:
        known = z["known"] & ~z["dynamic_occlusion"]
        rec_w = (z["hidden"] & z["recoverable"] & known).astype(np.float32).mean(axis=0)
        unrec_w = (z["hidden"] & (~z["recoverable"]) & known).astype(np.float32).mean(axis=0)

    pred_bg = display(scene.bg[0]).detach().permute(1, 2, 0).cpu().numpy()
    pred_a = scene.alpha[0, 0].detach().cpu().numpy()
    bg_sq = ((pred_bg - bg_gt) ** 2).mean(axis=-1)
    bg_l1 = np.abs(pred_bg - bg_gt).mean(axis=-1)

    occ_mask = v_b & (fg_gt > 0.5)
    rim_mask = cv2.dilate(edge.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    rec_m = v_b & (rec_w > 0.0)
    unrec_m = v_b & (unrec_w > 0.0) & (rec_w == 0.0)

    def w_psnr(sq, wt):
        ws = float(wt.sum())
        if ws < 1e-6:
            return None
        return round(float(-10.0 * np.log10(max(float((sq * wt).sum()) / ws, 1e-12))), 3)

    return {
        "occ_bg_psnr": w_psnr(bg_sq, occ_mask.astype(np.float32)),
        "occ_bg_mae": round(float(bg_l1[occ_mask].mean()), 5) if occ_mask.sum() > 20 else None,
        "rec_bg_psnr": w_psnr(bg_sq, (rec_w * v_b).astype(np.float32)),
        "unrec_bg_psnr": w_psnr(bg_sq, (unrec_w * (rec_w == 0) * v_b).astype(np.float32)),
        "alpha_rim_mae": round(float(np.abs(pred_a[rim_mask] - fg_gt[rim_mask]).mean()), 5) if rim_mask.sum() > 20 else None,
        "alpha_all_mae": round(float(np.abs(pred_a - fg_gt).mean()), 5),
        "unrec_weight_sum": round(float((unrec_w * (rec_w == 0)).sum()), 2),
        "rec_weight_sum": round(float(rec_w.sum()), 2),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--inputs-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--save-images", action="store_true")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=30)
    p.add_argument("--step", type=int, default=1)
    args = p.parse_args()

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
    scores_dir = args.out_root / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    if args.save_images:
        (args.out_root / "images").mkdir(parents=True, exist_ok=True)

    t_all = time.monotonic()
    for idx, name in enumerate(names, 1):
        out_json = scores_dir / f"{name}.json"
        if out_json.is_file():
            print(f"[SKIP] {name}", flush=True)
            continue
        t0 = time.monotonic()
        unit = args.data / "units/training" / name
        inp_dir = args.inputs_root / name
        meta = json.loads((inp_dir / "meta.json").read_text())
        rgb = np.load(inp_dir / "rgb_25.npy")
        q = np.load(inp_dir / "dpL_25.npy")
        masks = np.load(inp_dir / "masks_ctrl.npy")
        with np.load(inp_dir / "profile_ctrl.npz") as pz:
            profile, near_curve = pz["profile"], pz["near"]

        opt_arr = np.load(args.batch / "batch" / name / "optics.npy")
        gt_imgs = {
            "near": torch.as_tensor(opt_arr[:, :, :3].copy(), device="cuda").permute(2, 0, 1).float() / 255.0,
            "far": torch.as_tensor(opt_arr[:, :, 6:9].copy(), device="cuda").permute(2, 0, 1).float() / 255.0,
        }
        zones = load_zones(inp_dir)
        # Add non-recoverable occluded zone for error-introduction audit!
        with np.load(unit / "labels/f030-focus1-K16.npz") as kz:
            kn = kz["known"] & ~kz["dynamic_occlusion"]
            unrec = (kz["hidden"] & (~kz["recoverable"]) & kn).astype(np.float32).mean(axis=0)
            rec_any = (kz["hidden"] & kz["recoverable"] & kn).any(axis=0)
            zones["far"]["unrecoverable"] = torch.as_tensor(np.where(~rec_any, unrec, 0.0), device="cuda")

        occ, _ = use_blocker(profile, masks, near_curve)
        steady = Steady((raft, raft_trans))

        arms_center = {}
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
                field = torch.as_tensor(signed_distance(masks[j]).clip(-120, 120), device="cuda")[None, None].float()
                signed = 0.8 * CONTROL_STRENGTH * (
                    torch.as_tensor(guide, device="cuda")[None, None].float() - float(near_curve[j])
                )
                q_full = query(base, signal, bank)[0]
                near_nb = neighbours(rgb, masks, source_indices(j, len(rgb)), fields[0])
                cur_full = give_back(q_full, field, bank, *near_nb, signed)[0]
                cur_full = repair_layers(cur_full, field, UNIT_RADIUS, bank)
                shown = torch.as_tensor(x.copy(), device="cuda").permute(2, 0, 1)[None].float() / 255.0
                h_raw, _ = predict_relief(relief, cur_full, shown, signed, field, UNIT_RADIUS, UNIT_RADIUS)
                h_smooth = MODEST * steady(x, h_raw, field)

                if j == CENTER:
                    # Strictly share the EXACT same ReliefNet + Steady depth offset across ALL arms!
                    # (Also keep base.d and base.gs identical for Q0..Q4 so geometry never confounds appearance/alpha!)
                    base_clean = clone_layers(base)
                    q_fix_a = query(base, signal, bank, mode="fixed_coverage")[0]
                    q_fix_a_iso = replace(clone_layers(q_fix_a), d=base_clean.d, gs=base_clean.gs)
                    q_joint_iso = replace(clone_layers(q_full), d=base_clean.d, gs=base_clean.gs)
                    q_mpv_bg, q_mpv_w = mono_mpv_alg1_aggregate(rgb, masks, j, source_indices(j, len(rgb)), fields[0])
                    q_mpv = apply_fixed_alpha_bg(base_clean, q_mpv_bg, q_mpv_w, field, do_exposure=True)
                    q_bw = bank_confidence_aggregate(base_clean, bank, field)
                    q_gb_only = clone_layers(give_back(q_full, field, bank, *near_nb, signed)[0])

                    for ak, sc_raw in (
                        ("Q0_single", base_clean),
                        ("Q1_mono_mpv_ref", q_mpv),
                        ("Q2_bank_weighted", q_bw),
                        ("Q3_query_fixed_a", q_fix_a_iso),
                        ("Q4_query_joint_a", q_joint_iso),
                        ("Q4b_query_full_geom", clone_layers(q_full)),
                        ("Q4c_query_plus_giveback", q_gb_only),
                        ("Q5_full_frozen", clone_layers(cur_full)),
                    ):
                        arms_center[ak] = clone_layers(raise_front(sc_raw, h_smooth))
                    break

        # Verify exact pinhole conservation on all arms + score
        raw_ref = torch.as_tensor(rgb[CENTER].copy(), device="cuda").permute(2, 0, 1).float() / 255.0
        arm_res = {}
        for ak, sc_v in arms_center.items():
            pin = display(sc_v.fg[0] + (1.0 - sc_v.alpha[0]) * sc_v.bg[0])
            pin_mae = float((pin - raw_ref).abs().mean())
            sc_scores = {}
            for shot in ("near", "far"):
                fg_val, rad = meta["command"][shot]
                im = render_with_op(sc_v, fg_val, rad, disk, op="gs", use_prefilter=True)
                sc_scores[shot] = score_image(im, gt_imgs[shot], zones[shot])
            arm_res[ak] = {
                "pinhole_mae": round(pin_mae, 6),
                "scores": sc_scores,
                "layer_metrics": direct_layer_metrics(unit, sc_v),
            }

        if args.save_images:
            img_dir = args.out_root / "images" / name
            img_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(img_dir / "input.png"), rgb[CENTER][:, :, ::-1])
            with np.load(unit / "labels/f030-peeled-color.npz") as z:
                bg_gt_u8 = srgb(z["rgb_linear"].astype(np.float32))
            cv2.imwrite(str(img_dir / "gt_peeled_bg.png"), bg_gt_u8[:, :, ::-1])
            for shot in ("near", "far"):
                gt_u8 = (gt_imgs[shot].clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
                cv2.imwrite(str(img_dir / f"gt_{shot}.png"), gt_u8[:, :, ::-1])
            for ak in ("Q0_single", "Q1_mono_mpv_ref", "Q2_bank_weighted", "Q3_query_fixed_a", "Q4_query_joint_a", "Q5_full_frozen"):
                sc_v = arms_center[ak]
                bg_u8 = (display(sc_v.bg[0]).clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
                cv2.imwrite(str(img_dir / f"{ak}_bg.png"), bg_u8[:, :, ::-1])
                for shot in ("near", "far"):
                    fg_val, rad = meta["command"][shot]
                    im = render_with_op(sc_v, fg_val, rad, disk, op="gs", use_prefilter=True)
                    u8 = (im * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
                    cv2.imwrite(str(img_dir / f"{ak}_{shot}.png"), u8[:, :, ::-1])

        dump(out_json, dict(scene=name, disparity_source="official_DP2_L", sam_f030_iou=meta["sam_f030_iou"], arms=arm_res))
        db = lambda v: -10.0 * np.log10(max(v[1], 1e-12) / max(v[0], 1e-12))
        fr = {k[:3]: round(db(arm_res[k]["scores"]["far"]["recoverable"]), 2) for k in ("Q0_single", "Q1_mono_mpv_ref", "Q2_bank_weighted", "Q3_query_fixed_a", "Q4_query_joint_a", "Q5_full_frozen")}
        print(f"[P2 {idx}/{len(names)}] {name[9:12]} FR={fr} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
