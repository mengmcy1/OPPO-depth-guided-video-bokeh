"""P3: Mechanism diagnosis of geometric refinement failure cases (strictly read-only; zero rules added).
Diagnoses:
  - DP2 L held-30: training-030, training-071, training-081, training-245, training-295
  - Real Light Field: bracelet, ball_fine

For each DP2 L held-30 failure case, performs controlled substitutions without changing frozen code:
  1. Official D (pred camera + pred mask + pred net70 + depth-only refine)
  2. Controlled GT camera (analytic true_views from scene-geometry.npz + pred net70 + depth-only refine)
     -> isolates whether failure comes from camera solve error vs optimization/representation mismatch!
  3. Reports: SAM mask IoU, foreground/background depth MAE BEFORE vs AFTER refine, GT camera pupil &
     homography error, doubt, held-out view mismatch BEFORE vs AFTER refine, and optical PSNR BEFORE vs AFTER!
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_alpha import distance as signed_distance
from src.ff_disparity import RADIUS as CONTROL_STRENGTH
from src.ff_exposure_query import ExposureQuery
from src.ff_layer_repair import repair_layers
from src.ff_motion_ownership import give_back, neighbours
from src.ff_near import NearLayer
from src.ff_optical_gs import display
from src.ff_parallax import fit, left_out, offset, rectify
from src.ff_quadrature import pupil
from src.ff_query_flow import source_indices, stream_banks
from src.ff_query_inference import RADIUS as UNIT_RADIUS
from src.ff_query_inference import filtered, layers, predict, restore
from src.ff_query_observations import sensor_channels
from src.ff_rack_near import use_blocker
from src.ff_relief import MODEST, ReliefNet, Steady, apply as raise_front, predict as predict_relief
from src.ff_relief_shape import render as render_relief
from src.ff_shutter import ShutterPlate
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .assets import DEFAULT
from .joint_geom_dpL_held30 import analytic_true_views_25, camera_err_stats, held30_names
from .p1_geom_ablation import clone_layers, gt_depth_errors, render_with_op, solve_f030_camera
from .sealed_eval_ours import load_zones, score_image
from .sealed_prepare_inputs import CENTER

RELIEF_WEIGHTS = Path("models/ours/relief/soft17-20261224/relief.pt")
TARGETS = ("030", "071", "081", "245", "295")


def db(v):
    return round(float(-10.0 * np.log10(max(v[1], 1e-12) / max(v[0], 1e-12))), 3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--inputs-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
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

    all_names = held30_names(args.split)
    names = [n for n in all_names if any(t in n for t in TARGETS)]
    args.out_root.mkdir(parents=True, exist_ok=True)
    img_root = args.out_root / "images"
    img_root.mkdir(parents=True, exist_ok=True)

    diag = {}
    for name in names:
        unit = args.data / "units/training" / name
        inp_dir = args.inputs_root / name
        meta = json.loads((inp_dir / "meta.json").read_text())
        sp = json.loads((unit / "scene-spec.json").read_text())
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
        occ, _ = use_blocker(profile, masks, near_curve)
        steady = Steady((raft, raft_trans))

        net70_c = None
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
                shown = torch.as_tensor(x.copy(), device="cuda").permute(2, 0, 1)[None].float() / 255.0
                h_raw, _ = predict_relief(relief, current, shown, signed, field, UNIT_RADIUS, UNIT_RADIUS)
                h_smooth = MODEST * steady(x, h_raw, field)
                if j == CENTER:
                    net70_c = clone_layers(replace(raise_front(current, h_smooth), blocker=None))
                    break

        dist_hw = torch.as_tensor(signed_distance(masks[CENTER]), device="cuda").float()
        dist_4d = dist_hw[None, None]
        centre_xy = (dist_hw.abs() < 4).nonzero().double().mean(0).cpu().numpy()[::-1]
        truth_cam = analytic_true_views_25(meta, unit, centre_xy)

        used_pred, doubt_pred, pictures, _, _ = solve_f030_camera(net70_c, dist_hw, rgb, (raft, raft_trans), UNIT_RADIUS)
        used_pred_3 = [(j, pl, p) for j, pl, _, p in used_pred]
        cam_err = camera_err_stats(used_pred_3, truth_cam, float(meta["span"]))

        # Check scale bias of estimated pupil vs true pupil!
        scale_ratios = []
        for j, _, _, p_est in used_pred:
            if j in truth_cam:
                p_true = truth_cam[j][1]
                nt = float(np.linalg.norm(p_true))
                if nt > 0.1:
                    scale_ratios.append(float(np.linalg.norm(p_est)) / nt)

        def eval_psnr(sc):
            out = {}
            for shot in ("near", "far"):
                fg_val, rad = meta["command"][shot]
                im = render_with_op(sc, fg_val, rad, disk, op="gs", use_prefilter=True)
                s = score_image(im, gt_imgs[shot], zones[shot])
                out[shot] = {k: db(v) for k, v in s.items()}
            return out

        # 1) net70 baseline
        psnr_net70 = eval_psnr(net70_c)
        depth_net70 = gt_depth_errors(unit, meta, net70_c)

        # 2) Predicted camera refine (official D)
        views_pred = [
            (*(v.clone() for v in rectify(pictures[j].clone(), pl)), torch.as_tensor(p, device="cuda", dtype=torch.float32))
            for j, pl, _, p in used_pred
        ] if len(used_pred) >= 4 else None
        if views_pred is not None:
            fixed_pred, ho_b_p, ho_a_p = fit(clone_layers(net70_c), views_pred, dist_4d, ("front", "back"), whole=True)
            psnr_pred = eval_psnr(fixed_pred)
            depth_pred = gt_depth_errors(unit, meta, fixed_pred)
        else:
            fixed_pred, ho_b_p, ho_a_p, psnr_pred, depth_pred = net70_c, None, None, psnr_net70, depth_net70

        # 3) Controlled GT camera refine on EXACT same frame indices (substituting ONLY true plane & true p!)
        used_gt_same = [(j, truth_cam[j][0], truth_cam[j][1]) for j, _, _, _ in used_pred if j in truth_cam]
        views_gt_same = [
            (*(v.clone() for v in rectify(pictures[j].clone(), pl)), torch.as_tensor(p, device="cuda", dtype=torch.float32))
            for j, pl, p in used_gt_same
        ] if len(used_gt_same) >= 4 else None
        if views_gt_same is not None:
            fixed_gt_same, ho_b_g, ho_a_g = fit(clone_layers(net70_c), views_gt_same, dist_4d, ("front", "back"), whole=True)
            psnr_gt_same = eval_psnr(fixed_gt_same)
            depth_gt_same = gt_depth_errors(unit, meta, fixed_gt_same)
        else:
            fixed_gt_same, ho_b_g, ho_a_g, psnr_gt_same, depth_gt_same = net70_c, None, None, psnr_net70, depth_net70

        # Check mean depth of net70 subject vs GT subject (gauge mismatch check!)
        with np.load(unit / "labels/f030-pinhole.npz") as z:
            gt_fg = z["foreground_alpha"] > 0.5
        mask_iou = float((masks[CENTER] & gt_fg).sum() / max(1, (masks[CENTER] | gt_fg).sum()))
        mask_fp_bg = float((masks[CENTER] & ~gt_fg).sum() / max(1, masks[CENTER].sum()))
        mask_fn_fg = float((~masks[CENTER] & gt_fg).sum() / max(1, gt_fg.sum()))

        # Save visual diagnostic images
        sdir = img_root / name
        sdir.mkdir(exist_ok=True)
        cv2.imwrite(str(sdir / "input.png"), rgb[CENTER][:, :, ::-1])
        for shot in ("near", "far"):
            gt_u8 = (gt_imgs[shot].clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
            cv2.imwrite(str(sdir / f"gt_{shot}.png"), gt_u8[:, :, ::-1])
            fg_val, rad = meta["command"][shot]
            for tag, sc_v in (("net70", net70_c), ("refine_predcam", fixed_pred), ("refine_gtcam", fixed_gt_same)):
                im = render_with_op(sc_v, fg_val, rad, disk, op="gs", use_prefilter=True)
                u8 = (im * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
                cv2.imwrite(str(sdir / f"{tag}_{shot}.png"), u8[:, :, ::-1])

        diag[name] = {
            "category": sp.get("category"),
            "span_px": round(float(meta["span"]), 3),
            "sam_f030_iou": round(mask_iou, 4),
            "mask_fp_rate": round(mask_fp_bg, 4),
            "mask_fn_rate": round(mask_fn_fg, 4),
            "k_ap": len(used_pred),
            "frames": [v[0] for v in used_pred],
            "doubt": doubt_pred,
            "ok_geo": bool(doubt_pred is not None and doubt_pred <= 0.2 and len(used_pred) >= 4),
            "pred_cam_err": cam_err,
            "pupil_norm_ratio_est_over_true_median": round(float(np.median(scale_ratios)), 4) if scale_ratios else None,
            "held_out_predcam": [round(ho_b_p, 5), round(ho_a_p, 5)] if ho_b_p is not None else None,
            "held_out_gtcam": [round(ho_b_g, 5), round(ho_a_g, 5)] if ho_b_g is not None else None,
            "depth_mae": {"net70": depth_net70, "refine_predcam": depth_pred, "refine_gtcam": depth_gt_same},
            "psnr": {"net70": psnr_net70, "refine_predcam": psnr_pred, "refine_gtcam": psnr_gt_same},
        }
        print(
            f"[P3] {name} cat={sp.get('category')} iou={mask_iou:.3f} fp={mask_fp_bg:.3f} fn={mask_fn_fg:.3f} "
            f"doubt={doubt_pred and round(doubt_pred,3)} p_ratio={diag[name]['pupil_norm_ratio_est_over_true_median']} "
            f"p_err={cam_err and cam_err['pupil_err_px_mean']}px\n"
            f"     NF: net70={psnr_net70['near']['full']} -> predCam={psnr_pred['near']['full']} ({psnr_pred['near']['full']-psnr_net70['near']['full']:+.2f}) | gtCam={psnr_gt_same['near']['full']} ({psnr_gt_same['near']['full']-psnr_net70['near']['full']:+.2f})\n"
            f"     FF: net70={psnr_net70['far']['full']} -> predCam={psnr_pred['far']['full']} ({psnr_pred['far']['full']-psnr_net70['far']['full']:+.2f}) | gtCam={psnr_gt_same['far']['full']} ({psnr_gt_same['far']['full']-psnr_net70['far']['full']:+.2f})\n"
            f"     FR: net70={psnr_net70['far']['recoverable']} -> predCam={psnr_pred['far']['recoverable']} ({psnr_pred['far']['recoverable']-psnr_net70['far']['recoverable']:+.2f}) | gtCam={psnr_gt_same['far']['recoverable']} ({psnr_gt_same['far']['recoverable']-psnr_net70['far']['recoverable']:+.2f})\n"
            f"     depth fg/bgV/bgO: net70={depth_net70} -> pred={depth_pred} | gtCam={depth_gt_same}",
            flush=True,
        )

    dump(args.out_root / "p3_failure_diag.json", diag)


if __name__ == "__main__":
    main()
