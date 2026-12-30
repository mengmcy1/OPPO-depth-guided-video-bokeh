"""Recompute Track B temporal flicker using time-varying unified evaluation masks.

Replaces the fixed f030 rim mask (which had only ~38.6% overlap with true edges across
f021/f026/f035/f040) with per-frame time-varying masks built from the 5 ground-truth
pinhole keyframes inside f018..f042 (f021, f026, f030, f035, f040) plus independent
RAFT optical-flow propagation on input RGB frames for intermediate frames.

Evaluates existing saved Track B official CLI outputs (no re-inference) on strictly
matched valid scenes for default vs --static-refine, reporting exact sample sizes n,
mean, median, and paired scene-level Bootstrap 95% CI.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.ff_query_flow import raw_flow
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .sealed_prepare_inputs import FRAMES, list_sealed_units

GT_KEYFRAMES = (21, 26, 30, 35, 40)  # Exact pinhole GT labels inside f018..f042
GT_INDICES = tuple(FRAMES.index(f) for f in GT_KEYFRAMES)  # (3, 8, 12, 17, 22)


def load_gt_keyframe_masks(unit: Path):
    masks = {}
    for f, idx in zip(GT_KEYFRAMES, GT_INDICES):
        with np.load(unit / "labels" / f"f{f:03d}-pinhole.npz") as z:
            masks[idx] = (z["foreground_alpha"].astype(np.float32) > 0.5)
    return masks


@torch.inference_mode()
def warp_mask_from_flow(mask_src: np.ndarray, flow_j_to_src: torch.Tensor):
    """Warp binary mask at frame `src` to frame `j` using flow from `j` -> `src`."""
    h, w = mask_src.shape
    y, x = torch.meshgrid(torch.arange(h, device="cuda"), torch.arange(w, device="cuda"), indexing="ij")
    gx = (x.float() + flow_j_to_src[..., 0] + 0.5) * (2.0 / w) - 1.0
    gy = (y.float() + flow_j_to_src[..., 1] + 0.5) * (2.0 / h) - 1.0
    inside = ((gx.abs() <= 1.0) & (gy.abs() <= 1.0)).float()
    grid = torch.stack([gx, gy], dim=-1)[None]
    src_t = torch.as_tensor(mask_src.astype(np.float32), device="cuda")[None, None]
    warped = F.grid_sample(src_t, grid, mode="bilinear", align_corners=False, padding_mode="border")[0, 0]
    return warped, inside


@torch.inference_mode()
def build_time_varying_masks(unit: Path, rgb_in: np.ndarray, raft):
    """Build 25 per-frame unified fg masks from the 5 GT keyframes + independent input-RGB RAFT propagation."""
    n = len(rgb_in)
    gt_map = load_gt_keyframe_masks(unit)
    out = [None] * n

    # Held-out validation: propagate f026 (8) & f035 (17) to f030 (12) and compare against true f030 GT
    fl_val = raw_flow(*raft, rgb_in[12], rgb_in[[8, 17]], pairs=2)
    w_l, ok_l = warp_mask_from_flow(gt_map[8], fl_val[0, 0].float())
    w_r, ok_r = warp_mask_from_flow(gt_map[17], fl_val[1, 0].float())
    wl, wr = (17 - 12) / 9.0 * ok_l, (12 - 8) / 9.0 * ok_r
    pred_12 = ((wl * w_l + wr * w_r) / (wl + wr).clamp_min(1e-6) > 0.5).cpu().numpy()
    gt_12 = gt_map[12]
    k_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    rim_fn = lambda m: (cv2.dilate(m.astype(np.uint8), k_el) - cv2.erode(m.astype(np.uint8), k_el)) > 0
    val_fg_iou = float((pred_12 & gt_12).sum() / max(1, (pred_12 | gt_12).sum()))
    r_pred, r_gt = rim_fn(pred_12), rim_fn(gt_12)
    val_rim_iou = float((r_pred & r_gt).sum() / max(1, (r_pred | r_gt).sum())) if r_gt.any() else None

    for j in range(n):
        if j in gt_map:
            out[j] = gt_map[j]
            continue
        left = [k for k in GT_INDICES if k < j]
        right = [k for k in GT_INDICES if k > j]
        if left and right:
            kl, kr = left[-1], right[0]
            fl = raw_flow(*raft, rgb_in[j], rgb_in[[kl, kr]], pairs=2)
            w_l, ok_l = warp_mask_from_flow(gt_map[kl], fl[0, 0].float())
            w_r, ok_r = warp_mask_from_flow(gt_map[kr], fl[1, 0].float())
            wl = ((kr - j) / float(kr - kl)) * ok_l
            wr = ((j - kl) / float(kr - kl)) * ok_r
            denom = wl + wr
            blend = torch.where(denom > 1e-6, (wl * w_l + wr * w_r) / denom.clamp_min(1e-6), 0.5 * (w_l + w_r))
            out[j] = (blend > 0.5).cpu().numpy()
        elif left:
            kl = left[-1]
            fl = raw_flow(*raft, rgb_in[j], rgb_in[kl : kl + 1], pairs=1)
            w_l, _ = warp_mask_from_flow(gt_map[kl], fl[0, 0].float())
            out[j] = (w_l > 0.5).cpu().numpy()
        else:
            kr = right[0]
            fl = raw_flow(*raft, rgb_in[j], rgb_in[kr : kr + 1], pairs=1)
            w_r, _ = warp_mask_from_flow(gt_map[kr], fl[0, 0].float())
            out[j] = (w_r > 0.5).cpu().numpy()

    return np.stack(out, axis=0), dict(heldout_f030_fg_iou=round(val_fg_iou, 4), heldout_f030_rim_iou=(round(val_rim_iou, 4) if val_rim_iou is not None else None))


def load_take_frames(dest: Path):
    pngs = sorted((dest / "take-00").glob("*.png"))
    if len(pngs) != 25:
        raise RuntimeError(f"Expected 25 PNGs in {dest/'take-00'}, got {len(pngs)}")
    return np.stack([cv2.imread(str(p), cv2.IMREAD_COLOR)[:, :, ::-1] for p in pngs], axis=0)


@torch.inference_mode()
def compute_time_varying_flicker(frames_def, frames_sr, rgb_in, fg_masks_25, raft):
    """RAFT-warped inter-frame L1 flicker (0..255) evaluated with frame-j's own time-varying masks."""
    n, h, w = rgb_in.shape[:3]
    k_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    rims = np.stack([(cv2.dilate(m.astype(np.uint8), k_el) - cv2.erode(m.astype(np.uint8), k_el)) > 0 for m in fg_masks_25], axis=0)

    def _to_t(frames):
        if frames.shape[1:3] != (h, w):
            frames = np.stack([cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) for im in frames])
        return torch.as_tensor(frames.copy(), device="cuda").permute(0, 3, 1, 2).float()

    t_def = _to_t(frames_def)
    t_sr = _to_t(frames_sr) if frames_sr is not None else None
    y, x = torch.meshgrid(torch.arange(h, device="cuda"), torch.arange(w, device="cuda"), indexing="ij")

    def _init():
        return {k: [0.0, 0.0] for k in ("all", "rim", "fg", "bg")}

    acc_def_all, acc_sr_all = _init(), _init()
    acc_def_gt, acc_sr_gt = _init(), _init()
    gt_set = set(GT_INDICES)

    for j in range(n - 1):
        fl = raw_flow(*raft, rgb_in[j], rgb_in[j + 1 : j + 2], pairs=1)[0]
        fwd, bwd = fl[0].float(), fl[1].float()
        gx = (x.float() + fwd[..., 0] + 0.5) * (2.0 / w) - 1.0
        gy = (y.float() + fwd[..., 1] + 0.5) * (2.0 / h) - 1.0
        grid = torch.stack([gx, gy], dim=-1)[None]
        inside = (gx.abs() <= 0.99) & (gy.abs() <= 0.99)
        bwd_w = F.grid_sample(bwd.permute(2, 0, 1)[None], grid, align_corners=False)[0].permute(1, 2, 0)
        ok = inside & ((fwd + bwd_w).norm(dim=-1) < 1.5)

        fg_t = torch.as_tensor(fg_masks_25[j], device="cuda")
        rim_t = torch.as_tensor(rims[j], device="cuda")
        bg_t = ~fg_t & ~rim_t
        zone_masks = (("all", ok), ("rim", ok & rim_t), ("fg", ok & fg_t), ("bg", ok & bg_t))

        for tensor_seq, acc_all, acc_gt in ((t_def, acc_def_all, acc_def_gt), (t_sr, acc_sr_all, acc_sr_gt)):
            if tensor_seq is None:
                continue
            warped_next = F.grid_sample(tensor_seq[j + 1 : j + 2], grid, align_corners=False)[0]
            diff = (tensor_seq[j] - warped_next).abs().mean(dim=0)
            for zname, m_z in zone_masks:
                c = float(m_z.sum())
                if c > 0:
                    s = float(diff[m_z].sum(dtype=torch.float64))
                    acc_all[zname][0] += s
                    acc_all[zname][1] += c
                    if j in gt_set:
                        acc_gt[zname][0] += s
                        acc_gt[zname][1] += c

    def _finish(acc):
        return {k: (round(v[0] / v[1], 4) if v[1] > 0 else None) for k, v in acc.items()}

    return (
        _finish(acc_def_all),
        (_finish(acc_sr_all) if t_sr is not None else None),
        _finish(acc_def_gt),
        (_finish(acc_sr_gt) if t_sr is not None else None),
    )


def paired_summary(rows, key_def, key_sr, seed=3, draws=4000):
    out = {}
    for z in ("all", "rim", "fg", "bg"):
        pairs = [
            (r[key_def][z], r[key_sr][z])
            for r in rows
            if r.get(key_def) and r.get(key_sr) and r[key_def].get(z) is not None and r[key_sr].get(z) is not None
        ]
        if not pairs:
            out[z] = None
            continue
        a = np.array([p[0] for p in pairs], dtype=np.float64)
        b = np.array([p[1] for p in pairs], dtype=np.float64)
        diff = b - a  # sr - def (negative = lower flicker = better)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(diff), size=(draws, len(diff)))
        boot = diff[idx].mean(axis=1)
        out[z] = dict(
            n=int(len(diff)),
            def_mean=round(float(a.mean()), 4),
            def_median=round(float(np.median(a)), 4),
            sr_mean=round(float(b.mean()), 4),
            sr_median=round(float(np.median(b)), 4),
            diff_sr_minus_def=round(float(diff.mean()), 4),
            ci95=[round(float(v), 4) for v in np.quantile(boot, [0.025, 0.975])],
            median_diff=round(float(np.median(diff)), 4),
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sealed-root", type=Path, required=True)
    p.add_argument("--work-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    units = list_sealed_units(args.sealed_root)
    tb_scores = args.work_root / "track_b/scores"
    tb_runs = args.work_root / "track_b/runs"
    inputs = args.work_root / "inputs"

    raft = load_raft()
    t0 = time.monotonic()
    per_scene = {}
    val_fg_ious, val_rim_ious = [], []

    for idx, unit in enumerate(units, 1):
        name = unit.name
        old_rec = json.loads((tb_scores / f"{name}.json").read_text())
        rgb_in = np.load(inputs / name / "rgb_25.npy")
        fg_25, val_info = build_time_varying_masks(unit, rgb_in, raft)
        val_fg_ious.append(val_info["heldout_f030_fg_iou"])
        if val_info["heldout_f030_rim_iou"] is not None:
            val_rim_ious.append(val_info["heldout_f030_rim_iou"])

        def_ok = old_rec["default_run"]["exit_code"] == 0
        sr_ok = old_rec["static_refine_run"]["exit_code"] == 0
        frames_def = load_take_frames(tb_runs / name / "default") if def_ok else None
        frames_sr = load_take_frames(tb_runs / name / "static_refine") if sr_ok else None

        f_def_all, f_sr_all, f_def_gt, f_sr_gt = compute_time_varying_flicker(frames_def, frames_sr, rgb_in, fg_25, raft)
        per_scene[name] = dict(
            scene_id=name,
            partition=old_rec["partition"],
            category=old_rec["category"],
            default_ok=def_ok,
            static_refine_ok=sr_ok,
            static_refine_used=old_rec.get("static_refine_used"),
            mask_propagation_check=val_info,
            flicker_tv_default=f_def_all,
            flicker_tv_static_refine=f_sr_all,
            flicker_gt5_default=f_def_gt,
            flicker_gt5_static_refine=f_sr_gt,
        )
        print(
            f"[{idx}/30] {name} sr_ok={sr_ok} used={old_rec.get('static_refine_used')} "
            f"val_rim_iou={val_info['heldout_f030_rim_iou']} "
            f"rim_tv: def={f_def_all['rim']} sr={f_sr_all['rim'] if f_sr_all else None} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )

    matched_all = [r for r in per_scene.values() if r["default_ok"] and r["static_refine_ok"]]
    matched_acc = [r for r in matched_all if r["static_refine_used"]]
    matched_rej = [r for r in matched_all if not r["static_refine_used"]]

    summary = dict(
        protocol="Time-varying unified masks from 5 GT pinhole keyframes (f021,f026,f030,f035,f040) + independent input-RGB RAFT propagation; matched-pair statistics only",
        mask_propagation_validation=dict(
            heldout_f030_fg_iou_mean=round(float(np.mean(val_fg_ious)), 4),
            heldout_f030_fg_iou_median=round(float(np.median(val_fg_ious)), 4),
            heldout_f030_rim_iou_mean=round(float(np.mean(val_rim_ious)), 4),
            heldout_f030_rim_iou_median=round(float(np.median(val_rim_ious)), 4),
            n_rim=len(val_rim_ious),
        ),
        matched_valid_29=dict(
            n_scenes=len(matched_all),
            excluded=[n for n, r in per_scene.items() if not (r["default_ok"] and r["static_refine_ok"])],
            time_varying_24_transitions=paired_summary(matched_all, "flicker_tv_default", "flicker_tv_static_refine"),
            exact_gt5_transitions=paired_summary(matched_all, "flicker_gt5_default", "flicker_gt5_static_refine"),
        ),
        matched_accepted_13=dict(
            n_scenes=len(matched_acc),
            time_varying_24_transitions=paired_summary(matched_acc, "flicker_tv_default", "flicker_tv_static_refine"),
            exact_gt5_transitions=paired_summary(matched_acc, "flicker_gt5_default", "flicker_gt5_static_refine"),
        ),
        matched_rejected_16=dict(
            n_scenes=len(matched_rej),
            time_varying_24_transitions=paired_summary(matched_rej, "flicker_tv_default", "flicker_tv_static_refine"),
        ),
        per_scene=per_scene,
    )
    dump(args.out, summary)
    print("\n=== TRACK B TIME-VARYING MASK FLICKER (MATCHED N=29) ===")
    print(json.dumps(summary["matched_valid_29"]["time_varying_24_transitions"], indent=2))
    print("\n=== TRACK B TIME-VARYING MASK FLICKER (ACCEPTED N=13) ===")
    print(json.dumps(summary["matched_accepted_13"]["time_varying_24_transitions"], indent=2))
    print("\n=== HELD-OUT PROPAGATION CHECK (f026+f035 -> f030) ===")
    print(json.dumps(summary["mask_propagation_validation"], indent=2))


if __name__ == "__main__":
    main()
