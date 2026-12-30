"""Prepare frozen inputs (25-frame RGB, dpL depth, blind SAM 2.1 masks, and scoring zones)
for the 30 sealed v2 3D test scenes.

Strictly read-only with respect to the sealed test directory.
Track A controlled masks use SAM 2.1 ImagePredictor prompted with the actor box and interior
points on f030, strictly picking SAM's own highest-ranked mask (NO GT IoU selection, NO GT
perturbation fallback), then propagated bidirectionally across f018..f042 with SAM 2.1 VideoPredictor.
"""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from route3_ff_optics.data import srgb
from src.ff_video_io import dump
from src.ff_video_models import dp2_disparity, load_dp2, sammodel
from src.ff_video_priors import focus_curve, lens_profile, quantize

from .relief_inputs import predictor as sam_image_predictor
from .relief_inputs import prompts as actor_prompts

FRAMES = list(range(18, 43))  # 25 frames: f018..f042, index 12 == f030
CENTER = 12


def list_sealed_units(sealed_root: Path):
    units = sorted(
        [
            d
            for part in ("test_unseen_assets", "test_unseen_occlusions")
            for d in (sealed_root / "units" / part).iterdir()
            if d.is_dir()
        ]
    )
    if len(units) != 30:
        raise RuntimeError(f"Expected 30 sealed units, found {len(units)}")
    return units


def load_clip_rgb(unit: Path):
    imgs = []
    for f in FRAMES:
        with np.load(unit / "observations" / f"f{f:03d}.npz") as z:
            imgs.append(srgb(z["rgb_linear"].astype("f")))
    return np.stack(imgs, axis=0)  # (25, 512, 512, 3) uint8


def track_bidirectional_mask(video_net, rgb, mask_center, work_dir: Path):
    """Propagate the blind f030 mask forward (12->24) and backward (12->0) with SAM 2.1."""
    n, h, w = rgb.shape[:3]
    with (
        tempfile.TemporaryDirectory(dir=work_dir) as tmp,
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        for i, frame in enumerate(rgb):
            cv2.imwrite(str(Path(tmp) / f"{i:06d}.jpg"), frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 98])
        state = video_net.init_state(tmp, offload_video_to_cpu=True)
        video_net.add_new_mask(state, frame_idx=CENTER, obj_id=1, mask=mask_center.astype(bool))
        values = {CENTER: mask_center.astype(bool)}
        for j, ids, logits in video_net.propagate_in_video(state, start_frame_idx=CENTER, reverse=False):
            values[int(j)] = (logits[0, 0] > 0).cpu().numpy()
        video_net.reset_state(state)
        video_net.add_new_mask(state, frame_idx=CENTER, obj_id=1, mask=mask_center.astype(bool))
        for j, ids, logits in video_net.propagate_in_video(state, start_frame_idx=CENTER, reverse=True):
            values[int(j)] = (logits[0, 0] > 0).cpu().numpy()
        video_net.reset_state(state)
    out = np.stack([values.get(i, mask_center) for i in range(n)])
    # Ensure no empty frame breaks downstream lens_profile
    for i in range(n):
        if not out[i].any():
            out[i] = mask_center
    return out.astype(bool)


def safe_lens_profile(q, masks):
    """Exact frozen lens_profile, with deterministic fallback only if mask covers ~100% of all frames."""
    try:
        profile, near, end = lens_profile(q, masks)
        return profile, near, float(end), False
    except ValueError:
        from src.ff_disparity import RADIUS as STRENGTH
        from src.ff_rack import reframe

        focus = focus_curve(q, masks)
        far = float(min(focus.min() - 0.12, np.quantile(q, 0.05) / 255.0))
        far = max(0.0, min(far, float(focus.min()) - 0.05))
        profile, near, end = reframe(q, focus, masks, far, 8.0, STRENGTH)
        return profile, near, float(end), True


def compute_meta_and_zones(unit: Path, mask_f030: np.ndarray):
    sp = json.loads((unit / "scene-spec.json").read_text())
    cam = json.loads((unit / "observations/cameras.json").read_text())
    K = np.asarray(cam["K"], dtype=np.float64)
    focal_px = float(K[0, 0])
    lens = focal_px * 0.025 / 1.4
    near_m = float(sp["near_anchor_m"])
    far_m = near_m * float(sp["depth_ratio"])
    strength = lens * (1.0 / near_m - 1.0 / far_m)
    offset = lens / far_m

    with np.load(unit / "labels/f030-pinhole.npz") as z:
        d = z["depth_axial_m"].astype(np.float64)
        valid = z["valid"] & z["center_visible"] & (d > 0.05) & np.isfinite(d)
        fg = z["foreground_alpha"].astype(np.float32)
        edge_raw = z["depth_boundary"].astype(bool)

    z0 = np.divide(lens, d, out=np.zeros_like(d), where=valid)
    z_norm = (z0 - offset) / strength
    actor = (fg > 0.98) & valid
    bg = (fg < 0.02) & valid

    chosen = actor & mask_f030
    top = float(z_norm[chosen if chosen.sum() > 50 else actor].mean())
    gauge_fallback = False
    if bg.sum() >= 50:
        floor = float(np.median(z_norm[bg]))
    else:
        # Scene where f030 pinhole is 100% foreground (e.g. test_unseen_assets-008):
        # fall back deterministically to the physical far_anchor_m plane (z_norm == 0.0).
        floor = 0.0
        gauge_fallback = True
    gap = float(top - floor)
    if gap < 0.25:
        raise ValueError(f"{unit.name}: gap={gap:.4f} < 0.25")

    # Commands in gauge (subject mean = 1, backing median = 0), blur radius in pixels at f/1.4
    cmd_near = [(1.0 - floor) / gap, strength * gap]
    cmd_far = [(0.0 - floor) / gap, strength * gap]

    # Scoring zones (matching prepare.py, static_width.py, contour_data.py)
    bound = cv2.dilate(edge_raw.astype(np.uint8), np.ones((9, 9), np.uint8))
    fg_edge = cv2.morphologyEx((fg > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((9, 9), np.uint8))
    edge = np.maximum(bound, fg_edge) > 0

    rho = np.divide(1.0, d, out=np.zeros_like(d), where=valid)
    sharp_near = valid & (lens * np.abs(rho - 1.0 / near_m) <= 0.5)
    sharp_far = valid & (lens * np.abs(rho - 1.0 / far_m) <= 0.5)
    inside_fg = actor

    recs = []
    for i in (0, 1):
        with np.load(unit / "labels" / f"f030-focus{i}-K16.npz") as z:
            known = z["known"] & ~z["dynamic_occlusion"]
            rec = (z["hidden"] & z["recoverable"] & known).astype(np.float32).mean(axis=0)
            recs.append(rec)

    gt_bin = fg > 0.5
    sam_iou = float((mask_f030 & gt_bin).sum() / max(1, (mask_f030 | gt_bin).sum()))

    meta = dict(
        scene_id=unit.name,
        partition=sp["partition"],
        category=sp["category"],
        frames=FRAMES,
        center_idx=CENTER,
        focal_px=focal_px,
        lens=lens,
        near_anchor_m=near_m,
        far_anchor_m=far_m,
        strength=strength,
        offset=offset,
        top=top,
        floor=floor,
        gap=gap,
        span=float(strength * gap),
        command=dict(near=cmd_near, far=cmd_far),
        gauge_fallback=gauge_fallback,
        sam_f030_iou=sam_iou,
        gt_fg_frac=float(gt_bin.mean()),
        mask_f030_frac=float(mask_f030.mean()),
        edge_pixels=int(edge.sum()),
        sharp_near_pixels=int(sharp_near.sum()),
        sharp_far_pixels=int(sharp_far.sum()),
        inside_fg_pixels=int(inside_fg.sum()),
        rec_near_weight=float(recs[0].sum()),
        rec_far_weight=float(recs[1].sum()),
    )
    zones = dict(
        edge=edge.astype(np.uint8),
        sharp_near=sharp_near.astype(np.uint8),
        sharp_far=sharp_far.astype(np.uint8),
        inside_fg=inside_fg.astype(np.uint8),
        rec_near=recs[0].astype(np.float32),
        rec_far=recs[1].astype(np.float32),
        gt_fg=gt_bin.astype(np.uint8),
    )
    return meta, zones


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sealed-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--third-party", type=Path, default=Path(__file__).resolve().parents[3] / "third_party")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=30)
    p.add_argument("--step", type=int, default=1)
    args = p.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    units = list_sealed_units(args.sealed_root)[args.start : args.stop : args.step]

    third_party = args.third_party
    os.environ["SAM_BUNDLE"] = str(third_party / "ext-sam2-20261216")
    dp_net, dp_trans, _ = load_dp2("dpL", dp_root=third_party / "ext-depthpro2")
    sam_img = sam_image_predictor()
    sam_vid = sammodel(bundle=third_party / "ext-sam2-20261216")

    t0 = time.monotonic()
    for idx, unit in enumerate(units, 1):
        dest = args.out_root / unit.name
        if (dest / "meta.json").is_file() and (dest / "masks_ctrl.npy").is_file() and (dest / "dpL_25.npy").is_file():
            print(f"[SKIP] {unit.name}", flush=True)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        clip_dir = dest / "clip"
        clip_dir.mkdir(exist_ok=True)

        rgb = load_clip_rgb(unit)
        for i, im in enumerate(rgb):
            cv2.imwrite(str(clip_dir / f"{i:05d}.png"), im[:, :, ::-1])
        np.save(dest / "rgb_25.npy", rgb)

        # Frozen Depth Pro 2 L prior over the 25-frame clip
        q = quantize(dp2_disparity(dp_net, dp_trans, rgb))
        np.save(dest / "dpL_25.npy", q)

        # Blind SAM 2.1 mask on f030 (SAM's own top-ranked candidate, ZERO GT-IoU selection)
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
            # Extreme fallback if SAM returns empty mask on tiny object
            mask_f030 = (found[int(np.argmax([f.sum() for f in found]))] > 0).astype(bool)

        masks = track_bidirectional_mask(sam_vid, rgb, mask_f030, dest)
        np.save(dest / "masks_ctrl.npy", masks)

        profile, near_curve, end_val, prof_fb = safe_lens_profile(q, masks)
        np.savez_compressed(dest / "profile_ctrl.npz", profile=profile, near=near_curve, end=np.float32(end_val))

        meta, zones = compute_meta_and_zones(unit, mask_f030)
        meta["profile_fallback"] = prof_fb
        meta["mask_clip_fg_frac"] = float(masks.mean())
        np.savez_compressed(dest / "zones.npz", **zones)
        dump(dest / "meta.json", meta)
        print(
            f"[{idx}/{len(units)}] {unit.name} sam_iou={meta['sam_f030_iou']:.3f} "
            f"span={meta['span']:.2f}px gf={meta['gauge_fallback']} pf={prof_fb} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
