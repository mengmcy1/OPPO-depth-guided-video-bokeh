"""Track B: Fully automatic official CLI evaluation on the 30 sealed 25-frame clips.

Invokes the exact frozen official entrypoint:
  python -m route3_ff_query.infer <clip_dir> <dest> --scales 1 [--static-refine]
with ZERO ground-truth labels, ZERO clicks, and ZERO GT-IoU mask selection.

Evaluates:
  - Automatic linked subject mask IoU vs GT on f030 (and failure rate)
  - Official --static-refine acceptance rate & 0-pixel identity on rejected clips
  - Official Focus() auto-focus depth std and max adjacent-frame jump (mean & global max)
  - Inter-frame RAFT-warped temporal flicker (fg / rim / bg) across the 25 continuous frames
  - End-to-end wall-clock runtime
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.ff_query_flow import raw_flow
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .sealed_prepare_inputs import CENTER, list_sealed_units


def run_official_cli(clip_dir: Path, dest: Path, static_refine: bool):
    if (dest / "run.json").is_file() and (dest / "take-00").is_dir():
        pngs = sorted((dest / "take-00").glob("*.png"))
        if len(pngs) == 25:
            return dict(status="cached", exit_code=0, wall_s=None, error=None)
    import shutil

    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-B",
        "-u",
        "-m",
        "route3_ff_query.infer",
        str(clip_dir),
        str(dest),
        "--scales",
        "1",
    ]
    if static_refine:
        cmd.append("--static-refine")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{Path.cwd()}:{Path.cwd() / 'scripts'}"
    t0 = time.monotonic()
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    (dest.parent / f"{dest.name}.stdout.log").write_text(res.stdout)
    (dest.parent / f"{dest.name}.stderr.log").write_text(res.stderr)
    return dict(
        status="ok" if res.returncode == 0 else "failed",
        exit_code=int(res.returncode),
        wall_s=round(dt, 2),
        error=(res.stderr.strip().splitlines()[-1] if res.returncode != 0 and res.stderr.strip() else None),
    )


def load_take_frames(dest: Path):
    pngs = sorted((dest / "take-00").glob("*.png"))
    if len(pngs) != 25:
        raise RuntimeError(f"Expected 25 output frames in {dest/'take-00'}, got {len(pngs)}")
    return np.stack([cv2.imread(str(p), cv2.IMREAD_COLOR)[:, :, ::-1] for p in pngs], axis=0)


@torch.inference_mode()
def compute_temporal_flicker(frames_a, frames_b, rgb_in, gt_mask_f030, raft):
    """RAFT-warped inter-frame temporal L1 difference (in 0..255 scale) on fg / rim / bg."""
    n, h, w = rgb_in.shape[:3]
    # Compute forward flow between consecutive input frames t -> t+1
    # Warp frame t+1 back to frame t and measure L1 residual on valid non-occluded pixels
    fg_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    m0 = gt_mask_f030.astype(np.uint8)
    rim0 = (cv2.dilate(m0, fg_k) - cv2.erode(m0, fg_k)) > 0

    def measure(frames):
        if frames.shape[1:3] != (h, w):
            frames = np.stack([cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) for im in frames])
        t_im = torch.as_tensor(frames.copy(), device="cuda").permute(0, 3, 1, 2).float()
        y, x = torch.meshgrid(torch.arange(h, device="cuda"), torch.arange(w, device="cuda"), indexing="ij")
        sums = dict(all=0.0, rim=0.0, fg=0.0, bg=0.0)
        cnts = dict(all=0.0, rim=0.0, fg=0.0, bg=0.0)
        rim_t = torch.as_tensor(rim0, device="cuda")
        fg_t = torch.as_tensor(m0 > 0, device="cuda")
        bg_t = ~fg_t & ~rim_t
        for j in range(n - 1):
            fl = raw_flow(*raft, rgb_in[j], rgb_in[j + 1 : j + 2], pairs=1)[0]
            fwd, bwd = fl[0].float(), fl[1].float()  # (H, W, 2)
            gx = (x.float() + fwd[..., 0] + 0.5) * (2.0 / w) - 1.0
            gy = (y.float() + fwd[..., 1] + 0.5) * (2.0 / h) - 1.0
            grid = torch.stack([gx, gy], dim=-1)[None]
            inside = (gx.abs() <= 0.99) & (gy.abs() <= 0.99)
            bwd_w = F.grid_sample(bwd.permute(2, 0, 1)[None], grid, align_corners=False)[0].permute(1, 2, 0)
            ok = inside & ((fwd + bwd_w).norm(dim=-1) < 1.5)
            warped_next = F.grid_sample(t_im[j + 1 : j + 2], grid, align_corners=False)[0]
            diff = (t_im[j] - warped_next).abs().mean(dim=0)
            for k_z, m_z in (("all", ok), ("rim", ok & rim_t), ("fg", ok & fg_t), ("bg", ok & bg_t)):
                c = float(m_z.sum())
                if c > 0:
                    sums[k_z] += float(diff[m_z].sum())
                    cnts[k_z] += c
        return {k: round(sums[k] / cnts[k], 4) if cnts[k] > 0 else None for k in sums}

    return measure(frames_a), (measure(frames_b) if frames_b is not None else None)


def focus_stats(run_json: dict):
    fd = run_json.get("focus_depth", [])
    if not fd:
        return dict(std=None, max_jump=None, mean=None)
    arr = np.asarray(fd, dtype=np.float64)
    jumps = np.abs(np.diff(arr)) if len(arr) > 1 else np.array([0.0])
    return dict(
        mean=round(float(arr.mean()), 4),
        std=round(float(arr.std()), 4),
        max_jump=round(float(jumps.max()), 4),
        min=round(float(arr.min()), 4),
        max=round(float(arr.max()), 4),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sealed-root", type=Path, required=True)
    p.add_argument("--inputs-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=30)
    p.add_argument("--step", type=int, default=1)
    args = p.parse_args()

    units = list_sealed_units(args.sealed_root)[args.start : args.stop : args.step]
    scores_dir = args.out_root / "scores"
    runs_dir = args.out_root / "runs"
    scores_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    raft = None
    t0 = time.monotonic()
    for idx, unit in enumerate(units, 1):
        name = unit.name
        out_json = scores_dir / f"{name}.json"
        if out_json.is_file():
            print(f"[SKIP] {name}", flush=True)
            continue

        inp_dir = args.inputs_root / name
        clip_dir = inp_dir / "clip"
        meta = json.loads((inp_dir / "meta.json").read_text())
        rgb_in = np.load(inp_dir / "rgb_25.npy")
        with np.load(inp_dir / "zones.npz") as zz:
            gt_fg = zz["gt_fg"] > 0

        dest_def = runs_dir / name / "default"
        dest_sr = runs_dir / name / "static_refine"

        r_def = run_official_cli(clip_dir, dest_def, static_refine=False)
        r_sr = run_official_cli(clip_dir, dest_sr, static_refine=True)

        rec = dict(
            scene_id=name,
            partition=meta["partition"],
            category=meta["category"],
            default_run=r_def,
            static_refine_run=r_sr,
        )

        if r_def["exit_code"] == 0:
            rj_def = json.loads((dest_def / "run.json").read_text())
            with np.load(dest_def / "controls.npz") as cz:
                masks_auto = cz["masks"]
            # Crop ROI from 1280x720 letterboxed mask back to 512x512
            roi = rj_def.get("roi_720", [0, 0, masks_auto.shape[2], masks_auto.shape[1]])
            rx, ry, rw, rh = roi
            m_crop = masks_auto[CENTER, ry : ry + rh, rx : rx + rw]
            m_512 = cv2.resize(m_crop.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST_EXACT) > 0
            auto_iou = float((m_512 & gt_fg).sum() / max(1, (m_512 | gt_fg).sum()))
            rec["auto_linked_f030_iou"] = round(auto_iou, 4)
            rec["auto_linked_f030_frac"] = round(float(m_512.mean()), 4)
            rec["default_focus"] = focus_stats(rj_def)
            rec["default_misses"] = int(len(rj_def.get("misses", [])))
            rec["default_seconds"] = rj_def.get("seconds")

            frames_def = load_take_frames(dest_def)
            frames_sr = None
            if r_sr["exit_code"] == 0:
                rj_sr = json.loads((dest_sr / "run.json").read_text())
                sr_info = rj_sr.get("static_refine", {})
                rec["static_refine_used"] = bool(sr_info.get("used", False))
                rec["static_refine_accepted_kfs"] = len(sr_info.get("accepted_keyframes", []))
                rec["static_refine_total_kfs"] = int(sr_info.get("total_keyframes", 0))
                rec["static_refine_focus"] = focus_stats(rj_sr)
                rec["static_refine_seconds"] = rj_sr.get("seconds")
                frames_sr = load_take_frames(dest_sr)
                max_px_diff = int(np.abs(frames_def.astype(np.int16) - frames_sr.astype(np.int16)).max())
                mean_px_diff = round(float(np.abs(frames_def.astype(np.float32) - frames_sr.astype(np.float32)).mean()), 4)
                rec["sr_vs_def_max_px_diff"] = max_px_diff
                rec["sr_vs_def_mean_px_diff"] = mean_px_diff

            if raft is None:
                raft = load_raft()
            fl_def, fl_sr = compute_temporal_flicker(frames_def, frames_sr, rgb_in, gt_fg, raft)
            rec["flicker_default"] = fl_def
            rec["flicker_static_refine"] = fl_sr

        dump(out_json, rec)
        print(
            f"[{idx}/{len(units)}] {name} def={r_def['exit_code']} sr={r_sr['exit_code']} "
            f"auto_iou={rec.get('auto_linked_f030_iou')} sr_used={rec.get('static_refine_used')} "
            f"diff={rec.get('sr_vs_def_max_px_diff')} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
