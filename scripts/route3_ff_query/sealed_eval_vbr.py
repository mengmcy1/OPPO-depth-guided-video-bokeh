"""Track A controlled optical evaluation of Refocusing-Any-Video / VBR (SIGGRAPH Asia 2026) on 30 3D scenes.

Uses the exact same frozen inputs as Ours, SHARP, ATB, Dr.Bokeh, and MagicBokeh:
  - 14-frame RGB window centered on f030 (indices 6..19 of rgb_25.npy, f030 at index 6)
  - Shared dpL calibrated disparity gauge g across all 14 frames
  - Exact signed CoC defocus map: (g - focus_g) * (2 * rad_px) / MAX_COC (matching VBR's signed CoC / 100.0 convention)
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.ff_disparity import RADIUS as CONTROL_STRENGTH
from src.ff_query_inference import RADIUS as UNIT_RADIUS
from src.ff_video_io import dump

from .sealed_eval_ours import load_gt_srgb, load_zones, score_image
from .sealed_prepare_inputs import CENTER

WIN_START = CENTER - 6   # 6
WIN_END = CENTER + 8     # 20 (14 frames total; CENTER=12 is at local index 6)
LOCAL_CENTER = CENTER - WIN_START  # 6
MAX_COC = 100.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs-root", type=Path, required=True)
    p.add_argument("--optical-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--rav-repo", type=Path, required=True)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--coc-scale", type=float, default=2.0, help="2.0 converts blur radius to CoC diameter")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=30)
    p.add_argument("--step", type=int, default=1)
    args = p.parse_args()

    rav_repo = args.rav_repo.resolve()
    sys.path.insert(0, str(rav_repo))
    from inference.refocus_depth import load_model, run_inference_chunk

    vbr_args = SimpleNamespace(
        pretrained_model=str(rav_repo / "checkpoints/svdh"),
        checkpoint=str(rav_repo / "checkpoints/vbr_weights/checkpoint-100000"),
        checkpoint2=None,
        device="cuda",
        fp16=True,
        decode_chunk_size=8,
        motion_bucket_id=0,
        guidance_scale=1.5,
        reconstruction_guidance=0.0,
        noise_aug_strength=0.02,
        num_inference_steps=args.steps,
        zero_clip_emb=False,
    )
    pipeline, device, weight_dtype = load_model(vbr_args)

    inputs_root = args.inputs_root.resolve()
    optical_root = args.optical_root.resolve()
    out_root = args.out_root.resolve()
    units = sorted([d for d in inputs_root.iterdir() if d.is_dir()])[args.start : args.stop : args.step]
    scores_dir = out_root / "scores"
    frames_dir = out_root / "frames"
    scores_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    for idx, unit in enumerate(units, 1):
        name = unit.name
        out_json = scores_dir / f"{name}.json"
        if out_json.is_file():
            print(f"[SKIP] {name}", flush=True)
            continue

        inp_dir = inputs_root / name
        opt_dir = optical_root / name
        meta = json.loads((inp_dir / "meta.json").read_text())
        rgb_14 = np.load(inp_dir / "rgb_25.npy")[WIN_START:WIN_END]  # [14, H, W, 3]
        with np.load(inp_dir / "profile_ctrl.npz") as pz:
            prof_14 = pz["profile"][WIN_START:WIN_END].astype(np.float32) / 255.0
            near_14 = pz["near"][WIN_START:WIN_END].astype(np.float32)[:, None, None]

        g_14 = 1.0 + (0.8 * CONTROL_STRENGTH / UNIT_RADIUS) * (prof_14 - near_14)  # [14, H, W]

        # Video tensor [1, 14, 3, H, W] in [-1, 1] (fp32; pipeline handles dtype)
        vid_np = (rgb_14.astype(np.float32) / 255.0) * 2.0 - 1.0
        vid_t = torch.from_numpy(vid_np).permute(0, 3, 1, 2).unsqueeze(0).float()

        gt = load_gt_srgb(opt_dir)
        zones = load_zones(inp_dir)

        t0 = time.monotonic()
        scores = {}
        frames = {}
        for shot_i, shot in enumerate(("near", "far")):
            focus_g, rad_px = meta["command"][shot]
            # Signed CoC normalized by MAX_COC=100.0, matching VBR preprocess_depth_frames
            defocus = (g_14 - float(focus_g)) * (float(rad_px) * args.coc_scale) / MAX_COC
            defocus = np.clip(defocus, -1.0, 1.0).astype(np.float32)
            def_t = torch.from_numpy(defocus).unsqueeze(1).repeat(1, 3, 1, 1).unsqueeze(0).float()
            torch.manual_seed(42 + idx * 10 + shot_i)
            out_14 = run_inference_chunk(pipeline, vid_t, def_t, vbr_args, device)  # [14, 3, H, W] in [0, 1]
            pred_t = out_14[LOCAL_CENTER].to(device="cuda", dtype=torch.float32).clamp(0.0, 1.0)
            scores[shot] = score_image(pred_t, gt[shot], zones[shot])
            frames[f"{shot}-vbr"] = np.rint(pred_t.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
        dt = time.monotonic() - t0

        np.savez_compressed(frames_dir / f"{name}.npz", **frames)
        dump(
            out_json,
            dict(
                scene_id=name,
                partition=meta["partition"],
                category=meta["category"],
                scores={"vbr": scores},
                seconds=round(dt, 2),
            ),
        )
        db = lambda pair: -10 * np.log10(max(pair[1], 1e-12) / max(pair[0], 1e-12))
        print(
            f"[{idx}/{len(units)}] {name} near={db(scores['near']['full']):.2f} "
            f"far={db(scores['far']['full']):.2f} far_rec={db(scores['far']['recoverable']):.2f} ({dt:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
