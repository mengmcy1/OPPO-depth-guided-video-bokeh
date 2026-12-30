"""Track A controlled optical evaluation of SHARP baseline on the 30 sealed scenes.

Matches scripts/route3_ff_query/sharp_static.py exactly:
  - True focal length (in favor of baseline)
  - Shared blind SAM 2.1 mask on f030 for two-scalar depth gauge alignment (subject mean, backing median)
  - Shared fixed f/1.4 near & far focus commands and 32-pt split pupil disk
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_video_io import dump

from . import sharp_baseline
from .sealed_eval_ours import load_gt_srgb, load_zones, score_image, to_u8
from .sealed_prepare_inputs import CENTER, list_sealed_units


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sealed-root", type=Path, required=True)
    p.add_argument("--inputs-root", type=Path, required=True)
    p.add_argument("--optical-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--sharp", type=Path, default=Path(__file__).resolve().parents[3] / "third_party/ext-sharp-20261224")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=30)
    p.add_argument("--step", type=int, default=1)
    args = p.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(2)

    net = sharp_baseline.predictor(args.sharp)
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    units = list_sealed_units(args.sealed_root)[args.start : args.stop : args.step]

    scores_dir = args.out_root / "scores"
    frames_dir = args.out_root / "frames"
    scores_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    for idx, unit in enumerate(units, 1):
        name = unit.name
        out_json = scores_dir / f"{name}.json"
        if out_json.is_file():
            print(f"[SKIP] {name}", flush=True)
            continue

        inp_dir = args.inputs_root / name
        opt_dir = args.optical_root / name
        meta = json.loads((inp_dir / "meta.json").read_text())
        rgb = np.load(inp_dir / "rgb_25.npy")[CENTER]
        mask = np.load(inp_dir / "masks_ctrl.npy")[CENTER]
        gt = load_gt_srgb(opt_dir)
        zones = load_zones(inp_dir)

        t_sc = time.monotonic()
        focal = float(meta["focal_px"])
        g = sharp_baseline.scene(net, rgb, focal)
        rho = sharp_baseline.inverse_depth(g, (512, 512), focal)
        m_t = torch.as_tensor(mask, device="cuda")
        if (~m_t).sum() >= 50:
            top, floor = sharp_baseline.align(rho, mask)
        else:
            # 100%-foreground frame fallback (e.g. test_unseen_assets-008): use 10th percentile behind subject mean
            top = float(rho[m_t].mean())
            floor = float(torch.quantile(rho, 0.10))
            if top - floor < 1e-4:
                floor = top * 0.5

        pin = display(sharp_baseline.raster(g, (512, 512), focal)[0, ..., :3].permute(2, 0, 1))
        rgb_t = torch.as_tensor(rgb.copy(), device="cuda").float().permute(2, 0, 1) / 255.0
        pin_db = float(-10 * np.log10(max(float((pin - rgb_t).square().mean()), 1e-12)))

        scores = {}
        frames = {"pin-sharp": to_u8(pin)}
        for shot in ("near", "far"):
            cmd = torch.tensor(meta["command"][shot], device="cuda", dtype=torch.float32)
            im = display(sharp_baseline.refocus(g, (512, 512), focal, top, floor, cmd, disk))
            scores[shot] = score_image(im, gt[shot], zones[shot])
            frames[f"{shot}-sharp"] = to_u8(im)
        dt = time.monotonic() - t_sc

        np.savez_compressed(frames_dir / f"{name}.npz", **frames)
        dump(
            out_json,
            dict(
                scene_id=name,
                partition=meta["partition"],
                category=meta["category"],
                scores={"sharp": scores},
                pinhole_db=pin_db,
                gaussians=int(g.opacities.numel()),
                seconds=round(dt, 2),
            ),
        )
        db = lambda pair: -10 * np.log10(max(pair[1], 1e-12) / max(pair[0], 1e-12))
        print(
            f"[{idx}/{len(units)}] {name} pin={pin_db:.2f} near={db(scores['near']['full']):.2f} "
            f"far={db(scores['far']['full']):.2f} far_rec={db(scores['far']['recoverable']):.2f} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
