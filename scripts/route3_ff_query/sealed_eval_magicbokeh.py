"""Track A controlled optical evaluation of MagicBokeh (CVPR 2026) on the 30 sealed 3D scenes.

Uses the exact same frozen inputs as Ours, SHARP, ATB, and Dr.Bokeh:
  - f030 RGB (512x512)
  - Shared dpL calibrated disparity gauge g (subject=1, backing median=0)
  - Exact CoC-preserving mapping to MagicBokeh [0, 1] depth & K control
  - Exact same fixed f/1.4 near & far focus commands and blur radius
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.baselines.magicbokeh import OfficialMagicBokeh
from src.ff_disparity import RADIUS as CONTROL_STRENGTH
from src.ff_query_inference import RADIUS as UNIT_RADIUS
from src.ff_video_io import dump

from .sealed_eval_ours import load_gt_srgb, load_zones, score_image
from .sealed_prepare_inputs import CENTER, list_sealed_units


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sealed-root", type=Path, required=True)
    p.add_argument("--inputs-root", type=Path, required=True)
    p.add_argument("--optical-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--mb-repo", type=Path, required=True)
    p.add_argument("--mb-weights", type=Path, required=True)
    p.add_argument("--sd21-base", type=Path, required=True)
    p.add_argument("--prompt", default="high quality,")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=30)
    p.add_argument("--step", type=int, default=1)
    args = p.parse_args()

    torch.manual_seed(42)
    adapter = OfficialMagicBokeh(
        args.mb_repo.resolve(),
        args.mb_weights.resolve(),
        args.sd21_base.resolve(),
    )
    # Replace pickled XFormersAttnProcessor with exact PyTorch 2.x SDPA without touching LoRA layers
    from diffusers.models.attention_processor import AttnProcessor2_0
    for mod in adapter.model.modules():
        if hasattr(mod, "processor") and "XFormers" in type(mod.processor).__name__:
            mod.processor = AttnProcessor2_0()

    units = sorted([d for d in args.inputs_root.resolve().iterdir() if d.is_dir()])[args.start : args.stop : args.step]
    scores_dir = args.out_root.resolve() / "scores"
    frames_dir = args.out_root.resolve() / "frames"
    scores_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    for idx, unit in enumerate(units, 1):
        name = unit.name
        out_json = scores_dir / f"{name}.json"
        if out_json.is_file():
            print(f"[SKIP] {name}", flush=True)
            continue

        inp_dir = args.inputs_root.resolve() / name
        opt_dir = args.optical_root.resolve() / name
        meta = json.loads((inp_dir / "meta.json").read_text())
        rgb_u8 = np.load(inp_dir / "rgb_25.npy")[CENTER]
        img_pil = Image.fromarray(rgb_u8, mode="RGB")
        with np.load(inp_dir / "profile_ctrl.npz") as pz:
            profile = pz["profile"][CENTER].astype(np.float32) / 255.0
            near_c = float(pz["near"][CENTER])

        g = 1.0 + (0.8 * CONTROL_STRENGTH / UNIT_RADIUS) * (profile - near_c)
        lo, hi = float(g.min()), float(g.max())
        span = max(hi - lo, 1e-6)
        dn = np.clip((g - lo) / span, 0.0, 1.0)
        q_u8 = np.rint(dn * 255.0).astype(np.uint8)
        depth_pil = Image.fromarray(q_u8, mode="L")

        gt = load_gt_srgb(opt_dir)
        zones = load_zones(inp_dir)

        t0 = time.monotonic()
        scores = {}
        frames = {}
        for shot_i, shot in enumerate(("near", "far")):
            focus_g, rad_px = meta["command"][shot]
            fn = float(np.clip((float(focus_g) - lo) / span, 0.0, 1.0))
            K = float(rad_px) * span
            prepared = adapter.prepare(img_pil, depth_pil, fn, K)
            torch.manual_seed(42 + idx * 10 + shot_i)
            with torch.no_grad():
                out_cuda = adapter.forward_cuda(prepared, prompt=args.prompt)
            out_pil = adapter.to_pil(out_cuda, img_pil)
            pred_u8 = np.asarray(out_pil, dtype=np.uint8)
            pred_t = torch.as_tensor(pred_u8.astype(np.float32) / 255.0, device="cuda").permute(2, 0, 1)
            scores[shot] = score_image(pred_t, gt[shot], zones[shot])
            frames[f"{shot}-magicbokeh"] = pred_u8
        dt = time.monotonic() - t0

        np.savez_compressed(frames_dir / f"{name}.npz", **frames)
        dump(
            out_json,
            dict(
                scene_id=name,
                partition=meta["partition"],
                category=meta["category"],
                scores={"magicbokeh": scores},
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
