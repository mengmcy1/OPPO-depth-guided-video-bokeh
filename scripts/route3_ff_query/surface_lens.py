"""Render a grid of focus and aperture settings from a saved local Gaussian scene.

Example from the project root with one assigned CUDA device:
python -m route3_ff_query.surface_lens outputs/shot/scene-00012.npz outputs/replay --focus 1 .5 0 --scales 0 1 1.5
"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_gs_scene import LocalGS
from src.ff_quadrature import pupil
from src.ff_query_inference import RADIUS
from src.ff_step_inference import composite, load_patch
from src.ff_surface_video import render_byte
from src.ff_video_io import dump


def load(path, *, raw=False):
    scene = LocalGS.load(path)
    blocks=[]
    if not raw and path.name.startswith("scene-"):
        for prefix in ("step-","cross-"):
            companion=path.with_name(prefix+path.name[6:])
            if companion.is_file():blocks.append(load_patch(companion))
    if len(blocks)>1:return scene,tuple(blocks)
    return scene,blocks[0] if blocks else None


def patches(block):
    if block is None:return ()
    return block if isinstance(block,tuple)else (block,)


def limit(block):
    return min(b.bank.maximum for b in patches(block))


def shot(scene, block, disk, focus, scale, *, cull=False):
    radius = RADIUS * scale
    if block is not None and (radius > limit(block) + 1e-5 or not 0.0 <= focus <= 1.0):
        raise ValueError("Outside saved patch range. Use --raw for the Gaussian surfaces alone.")
    im = render_byte(scene, disk, focus, radius, cull=cull)
    for surface in patches(block):
        im=composite(im,surface,disk,radius,focus)
    return im


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    scene, block = load(args.source, raw=args.raw)
    if not all(np.isfinite(x) for x in args.focus) or not all(0 <= s <= 4 for s in args.scales):
        raise ValueError("Invalid camera controls")
    if any(abs(x) > 4 for x in args.focus):
        raise ValueError("Focus outside local camera range")
    if block is not None and (
        max(args.scales) * RADIUS > limit(block) + 1e-5 or min(args.focus) < 0 or max(args.focus) > 1
    ):
        raise ValueError("Camera outside saved step range. Use --raw for the Gaussian surfaces alone.")
    disk = pupil(args.samples, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    args.dest.mkdir(parents=True, exist_ok=False)
    shots = []
    for i, scale in enumerate(args.scales):
        for j, focus in enumerate(args.focus):
            image = shot(scene, block, disk, focus, scale, cull=args.cull_transparent)
            path = args.dest / f"aperture-{i:02}-focus-{j:02}.png"
            if not cv2.imwrite(str(path), image[:, :, ::-1]):
                raise OSError(path)
            shots.append(dict(file=path.name, focus=focus, scale=scale))
    dump(
        args.dest / "settings.json",
        dict(
            source=args.source.name,
            k=args.samples,
            patch=block is not None,
            patch_count=len(patches(block)),
            cull=args.cull_transparent,
            layers=4 if scene.middle is not None else 3 if scene.blocker is not None else 2,
            frames=shots,
        ),
    )
    print(args.source.name, len(shots), "settings")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--focus", nargs="+", type=float, default=[1.0, 0.5, 0.0])
    cli.add_argument("--scales", nargs="+", type=float, default=[0.0, 1.0, 1.5])
    cli.add_argument("--samples", type=int, default=32)
    cli.add_argument("--cull-transparent", action="store_true")
    cli.add_argument("--raw", action="store_true", help="Omit the saved local step overlay if present")
    a = cli.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        cli.error("Select a CUDA device explicitly")
    if not 1 <= a.samples <= 256 or a.samples > 1 and a.samples % 2:
        cli.error("Use one or an even number of samples")
    run(a)
