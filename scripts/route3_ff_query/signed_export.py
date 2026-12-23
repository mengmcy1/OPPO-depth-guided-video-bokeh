"""Pack the three small auxiliary weights into a portable local directory.

The existing optical baseline and video front-end models stay in their
original locations. This export contains no input video or external assets.
"""

import argparse
from pathlib import Path

import torch

from src.ff_motion_cover import MotionCover
from src.ff_order_context import OrderContext
from src.ff_signed_layers import OrderedGaussians
from src.ff_video_io import dump

from .assets import PORTABLE


def pack(models, dest):
    entries = {}
    for key, model, path in models:
        tensors = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(tensors, strict=True)
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Non-finite model parameters")
        entries[key] = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "bytes": path.stat().st_size,
        }
    dest.mkdir(exist_ok=False, parents=True)
    for name, _, path in models:
        with (dest / name).open("xb") as f:
            f.write(path.read_bytes())
    dump(
        dest / "manifest.json",
        dict(
            format=1,
            materialization="LocalGS 3",
            files=entries,
            grid=[1024, 576],
            order_grid=[256, 144],
            unit_radius=6.4,
            layers=["near", "subject", "middle", "background"],
        ),
    )
    return entries


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "context", "archive"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--dest", type=Path, default=PORTABLE.parent / "surfaces-20261223")
    args = cli.parse_args()
    torch.set_num_threads(2)
    items = [
        ("motion_gs.pt", MotionCover(), args.archive / "models/motion_gs/ema.pt"),
        ("signed.pt", OrderedGaussians(), args.root / "weights/joint/ema.pt"),
        ("order.pt", OrderContext(), args.context / "weights/temporal/ema.pt"),
    ]
    print(pack(items, args.dest))
