"""Predict low-resolution signed order by video, without any camera commands."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from src.ff_order_context import OrderContext

from .motion_variants import PRIORS, store_arrays
from .stats import read


def predictor(dir, device="cuda"):
    cfg = read(dir / "config.json")
    # Do not force channels_last on the temporal 5-D convolutions.
    model = OrderContext(not cfg["single"])
    model.load_state_dict(torch.load(dir / "ema.pt", map_location="cpu", weights_only=True))
    return model.eval().to(device)


def cue(net, color, guide, anchors):
    device = next(net.parameters()).device
    x = torch.as_tensor(np.concatenate([color, guide], axis=1), device=device)[None]
    a = torch.as_tensor(anchors, device=device)[None].float()
    y = net(x, a)[0]
    if not torch.isfinite(y).all():
        raise FloatingPointError("Non-finite signed role")
    return y


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    start = time.monotonic()
    net = predictor(args.out / "weights" / args.run)
    for p in PRIORS:
        for i in range(24):
            code = f"path-{i:02}"
            dest = args.out / "roles" / args.run / code / (p + ".npz")
            if dest.exists():
                continue
            with np.load(args.out / "dynamic" / (code + ".npz")) as z:
                value = cue(net, z["color"], z[p], z[p + "_focus"])
                # A continuous signed guide without access to labels. The
                # scale of 0.05 is in normalized input-disparity units.
                guide = z[p][:, 0].astype("f") / 255.0
                direct = 20.0 * (guide - z[p + "_focus"][:, None, None])
            store_arrays(dest, dict(y=value.cpu().half().numpy(), direct=direct.astype("e")))
            print(p, i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--run", required=True)
    run(cli.parse_args())
