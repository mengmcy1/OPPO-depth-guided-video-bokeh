"""Explain an anomalous flow difference without changing the official result.

Re-evaluate the worst pair of each requested video under a common sub-stride
translation. Compare an identical central field of view at all shifts. The
model sees the same motion, with different phase relative to its sampling grid.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .metrics import tensor
from .motion_sequence import unpack
from .motion_variants import PRIORS, frame_path
from .stats import read


def fields(ref, pred, raft, dx):
    model, transform = raft
    x = torch.stack([ref, pred], 1)
    h, w = x.shape[-2:]
    if dx:
        x = F.pad(x.flatten(0, 1), (1, 1, 0, 0), mode="replicate")[:, :, :, 1-dx:1-dx+w].reshape_as(x)
    a, b = transform(x[0], x[1])
    field = model(a, b)[-1]
    delta = (field[1] - field[0]).abs().mean(0)
    inner = (slice(16, h - 16), slice(16+dx, w-16+dx))
    magnitude = field.norm(dim=1)
    return {
        "dx": dx, "fd": delta.mean().item(), "interior": delta[inner].mean().item(),
        "area_gt32px": [(z[inner] > 32).float().mean().item() for z in magnitude],
        "p99_px": [torch.quantile(z[inner], 0.99).item() for z in magnitude],
        "fraction_fd_gt32": (delta * (delta > 32)).sum().item() / max(delta.sum().item(), 1e-8),
    }


@torch.inference_mode()
def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    raft = load_raft()
    results = []
    for code in args.clips:
        path = args.data / "more" / code
        for p in PRIORS:
            stats = read(args.root / "sequence-scores" / code / f"{p}.json")
            for k in ("motion_gs", "ATB"):
                row = stats["values"][k]
                j = int(np.argmax(row["pair_fd"]))
                ref = np.load(path / "target.npy", "r")[j:j + 2].copy()
                if k == "ATB":
                    pred = np.load(path / f"ATB-cluster-{p}.npy", "r")[j:j + 2].copy()
                else:
                    pred = np.stack([unpack(frame_path(args.root / "sequence", code, p, i))[0][k]
                                     for i in (j, j+1)])
                a, b = tensor(ref), tensor(pred)
                values = [fields(a, b, raft, dx) for dx in (0, -1, 1)]
                np.testing.assert_allclose(values[0]["fd"], row["pair_fd"][j], atol=2e-5, rtol=1e-4)
                result = dict(code=code, prior=p, arm=k, first=j+1, rm=row["pair_rm"][j], shifts=values)
                results.append(result)
                print(code, p, k, j+1, [round(x["interior"], 4) for x in values], flush=True)
    dump(args.out, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "root", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--clips", nargs="+", required=True)
    run(parser.parse_args())
