"""Foreground hit calibration on the native f/1.4 K16 aperture, B internal holdout."""

import argparse
import time

import torch

from route3_ff_optics.context import full_frame
from route3_ff_optics.data import OUT, dump, split
from route3_ff_optics.evaluate import counterfactual
from route3_ff_optics.motion import parse
from route3_ff_optics.train import Data
from route3_ff_optics.visibility import rays
from src.ff_optical_gs import render_one


def metrics(pred, label, known, edge):
    # Accumulate a background leak when a ray should hit foreground,
    # and foreground excess where an actual hit was on the background.
    fields = torch.stack(
        [
            known,
            known * edge[None, None],
            known * edge[None, None] * label,
            known * edge[None, None] * (1 - label),
        ],
        1,
    )
    n = fields.flatten(2).sum(2)
    err = (pred - label).abs().unsqueeze(1)
    brier = (fields * err.square()).flatten(2).sum(2)
    l1 = (fields * err).flatten(2).sum(2)
    flips = (fields * ((pred >= 0.5) != label.bool()).unsqueeze(1)).flatten(2).sum(2)
    return torch.stack([n, brier, l1, flips], 2).double().cpu().numpy()


@torch.inference_mode()
def evaluate(dest, arms):
    start = time.monotonic()
    nets, choices = parse(arms)
    dest.mkdir(parents=True)
    rows = []
    for i, name in enumerate(split()[1]):
        data = Data(name)
        x, y, _t, settings, _ = data.crop()
        xy, fg, valid = rays(name)
        cached = {}
        row = {}
        for a, (k, method, ctrl) in choices.items():
            key = (k, ctrl)
            if key not in cached:
                cached[key] = nets[k](counterfactual(full_frame(name, x, nets[k].observations), ctrl))
            _, p = render_one(cached[key], settings[[0, 2]], xy, method, visibility=True)
            row[a] = metrics(p, fg, valid, y[3]).tolist()
        rows.append({"scene": name, "results": row})
        print(name, round(time.monotonic() - start, 2), flush=True)
    dump(
        dest / "rays.json",
        {
            "rows": rows,
            "stop": 1.4,
            "focus": ["near", "far"],
            "zones": ["known", "edge", "covered", "open"],
            "totals": ["n", "brier_sse", "absolute_error", "misclassified"],
            "sec": time.monotonic() - start,
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    p.add_argument("dest")
    p.add_argument("arms", nargs="+")
    args = p.parse_args()
    evaluate(OUT / args.dest, args.arms)
