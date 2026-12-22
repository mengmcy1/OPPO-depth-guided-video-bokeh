"""Score the fixed 25-frame real crop. No physical bokeh ground truth."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.ff_video_io import dump

from .halo_trace import luma
from .motion_variants import PRIORS
from .stats import read
from .step_score import gather, video
from .visibility_real import ROI, TOP


def load(args, p, j):
    base, maps = gather(args, p, j)
    base = {k: v for k, v in base.items() if k in ("original", "input", "atb", "net")}
    ref = base["original"]
    area = read(args.rays / f"{j + 1:02}" / (p + ".json"))
    y, x = area["top"], area["left"]
    with np.load(args.rays / f"{j + 1:02}" / (p + "-inputs.npz")) as z:
        b = z["row"] & (z["offset"] >= -4) & (z["offset"] <= 6)
    mask = np.zeros(ref[ROI].shape[:2], bool)
    mask[y - TOP : y - TOP + 180, x : x + 260] = b
    with np.load(args.records / p / f"{j:05}.npz") as z:
        np.testing.assert_array_equal(maps["area"][ROI], z["valid"])
        for k in z.files:
            if k.startswith("view_"):
                trial = ref.copy()
                trial[ROI] += z[k]
                base[k[5:]] = trial
    trials = {name: luma(im[ROI])[mask] for name, im in base.items()}
    row = {}
    for name, vals in trials.items():
        err = abs(vals - trials["local"])
        row[name] = [float(err.sum()), int(err.size), int((err > 2).sum()), float(err.max())]
    args.differences.append(row)
    return base, maps


def summarize(args, p):
    folder = args.records / p
    meta = read(folder / "ready.json")
    rows = [read(folder / f"{j:05}.json") for j in range(25)]

    def totals(key):
        return {a: sum(row[key][a] for row in rows) for a in rows[0][key]}

    budget = totals("budget")
    usage = totals("used")
    losses = [r["input_loss"] for r in rows if r["input_loss"]["valid"]]
    count = sum(v["valid"] for v in losses)
    cost = {
        k: (sum(v[k] * v["valid"] for v in losses) / count if count else None) for k in ("initial", "updated")
    }
    cost.update(valid=count, frames=len(losses))
    pin = {k: max(d["pin"][k] for d in rows) for k in rows[0]["pin"]}
    args.differences = []
    scores = video(args, p, loader=load)
    diffs = {}
    for k in args.differences[0]:
        rows = np.array([v[k] for v in args.differences])
        s, n, h = rows.sum(0)[:3]
        diffs[k] = dict(mae=s / n, frac_gt2=h / n, maximum=rows[:, 3].max(), n=int(n))
    return dict(
        meta=meta,
        full_budget=budget,
        usage=usage,
        pin_max_error=pin,
        donor_loss=cost,
        appearance=scores,
        change_from_local=diffs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("real", "records", "rays", "steps", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.pred = [args.steps / "real"]
    cv2.setNumThreads(1)
    dump(args.out / "summary.json", {p: summarize(args, p) for p in PRIORS})
