"""Fixed-support real-video metrics for motion evidence and Gaussian extent."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.ff_video_io import dump

from .davis import EXAMPLES
from .motion_variants import PRIORS, frame_path, read_frames
from .step_score import gather, video
from .visibility_sequence import ARMS


def load_pred(args, code, p, j, base):
    images = {}
    maps = {}
    for name, folder in (("motion", args.predicted), ("held", args.remembered), ("site", args.site)):
        with np.load(frame_path(folder, code, p, j)) as z:
            active = bool(z["active"])
            for tag in ARMS if name == "motion" else ("fixed",):
                k = tag if name == "motion" else name
                images[k] = base + z[tag] if active else base
            maps[name + "_weight"] = z["weight"] if active else np.zeros(base.shape[:2], "uint8")
    return images, maps


def loader(args, p, j):
    preds, maps = gather(args, p, j)
    images, weights = load_pred(args, "goat", p, j, preds["original"])
    preds.update(images)
    maps.update(weights)
    return preds, maps


def effects(args):
    out = {}
    for code in EXAMPLES:
        group = {}
        for p in PRIORS:
            rows = []
            for j in range(25):
                base = read_frames(args.real / p / code / f"{j:05}.npz")["after"]
                frames, maps = load_pred(args, code, p, j, base)
                stats = {k: float(w.mean() / 255) for k, w in maps.items()}
                for k, v in frames.items():
                    d = abs(v.astype("i2") - base)
                    stats[k] = dict(
                        mae=float(d.mean()),
                        delta=int(d.any(2).sum()),
                        over_8=int((d.max(2) > 8).sum()),
                        max=int(d.max()),
                    )
                rows.append(stats)
            group[p] = dict(weight={k: np.mean([t[k] for t in rows]) for k in maps})
            for k in frames:
                group[p][k] = dict(
                    n=sum(r[k]["max"] > 0 for r in rows),
                    mae=np.mean([t[k]["mae"] for t in rows]),
                    changed=sum(t[k]["delta"] for t in rows),
                    over_8=sum(t[k]["over_8"] for t in rows),
                    max=max(t[k]["max"] for t in rows),
                )
        out[code] = group
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("real", "predicted", "rays", "steps", "remembered", "site", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    args.pred = [args.steps / "checked"]
    cv2.setNumThreads(1)
    scores = {p: video(args, p, loader=loader) for p in PRIORS}
    out = dict(rock=scores, other=effects(args))
    dump(args.out / "summary.json", out)
