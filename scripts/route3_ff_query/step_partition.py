"""Attribute changes to real layer boundaries and texture interiors in the 48-clip proxy.

Ground truth masks are evaluation only. A line in a flat background asset
is part of its texture even if it looks like a nearer object to a monocular prior.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from src.ff_video_io import dump

from .edge_sequence_score import load_frames
from .more import COUNT, H, W
from .motion_variants import PRIORS, frame_path
from .stats import db, read


def regions(row, track, j, shape=(576, 1024)):
    h, w = shape
    # Match the reference's central shutter instant, including the two
    # synthetic bars / the slotted middle surface. Preserve the footprint of
    # the tracked layer also when an inserted occluder hides part of it.
    main = cv2.resize(track.astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    labels = main.astype("uint8")
    if row["kind"] in ("front", "middle"):
        y, x = np.ogrid[:h, :w]
        vx, vy = row["extra_velocity"]
        t = j - (COUNT - 1) * 0.5
        u = (x + 0.5) * W / w - 0.5 - t * vx
        v = (y + 0.5) * H / h - 0.5 - t * vy
        line = u - row["extra_x"] + row["extra_slope"] * (v - H / 2.0)
        if row["kind"] == "front":
            cover = np.minimum(abs(line), abs(line - 127.0)) < row["extra_width"] * 0.5
        else:
            cover = (
                np.minimum(line - 34 * np.sin(v / 64), np.maximum(0.5 * v - 66.0, np.cos(u / 22.0) * 27.0))
                > 0
            ) & ~main
        labels[cover] = 2

    # Widen twice. The larger distance leaves room for lens displacement
    # and exposure-time effects. Neither map is used by the predictor.
    def band(r):
        return cv2.morphologyEx(labels, cv2.MORPH_GRADIENT, np.ones((2 * r + 1, 2 * r + 1), "uint8")) != 0

    short, wide = band(4), band(12)
    return short.astype("uint8") + wide.astype("uint8")


def run(args):
    cv2.setNumThreads(1)
    source = SimpleNamespace(archive=args.archive, frames=args.reference)
    bins = ("over12", "5to12", "within4")
    rows = read(args.plan)
    reports = []
    for row in rows:
        code = row["code"]
        root = args.data / "more" / code
        gt = np.load(root / "target.npy", mmap_mode="r")
        track = np.unpackbits(np.load(root / "masks.npy"), axis=2)
        assert track.shape == (COUNT, H, W)
        for p in PRIORS:
            vals = np.zeros((3, 3), "d")
            for j in range(COUNT):
                with np.load(frame_path(args.frames, code, p, j)) as archive:
                    if not archive["active"]:
                        continue
                    delta = archive[args.arm]
                changed = delta.any(2)
                if not changed.any():
                    continue
                before = load_frames(source, code, j, p)["after"]
                zone = regions(row, track[j], j)[changed]
                ref = gt[j][changed]
                ones = np.ones(len(ref))
                stack = [ones]
                for value in (before[changed], before[changed] + delta[changed]):
                    stack.append(np.square((value.astype("d") - ref) / 255.0).mean(-1))
                vals += np.stack([np.bincount(zone, weights=v, minlength=3) for v in stack], 1)
            reports.append(dict(code=code, kind=row["kind"], prior=p, totals=vals.tolist()))
        if len(reports) % 16 == 0:
            print(code, flush=True)
    summary = {}
    for p in PRIORS:
        vals = np.sum([r["totals"] for r in reports if r["prior"] == p], 0)
        data = {}
        for k, (n, raw, pred) in zip(bins, vals, strict=True):
            data[k] = dict(
                changed=int(n),
                fraction=n / vals[:, 0].sum(),
                before=db(n, raw),
                after=db(n, pred),
                raw_sse=raw,
                updated_sse=pred,
                change=pred - raw,
            )
        summary[p] = data
    dump(args.out / "clips.json", reports)
    dump(args.out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("frames", "data", "archive", "reference", "out", "plan"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument(
        "--arm", choices=["checked", "net", "fixed", "flat", "deep", "collapse"], default="checked"
    )
    run(cli.parse_args())
