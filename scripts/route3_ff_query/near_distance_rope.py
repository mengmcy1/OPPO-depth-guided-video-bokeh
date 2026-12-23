"""Measure appearance along the narrow rope on the shooting clip.

The indexed rope is an evaluation-only region. The renderer never opens it.
Use contrast fluctuations inside the rope to estimate an apparent circular
radius, excluding nine pixels from the exterior on either side.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from route3_ff_motion.scene import disk_kernel

from src.ff_disparity import RADIUS
from src.ff_video_io import dump

from .extra_radius import luminance
from .extra_render import controls
from .extra_review import frame
from .motion_variants import PRIORS
from .near_distance_score import frames
from .stats import read

CLIP = "shooting"
GRID = np.r_[0.0, np.arange(0.75, 9.01, 0.25)]


def samples(raw, ids):
    rope = (ids == 3).astype("uint8")
    depth = cv2.distanceTransform(rope, cv2.DIST_L2, 5)
    valid = depth > 9.0
    valid[:10] = valid[-10:] = False
    if valid.sum() < 128:
        raise ValueError("Insufficient support")
    x, y, w, h = cv2.boundingRect(rope)
    region = np.s_[:, max(0, x - 14) : x + w + 14]
    levels = luminance(raw[region])
    data = np.stack([cv2.filter2D(levels, -1, disk_kernel(float(r)))[valid[region]] for r in GRID])
    columns = data - data.mean(1, keepdims=True)
    if np.std(columns[0]) < 1.0e-5:
        raise ValueError("Flat reference")

    def measure(img):
        observations = luminance(img[region])[valid[region]]
        center = observations - observations.mean()
        mse = ((columns - center[None]) ** 2).mean(1)
        winner = mse.argmin()
        return dict(
            radius=float(GRID[winner]),
            relative_rms=float(np.sqrt(mse[winner]) / np.std(columns[0])),
            retention=float(np.std(center) / np.std(columns[0])),
        )

    return valid, measure


def steps(rows, key):
    curve = np.array([r["methods"][key]["radius"] for r in rows])
    valid = np.array([r["motion"] for r in rows], bool)
    changes = np.abs(np.diff(curve))
    cmd = np.abs([r["signed"] for r in rows])
    return dict(
        median=float(np.median(curve)),
        q90=float(np.quantile(curve, 0.90)),
        absolute_change=float(changes.mean()),
        change_p90=float(np.quantile(changes, 0.9)),
        above3=int((changes > 3.0).sum()),
        at_ceiling=int((curve == GRID[-1]).sum()),
        switched=int(((changes > 3) & (valid[:-1] != valid[1:])).sum()),
        to_input=float(np.median(abs(curve - cmd))),
        retention=float(np.median([r["methods"][key]["retention"] for r in rows])),
        median_fit_rms=float(np.median([r["methods"][key]["relative_rms"] for r in rows])),
    )


def study(args):
    cv2.setNumThreads(1)
    root = args.out / args.name / "extra"
    meta = read(root / CLIP / "ready.json")
    track = {p: controls(args.root, CLIP, p)[0] for p in PRIORS}
    details = {p: [] for p in PRIORS}
    for j in range(25):
        raw = frame(args.root / f"source/eval/{CLIP}/rgb/{j:05}.jpg")
        with Image.open(args.raw / f"Annotations/Full-Resolution/{CLIP}/{j:05}.png") as f:
            ids = cv2.resize(np.asarray(f), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT)
        valid, measure = samples(raw, ids)
        for p in PRIORS:
            original = frames(args.root, root, CLIP, p, j, meta["arms"])
            original["atb"] = frame(args.root / f"atb/{p}/{CLIP}/{j:05}.png")
            _, _, q, focal = track[p]
            signed = (cv2.resize(q[j].astype("f"), (1024, 576)) / 255.0 - float(focal[j])) * (0.8 * RADIUS)
            current = next((r for r in meta["info"][p] if r["j"] == j + 1), None)
            details[p].append(
                dict(
                    j=j + 1,
                    pixels=int(valid.sum()),
                    motion=current is not None,
                    signed=float(np.median(signed[valid])),
                    methods={k: measure(v) for k, v in original.items()},
                )
            )
    summary = {p: {tag: steps(rows, tag) for tag in rows[0]["methods"]} for p, rows in details.items()}
    report = dict(grid=GRID.tolist(), summary=summary, details=details)
    dest = args.out / (args.name + "-rope.json")
    if dest.exists():
        assert read(dest) == report
    else:
        dump(dest, report)
    for p, rows in details.items():
        print(p, "signed", [round(v["signed"], 1) for v in rows])
        for tag in rows[0]["methods"]:
            print(tag, [v["methods"][tag]["radius"] for v in rows], summary[p][tag]["above3"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out", "raw"):
        cli.add_argument("--" + k, required=True, type=Path)
    cli.add_argument("--name", default="distance")
    study(cli.parse_args())
