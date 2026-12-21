"""Derived metrics for replayed development clips. Keep this separate from inference.

Compare complete RGB estimates from the same machine. Archives are a transfer
check only. Always pool raw sums first, and resample whole clips, not frames.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_video_io import dump

from .more_inputs import codes
from .motion_variants import PRIORS, TIMES, frame_path, read_frames
from .occlusion import measurements
from .occlusion_scores import merge_frames
from .stats import compare_sse, db, read


def compare_transfer(new, prior_image):
    err = np.abs(new.astype(np.int16) - prior_image)
    return [int(err.size), int(err.sum()), int(err.max()), int((err > 1).sum())]


def regions(labels, i):
    recover = labels["seen"][i]
    whole = labels["whole"][i]
    edge = labels["ob"][i]
    return {
        "full": np.ones_like(recover),
        "weighted": recover,
        "ob": edge,
        "unobserved": np.maximum(whole - recover, 0),
        "ob_disabled": (edge > 0) & (recover == 0),
    }


def measure_clip(data, frames, out, code, priors, *, ssim=True):
    path = out / f"{code}.json"
    if path.exists():
        return read(path)
    control = data / "occlusion/motion" / code
    source = data / "more" / code
    with np.load(control / "exposure.npz") as f:
        labels = dict(f)
    target = np.load(source / "target.npy", mmap_mode="r")
    summary = {"ssim": ssim, "transfer": {}, "scores": {}}
    for prior in priors:
        old_off = np.load(control / f"off-{prior}.npy", mmap_mode="r")
        old_on = np.load(source / f"cluster-{prior}-query.npy", mmap_mode="r")
        check = summary["transfer"][prior] = {}
        results = summary["scores"][prior] = {}
        for i, j in enumerate(TIMES):
            images = read_frames(frame_path(frames, code, prior, j))
            check[str(j + 1)] = {
                "off": compare_transfer(images["off"], old_off[i]),
                "on": compare_transfer(images["on"], old_on[j]),
            }
            results[str(j + 1)] = measurements(
                target[j].astype("f") / 255,
                {k: x.astype("f") / 255 for k, x in images.items()},
                regions(labels, i),
                ssim=ssim,
            )
    dump(path, summary)
    return summary


def paired_summary(merged, area, left, right):
    """Output on the same pixels, MAE and SSIM over all evaluated estimates."""
    a, b = (np.array([r[key][area] for r in merged], dtype="d") for key in (left, right))
    mass, sse, structure, saved, added, absolute = a.sum(axis=0)
    if not mass:
        return None
    return dict(
        psnr=db(mass, sse), delta=compare_sse(a[:, :2], b[:, :2]),
        saved_vs_off=saved, added_vs_off=added, sse=sse, mass=mass, mae255=255 * absolute / mass,
        ssim=structure / mass, ssim_delta=(structure - b[:, 2].sum()) / mass,
    )


def collate(rows, prior, group, which):
    selected = [
        merge_frames(m for j, m in row["scores"][prior].items() if j in which)
        for code, row in rows.items() if code in group
    ]
    if not selected:
        return {}
    return {
        area: {
            key: paired_summary(selected, area, key, "on") for key in selected[0]
        }
        for area in selected[0]["on"]
    }


def report(rows, plan, priors):
    kinds = {x["code"]: x["kind"] for x in plan}
    names = list(rows)
    indices = [str(j + 1) for j in TIMES]
    groups = {"pooled": (names, indices), **{j: (names, [j]) for j in indices}}
    for kind in sorted(set(kinds.values())):
        group = [name for name in names if kinds[name] == kind]
        groups[kind] = group, indices
    out = {}
    for prior in priors:
        s = {k: collate(rows, prior, *args) for k, args in groups.items()}
        out[prior] = {"groups": s, "transfer": {}}
        for which in ("off", "on"):
            z = np.array([v[which] for row in rows.values() for v in row["transfer"][prior].values()])
            n, total, _, gt1 = z.sum(axis=0)
            out[prior]["transfer"][which] = dict(
                mae255=total / n, max255=int(z[:, 2].max()), over1=int(gt1), channels=int(n),
            )
        print(prior, "dB relative to on")
        for k, v in s.items():
            if v:
                print(k, " ".join(f"{name} {entry['delta']['pooled']:+.4f}" for name, entry in v["weighted"].items()))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clips", nargs="+", choices=codes(), default=codes())
    p.add_argument("--priors", nargs="+", choices=PRIORS, default=PRIORS)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    cv2.setNumThreads(1)
    start = time.monotonic()

    def evaluate(code):
        return measure_clip(args.data, args.frames, args.out, code, args.priors)

    with ThreadPoolExecutor(args.workers) as executor:
        rows = {}
        for i, (code, row) in enumerate(zip(args.clips, executor.map(evaluate, args.clips), strict=True)):
            rows[code] = row
            if i % 8 == 0:
                print(code, round(time.monotonic() - start, 1), flush=True)
    info = report(rows, json.loads(args.plan.read_text()), args.priors)
    dump(args.out / "summary.json", info)
