"""Inspect all control curves before evaluating a change of lens calibration.

Real videos use their predicted paired tracks, under a *hypothetical* focus
pull. These diagnostics do not replace the fixed strength DAVIS experiment.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_disparity import RADIUS
from src.ff_rack import background_plane, reframe
from src.ff_relative_lens import centered, guarded_profile
from src.ff_video_io import dump
from src.ff_video_priors import focus_cost, focus_curve

from .extra_defocus import earlier, extension
from .motion_variants import PRIORS
from .stats import read


def get_shared(args, group, k, p):
    if group in ("real", "extra"):
        masks, q, f, _ = (earlier if group == "real" else extension)(args, k, p)
        np.testing.assert_allclose(f, focus_curve(q, masks), rtol=0.0, atol=1.0e-10)
        return q, masks
    home = (args.data / "more" if group == "synth" else args.dev / "dev") / k
    q = np.load(home / f"{p}.npy", mmap_mode="r")
    m = np.load(home / ("track-cluster-dpL.npy" if p == "dpL" else "cluster.npy"), mmap_mode="r")
    return q, m


def stats(profile, near, m):
    r = RADIUS * 0.8 / 255.0
    # Endpoints and per-frame medians are input diagnostics, not image scores.
    endpoints = np.mean((profile == 0) | (profile == 255), axis=(1, 2))
    avg = profile.mean((1, 2))
    medians = []
    temporal = []
    for i, row in enumerate(profile):
        z = row[~m[i]]
        medians.append(float((near[i] * 255.0 - np.median(z)) * r) if len(z) else None)
        if i:
            temporal.append(float(np.mean(cv2.absdiff(profile[i - 1], row)) * r))
    return dict(
        clip_fraction=float(endpoints.mean()),
        max_fraction=float(endpoints.max()),
        largest_step=max(temporal),
        step_mean=float(np.mean(temporal)),
        focus_cost=focus_cost(profile, m, near, RADIUS),
        center=avg.tolist(),
        background=medians,
        saturation=endpoints.tolist(),
        steps=temporal,
    )


def run(job):
    args, group, k, p = job
    dest = args.out / "camera" / group / k / (p + ".json")
    if dest.is_file():
        return
    cv2.setNumThreads(1)
    q, m = get_shared(args, group, k, p)
    anchor = focus_curve(q, m)
    far, n = background_plane(q, anchor, m)
    record = dict(
        code=k,
        group=group,
        prior=p,
        anchor=anchor.tolist(),
        far=far,
        points=n,
        invalid=int(np.count_nonzero(anchor - far < 1.0 / 255.0)),
    )
    try:
        base, near, end = reframe(q, anchor, m, far, 8.0, RADIUS)
    except ValueError as exc:
        if str(exc) != "Subject and background disparities are indistinguishable":
            raise
        record["baseline_error"] = str(exc)
    else:
        if group in ("synth", "dynamic"):
            with np.load(
                (args.data / "more" if group == "synth" else args.dev / "dev") / k / f"camera-cluster-{p}.npz"
            ) as archive:
                np.testing.assert_array_equal(archive["q"], base)
        record["original"] = stats(base, near, m)
        oldgap = float(np.median(anchor - far))
        if oldgap >= 1.0 / 255.0:
            clip = centered(q, anchor, (8.0 / RADIUS) / oldgap, near)
            record["clip"] = stats(clip, near, m)
    try:
        (relative, shifted, far2), report = guarded_profile(q, m, always=True)
    except ValueError as exc:
        if str(exc) != "Subject and background disparities are indistinguishable":
            raise
        record["error"] = str(exc)
    else:
        record["relative"] = stats(relative, shifted, m)
        record["gap"] = report["gap"]
        if "original" in record:
            np.testing.assert_array_equal(near, shifted)
            assert end == far2
        (chosen, _, _), ver = guarded_profile(q, m)
        np.testing.assert_array_equal(chosen, relative if record["invalid"] else base)
        record["active"] = ver["mode"] == "relative"
    dump(dest, record)
    if record.get("invalid") or record.get("error"):
        print(group, k, p, record["invalid"], record.get("gap"), flush=True)


def cameras(args):
    ids = read(args.benchmark)["videos"]
    seq = [("synth", f"take-{i:02}") for i in range(48)] + [("dynamic", f"path-{i:02}") for i in range(24)]
    seq.extend(("real" if q["set"] == "original" else "extra", q["id"]) for q in ids)
    if len(set(seq)) != 162:
        raise ValueError("Duplicate or missing inputs")
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run, [(args, group, k, p) for group, k in seq for p in PRIORS]))
    print("Complete", len(seq), flush=True)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    for k in (
        "out",
        "benchmark",
        "root",
        "earlier",
        "baseline",
        "source",
        "guard",
        "data",
        "real",
        "visibility",
        "poles",
        "dev",
    ):
        c.add_argument("--" + k, required=True, type=Path)
    c.add_argument("--workers", type=int, default=5)
    cameras(c.parse_args())
