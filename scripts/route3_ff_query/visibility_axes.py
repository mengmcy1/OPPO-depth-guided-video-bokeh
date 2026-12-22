"""Compare same-size 2D vs 3D shape heads with the same sparse point set.

Central sensor coverage is given. Neither trained model receives a test
focus, a target view, or an aperture specification. Reuse one prediction at
three lenses. Report identical postfilters and also unfiltered projections.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_aperture_axes import ApertureAxes, context, reproject
from src.ff_quadrature import pupil
from src.ff_query_inference import restore
from src.ff_sparse_pupil import assemble, compose, directions
from src.ff_video_io import dump

from .stats import paired, read
from .visibility_surface import (
    CASES,
    SEEDS,
    Scene,
    aggregate,
    clip_error,
    make,
    sample_coords,
)
from .visibility_video import local_plate


def variants(bank, models, plate):
    x = context(bank, plate)
    flat, deep = [models[k](x) for k in ("flat", "deep")]
    return {
        "fixed": bank,
        "flat": reproject(bank, flat, volume=False),
        "deep": reproject(bank, deep),
        "collapse": reproject(bank, deep, flat_surgery=True),
    }, deep


def score(rows):
    tests = {}
    for noise in (0.0, 0.035):
        for plate in ("known", "local"):
            for mode in ("prefilter", "raw"):
                group = [r for r in rows if r["noise"] == noise and r["plate"] == plate]
                cases = [s for r in group for s in r[mode]]
                lookup = {name: aggregate(cases, name) for name in ("edge", "interior")}
                per = [aggregate(r[mode], "edge") for r in group]
                scores = {
                    k: paired([r["deep"] for r in per], [r[k] for r in per], bootstrap=True)
                    for k in ("fixed", "flat", "collapse")
                }
                tests[f"{noise}-{plate}-{mode}"] = {
                    **lookup,
                    "deep_over": scores,
                    "pin_peak": max(r["max_pin"] for r in group),
                    "depth_sigma_median": float(np.median([r["sigma"] for r in group])),
                }
    return tests


@torch.no_grad()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    models = {k: restore(ApertureAxes(), args.heads / (k + ".pt")) for k in ("flat", "deep")}
    unit = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    rows = []
    start = time.monotonic()
    for seed in SEEDS:
        for k in range(12):
            path = args.out / f"{seed}-{k}.json"
            if path.exists():
                rows.extend(read(path))
                continue
            scene = Scene(seed, k, unit.device)
            center = sample_coords(1024, seed + 700 + k, unit.device)
            raw, truth, a, area = make(scene, center)
            samples = sample_coords(args.samples, seed + 9000 + k, unit.device)
            gt = [scene.integrate(samples, f, r) for f, r in CASES]
            block = []
            for noise in (0.0, 0.035):
                near, far = [scene.depth(i) + noise * scene.residual[i] for i in (0, 1)]
                for label, plate in (("known", truth), ("local", local_plate(raw, a))):
                    bank = assemble(
                        near, far, a, raw, plate, a * near + (1.0 - a) * far, 10.0, directions(unit)
                    )
                    clouds, act = variants(bank, models, plate)
                    sigma = 0.025 * (2.5 * act[:, 4]).exp()
                    row = dict(
                        k=k,
                        seed=seed,
                        plate=label,
                        noise=noise,
                        raw=[],
                        prefilter=[],
                        sigma=float(sigma[:, area].median()),
                        max_pin=0.0,
                    )
                    for f, r in [(1.0, 0.0)]:
                        for b in clouds.values():
                            y = compose(b, {"pin": plate}, unit[:1], r, f, compare=False)["pin"]
                            row["max_pin"] = max(row["max_pin"], float(abs(y - raw.permute(1, 2, 0)).max()))
                        assert row["max_pin"] < 1.0e-5, row["max_pin"]
                    for j, (f, r) in enumerate(CASES):
                        for filt in (False, True):
                            scores = {}
                            for name, b in clouds.items():
                                y = compose(b, {"out": plate}, unit, r, f, compare=False, filtered=filt)[
                                    "out"
                                ]
                                scores[name] = clip_error(y, gt[j], area)
                            row["prefilter" if filt else "raw"].append(scores)
                    block.append(row)
            dump(path, block)
            rows.extend(block)
            print(seed, k, round(time.monotonic() - start, 2), flush=True)
    out = score(rows)
    dump(
        args.out / "summary.json",
        dict(
            scores=out,
            samples=args.samples,
            run=read(args.heads / "summary.json"),
            seconds=time.monotonic() - start,
        ),
    )
    for key, v in out.items():
        print(key, v["edge"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--heads", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--samples", type=int, default=2048)
    run(cli.parse_args())
