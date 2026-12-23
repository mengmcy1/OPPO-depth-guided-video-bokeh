"""Revalidate identical priors, tracks, focus and image metrics on all paired real clips."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .extra_defocus import earlier, extension
from .extra_error_budget import scoring_pairs
from .extra_metrics import score_arrays, unique_stacks
from .motion_variants import PRIORS, frame_path
from .stats import read


def run(job):
    args, name, p, subset = job
    cv2.setNumThreads(1)
    source = args.source if subset == "real" else args.root / "source"
    folder = args.out / args.name / subset
    done = folder / name / "ready.json"
    saved = args.out / (args.name + "-scores") / subset / p / (name + ".json")
    if args.available and not done.is_file():
        return
    meta = read(done)
    if meta["reference_max"] > 1 or meta["pin_max"] or meta["frames"] != 25:
        raise ValueError((name, "Invalid sensor"))
    baseline = scoring_pairs(args, "extra" if subset == "extra" else "original", name, p)["base"]
    if not saved.exists():
        tr, q, anchor, im = (earlier if subset == "real" else extension)(args, name, p)
        values = {k: [] for k in ["base", *meta["arms"]]}
        for j in range(25):
            raw = im(j)[0]
            values["base"].append(raw)
            path = frame_path(folder, name, p, j)
            if path.is_file():
                with np.load(path) as archive:
                    for k in meta["arms"]:
                        values[k].append(raw + archive[k])
            else:
                for k in meta["arms"]:
                    values[k].append(raw)
        for k in meta["arms"]:
            difference = sum(not np.array_equal(a, b) for a, b in zip(values["base"], values[k], strict=True))
            assert difference == meta["changes"][p][k]
        frames, mapping = unique_stacks(values)
        score_arrays(args, p, name, saved, frames, mapping, anchor, prepared=(source, tr, q))
    scores = read(saved)["arms"]
    for m, want in baseline.items():
        np.testing.assert_allclose(scores["base"][m], want, atol=1.0e-7, rtol=1.0e-7)
    print(subset, p, name, "checked", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in (
        "data",
        "guard",
        "real",
        "visibility",
        "source",
        "poles",
        "out",
        "earlier",
        "baseline",
        "root",
        "vepi-repo",
    ):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--name", required=True)
    cli.add_argument("--available", action="store_true")
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    old = list(read(args.guard))
    extra = [r["code"] for r in read(args.root / "controls/plan.json")]
    if len(set(old + extra)) != 90:
        raise ValueError("Require 90 different clips")
    with ProcessPoolExecutor(args.workers) as pool:
        list(
            pool.map(
                run, [(args, k, p, "extra" if k in extra else "real") for k in old + extra for p in PRIORS]
            )
        )
