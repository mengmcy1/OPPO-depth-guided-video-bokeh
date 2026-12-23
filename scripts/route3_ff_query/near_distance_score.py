"""Only score completed extension clips on the same input camera as the archived 40."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_video_io import dump

from .extra_metrics import score_arrays, unique_stacks
from .motion_variants import PRIORS, frame_path
from .stats import read


def frames(root, home, code, p, j, arms):
    with np.load(root / f"render/{p}/{code}/{j:05}.npz") as rec:
        b = rec["base"]
    src = frame_path(home, code, p, j)
    if src.is_file():
        with np.load(src) as r:
            return dict(base=b, **{k: b + r[k] for k in arms})
    return dict.fromkeys(["base", *arms], b)


def process(job):
    args, k, p = job
    cv2.setNumThreads(1)
    folder = args.out / args.name / "extra"
    out = args.out / (args.name + "-scores") / "extra" / p / (k + ".json")
    marker = folder / k / "ready.json"
    if out.is_file() or args.available and not marker.is_file():
        return
    record = read(marker)
    meta = read(args.root / f"render/{p}/{k}/record.json")
    if record["reference_max"] > 1 or record["pin_max"] > 1:
        raise ValueError("Inconsistent sensor")
    expect = read(args.root / f"scores/render/{p}/{k}.json")["arms"]["base"]
    arms = record["arms"]
    changes = record["changes"][p]
    if not any(changes.values()):
        dump(out, dict(clip=k, prior=p, arms=dict.fromkeys(["base", *arms], expect), reused=True))
        return
    values = {t: [] for t in ["base", *arms]}
    for j in range(25):
        for name, x in frames(args.root, folder, k, p, j, arms).items():
            values[name].append(x)
    for name, n in changes.items():
        assert n == sum(not np.array_equal(a, b) for a, b in zip(values["base"], values[name], strict=True))
    stacks, mapping = unique_stacks(values)
    score_arrays(args, p, k, out, stacks, mapping, meta["focus"])
    current = read(out)["arms"]["base"]
    for m, v in expect.items():
        np.testing.assert_allclose(current[m], v, rtol=0, atol=1.0e-10)
    print(k, p, "verified", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out", "vepi-repo"):
        cli.add_argument("--" + key, required=True, type=Path)
    cli.add_argument("--available", action="store_true")
    cli.add_argument("--name", default="distance")
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    jobs = [(args, r["code"], p) for r in read(args.root / "controls/plan.json") for p in PRIORS]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(process, jobs))
