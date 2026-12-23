"""Frozen, RGB-only controls for the additional DAVIS 2017 clips.

The first 25 sensor frames of each named video are used. Predictor
selection is completed before opening the matching indexed annotations.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_subject_vote import resolve
from src.ff_video_io import dump
from src.ff_video_models import image_encoder

from .stats import read
from .subject_windows import compute, images, masks, save


def inventory(split, previous):
    old = set(read(previous))
    ids = {v: t for t in ("train", "val") for v in (split / (t + ".txt")).read_text().splitlines()}
    if len(ids) != 90 or len(old) != 50 or not old.issubset(ids):
        raise ValueError("Bad DAVIS split")
    return [dict(code=k, clip=k, start=0, split=ids[k]) for k in sorted(set(ids) - old)]


def inputs(args, rows):
    net = None

    def init():
        nonlocal net
        if net is None:
            net = image_encoder("cpu")
        return net

    for row in rows:
        folder = args.out / args.prior / row["code"]
        output = folder / "accepted.json"
        if output.exists():
            continue
        src = read(folder / "track.json")
        first, second = masks(folder)
        video = images(args, row)
        pick, lost, decision = resolve(video, first, second, src["lost_a"], src["lost_b"], init)
        if not np.all(pick.any((1, 2))):
            raise ValueError(("No tracked mask", row["code"]))
        if src["decision"]["use_expanded"] != decision["before_border"]:
            raise ValueError(("Mismatch between runs", row["code"]))
        save(folder / "accepted.npz", m=np.packbits(pick, axis=-1))
        dump(output, dict(source=row, selected=decision, filled=lost))
        print(args.prior, row["code"], decision["reason"], decision["parts"]["co_motion"], flush=True)


def run(args):
    rows = inventory(args.split, args.guard)
    plan = args.out / "plan.json"
    if args.mode == "plan":
        if plan.is_file():
            assert read(plan) == rows
        else:
            dump(plan, rows)
        print(len(rows))
        return
    if read(plan) != rows:
        raise ValueError("Unexpected collection")
    if args.available:
        available = [
            r
            for r in rows
            if len(list((args.davis / "JPEGImages/Full-Resolution" / r["clip"]).glob("*.jpg"))) == 25
        ]
        if args.mode in ("track", "accept"):
            prerequisite = "depth.json" if args.mode == "track" else "track.json"
            available = [r for r in available if (args.out / args.prior / r["code"] / prerequisite).is_file()]
        rows = available
    else:
        if not (args.davis / "manifest.json").is_file():
            raise FileNotFoundError("Wait for verified frames")
        if len(read(args.davis / "manifest.json")["clips"]) != len(rows):
            raise ValueError("Bad manifest")
    if args.mode in ("depth", "track"):
        compute(args, rows)
    else:
        inputs(args, rows[args.start : args.stop])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("plan", "depth", "track", "accept"))
    for name in ("guard", "davis", "out", "dp", "split"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--prior", choices=("vda", "dpL"), default="vda")
    cli.add_argument("--available", action="store_true")
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--stop", type=int, default=40)
    options = cli.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(options)
