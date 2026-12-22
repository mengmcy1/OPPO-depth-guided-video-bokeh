"""Controlled pole-only experiments on the raw, fixed K16 clip."""

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_quadrature import pupil
from src.ff_query_inference import colors
from src.ff_repeated_posts import (
    confirmed,
    detect,
    ordered,
    overlay,
    propose_posts,
    scene_for_posts,
)
from src.ff_step_layers import integrate
from src.ff_video_io import dump

from .motion_variants import PRIORS, store_arrays
from .stats import read
from .step_real import byte


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    for p in args.priors:
        root = args.trace / args.clip / p
        unit = read(root / "summary.json")["radius"]
        rows = []
        if args.series:
            sequence = []
            for t in range(25):
                with np.load(root / f"{t:05}.npz") as z:
                    sequence.append(detect(z["guide"].astype("f") / 256.0))
            sequence = confirmed(sequence, (576, 1024))
        for j in range(25):
            name = f"{j:05}.npz"
            with np.load(root / name) as d:
                rgb = d["raw"]
                base = rgb + d["base"] + d["delta"]
                track = np.unpackbits(d["mask"], axis=2)[0].astype(bool)
                h = d["guide"].astype("f") / 256.0
            lines = sequence[j] if args.series else detect(h)
            active = ordered(lines, h.shape)
            decision = {"active": active, "lines": [asdict(line) for line in lines]}
            if active:
                field = propose_posts(rgb, h, track, lines)
                scene = scene_for_posts(rgb, field, unit, "cuda")
                pin = byte(integrate(scene, 0.0, 0.0, disk[:1]))
                np.testing.assert_array_equal(pin, rgb)
                image = colors(overlay(base, scene, field, 0.0, unit, disk))
                name_key = "series" if args.series else "post"
                result = {name_key: image - base}
                result.update(
                    alpha=(field.matte * 255 + 0.5).astype("uint8"),
                    support=(field.support * 255 + 0.5).astype("uint8"),
                    ids=field.ids,
                )
                decision.update(n=int((image != base).any(2).sum()), coverage=float(field.matte.mean()))
            else:
                result = {"series" if args.series else "post": np.zeros_like(rgb)}
            rows.append(decision)
            dest = args.out / args.clip / p / name
            if not dest.exists():
                store_arrays(dest, result)
            if j % 5 == 4:
                print(p, j + 1, len(lines), active, time.monotonic() - start, flush=True)
        dump(dest.parent / "summary.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", default="dog-agility")
    parser.add_argument("--series", action="store_true")
    parser.add_argument("--priors", choices=PRIORS, nargs="+", default=PRIORS)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
