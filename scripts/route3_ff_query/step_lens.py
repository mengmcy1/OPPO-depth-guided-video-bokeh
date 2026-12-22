"""Stress test the same local surfaces under stronger apertures and moving focus."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_depth_step import StepHead, StepVerifier
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import restore
from src.ff_step_layers import combine, integrate, propose
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import read_heads
from .motion_replay import Models
from .motion_variants import PRIORS, read_frames, store_arrays
from .stats import read
from .step_real import byte, inputs, original, unpack_inputs


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    head = restore(StepHead(), args.heads / "oriented/head.pt")
    verifier = restore(StepVerifier(), args.heads / "verify/head.pt")
    nets, raft = Models(), load_raft()
    cover = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    code = "goat"
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(2) as writer:
        for p in args.priors:
            folder = args.out / p / code
            if (folder / "ready.json").exists():
                continue
            view = args.real / p / code
            meta = read(view / "ready.json")
            rgb, c = inputs(args, code, p)
            jobs = []
            for j, ids, flow in bidirectional_pairs(rgb, *raft):
                dest = folder / f"{j:05}.npz"
                if dest.exists():
                    continue
                ref = read_frames(view / f"{j:05}.npz")
                full = original(rgb, c, j, flow, nets, cover, pool)
                x, d, m = unpack_inputs(rgb, c, j)
                assert full.blocker is None
                prop = propose(x, d, m | (full.alpha > 0.01), c.radius, head, verifier=verifier)
                pair = prop.surfaces("net") if prop is not None else None
                phases = meta["focus"][j] - meta["sweep"][j]
                out = {}
                for k, scale, amount in (("large", 1.5, 0.0), ("pull", 1.0, phases), ("strong", 1.5, phases)):
                    r = c.radius * scale
                    prev = integrate(full, r, amount, disk)
                    original_rgb = byte(prev)
                    if k == "large":
                        out["large"] = original_rgb
                        if p == "vda":
                            info = read(args.rays / f"{j + 1:02}" / "vda.json")
                            y, x0 = info["top"], info["left"]
                            with np.load(args.rays / f"{j + 1:02}" / "vda-large.npz") as prior:
                                np.testing.assert_array_equal(
                                    original_rgb[y : y + 180, x0 : x0 + 260], prior["normal"]
                                )
                    else:
                        np.testing.assert_array_equal(original_rgb, ref[k])
                    if pair is not None:
                        alt = integrate(pair, r, amount, disk)
                        area = prop.footprint_support(r)
                        out[k + "_net"] = byte(combine(prev, alt, area)) - original_rgb
                        out[k + "_checked"] = byte(combine(prev, alt, area * prop.learned)) - original_rgb
                    else:
                        for opt in ("net", "checked"):
                            out[k + "_" + opt] = np.zeros_like(original_rgb)
                if len(jobs) >= 3:
                    jobs.pop(0).result()
                jobs.append(writer.submit(store_arrays, dest, out))
                if j % 5 == 4:
                    print(p, j + 1, round(time.monotonic() - start, 1), flush=True)
            for task in jobs:
                task.result()
            assert len(list(folder.glob("?????.npz"))) == 25
            dump(folder / "ready.json", dict(clip=code, prior=p, scales=[1, 1.5], frames=25))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "data", "archive", "guard", "real", "heads", "out", "rays"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--priors", nargs="+", choices=PRIORS, default=PRIORS)
    run(cli.parse_args())
