"""Replay two deployment candidates on the complete motion development set.

The screen is computed without ground truth. No G-buffer, command or estimated
depth is changed between arms. Only previously selected RGB outputs are
compared to the archive for parity. Evaluation is separate.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.ff_depth_step import StepHead, StepVerifier
from src.ff_disparity import RADIUS as CONTROL
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import RADIUS, restore
from src.ff_step_layers import combine, integrate, propose
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import read_heads
from .edge_sequence_score import load_frames
from .more_inputs import codes
from .motion_replay import COUNT, Capture, Models, images
from .motion_variants import PRIORS, frame_path, store_arrays
from .stats import read
from .step_real import byte, original


def candidates(args, code, p, j, rgb, c, flow, nets, cover, pool, head, verifier, disk):
    state = original(rgb, c, j, flow, nets, cover, pool)
    x = torch.as_tensor(rgb[j], device="cuda").permute(2, 0, 1)[None].float() / 255
    h = (torch.as_tensor(c.guide[j], device="cuda") - float(c.anchors[j]))[None, None] * (0.8 * CONTROL)
    m = torch.as_tensor(c.masks[j], device="cuda")[None, None]
    excluded = m | (state.alpha > 0.01)
    if state.blocker is not None:
        excluded |= state.blocker[0][None, 3:4] > 0.01
    prop = propose(x, h, excluded, c.radius, head, verifier=verifier)
    base = load_frames(SimpleNamespace(archive=args.archive, frames=args.reference), code, j, p)["after"]
    payload = dict(active=np.array(False))
    if prop is not None:
        a = float(c.amount[j])
        before = integrate(state, c.radius, a, disk)
        np.testing.assert_array_equal(byte(before), base)
        pair = prop.surfaces("net")
        np.testing.assert_array_equal(byte(integrate(pair, 0.0, a, disk[:1])), rgb[j])
        split = integrate(pair, c.radius, a, disk)
        confident = prop.support * prop.learned
        payload = dict(
            active=np.array(True), mass=np.array([float(prop.support.sum()), float(confident.sum())])
        )
        for name, mask in (("net", prop.support), ("checked", confident)):
            pic = byte(combine(before, split, mask))
            np.testing.assert_array_equal(pic[c.masks[j]], base[c.masks[j]])
            payload[name] = pic - base
    return payload


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    nets, raft = Models(), load_raft()
    cover = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    head = restore(StepHead(), args.heads / "oriented/head.pt")
    verifier = restore(StepVerifier(), args.heads / "verify/head.pt")
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(2) as writer:
        for code in args.clips:
            path = args.data / "more" / code
            out = args.out / code
            if (out / "ready.json").exists():
                if read(out / "ready.json")["clip"] != code:
                    raise ValueError(code)
                continue
            camera = {p: Capture(path, p) for p in PRIORS}
            source = images(path, range(COUNT))
            rgb = np.stack([source[i] for i in range(COUNT)])
            del source
            jobs = []
            for j, ids, flow in bidirectional_pairs(rgb, *raft):
                for p, c in camera.items():
                    c.radius = c.scale = RADIUS
                    dest = frame_path(args.out, code, p, j)
                    if dest.exists():
                        with np.load(dest) as data:
                            if data["active"] and (
                                data["net"].shape != rgb[j].shape or data["checked"].shape != rgb[j].shape
                            ):
                                raise ValueError(dest)
                        continue
                    val = candidates(args, code, p, j, rgb, c, flow, nets, cover, pool, head, verifier, disk)
                    if len(jobs) >= 3:
                        jobs.pop(0).result()
                    jobs.append(writer.submit(store_arrays, dest, val))
            for job in jobs:
                job.result()
            counts = {}
            for p in PRIORS:
                counts[p] = 0
                for j in range(COUNT):
                    with np.load(frame_path(args.out, code, p, j)) as f:
                        counts[p] += int(f["active"])
            dump(out / "ready.json", dict(clip=code, frames=COUNT, active=counts, samples=len(disk)))
            print(code, counts, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "archive", "reference", "heads", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--clips", nargs="+", choices=codes(), default=codes())
    run(parser.parse_args())
