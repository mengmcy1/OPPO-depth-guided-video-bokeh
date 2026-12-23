"""Frozen, label-free near-surface proposals and exact archived support checks."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_motion_cover import line_support, supported
from src.ff_occluder_query import separate_motion
from src.ff_query_flow import bidirectional_pairs, source_indices
from src.ff_query_inference import RADIUS
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import prepare, prepare_tracked, read_heads
from .motion_replay import Capture, images
from .motion_variants import PRIORS, frame_path, store_arrays
from .overall_real import control


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in (
        "data",
        "archive",
        "source",
        "real",
        "visibility",
        "previous",
        "prior-run",
        "steps",
        "guard",
        "out",
    ):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--series", choices=("synth", "real"), required=True)
    cli.add_argument("--clips", nargs="+", required=True)
    return cli


def frames(args, code):
    if args.series == "real":
        controls = {}
        rgb = None
        for p in PRIORS:
            im, c, *_ = prepare_tracked(args.source, code, *control(args, code, p))
            controls[p] = c
            if rgb is not None:
                np.testing.assert_array_equal(rgb, im)
            rgb = im
    else:
        folder = args.data / "more" / code
        controls = {p: Capture(folder, p) for p in PRIORS}
        for c in controls.values():
            c.radius = c.scale = RADIUS
        vals = images(folder, range(25))
        rgb = np.stack([vals[j] for j in range(25)])
    assert rgb.shape == (25, 576, 1024, 3)
    return rgb, controls


def masks(pred, alignment, track):
    prob = pred.opacity[0, 0].cpu().numpy()
    raw = line_support(prob, track)
    line = separate_motion(raw, *alignment)
    broad = line_support(prob, np.ones_like(track))
    loose = separate_motion(broad, *alignment)
    return np.stack([raw > 0, line > 0, broad > 0, loose > 0])


def cache(args, code, rgb, j, c, p, flow, head):
    sensor, alignment = prepare(rgb, c, j, flow)
    pred = head(sensor)
    bits = masks(pred, alignment, c.masks[j])
    final = supported(pred, bits[1].astype("i"))[0]
    estimate = (final[0, 0] * 255.0).round().byte().cpu().numpy()
    error = 0
    if args.series == "synth":
        with np.load(frame_path(args.archive / "sequence", code, p, j)) as z:
            diff = cv2.absdiff(estimate, z["motion_gs_alpha"])
            error = int(diff.max())
            if error > 1 or diff.mean() > 0.001:
                raise ValueError((code, j, p, error, diff.mean()))
    # Extra views are not selected using a camera command or a focus target.
    # Store only byte probabilities and the frozen acceptance masks.
    return dict(
        alpha=(pred.opacity[0, 0] * 255.0).round().byte().cpu().numpy(),
        masks=np.packbits(bits, axis=2),
        check=np.array(error, dtype=np.uint8),
    )


def load(path):
    with np.load(path) as z:
        raw, accepted, broad, loose = np.unpackbits(z["masks"], axis=2).astype(bool)
        return z["alpha"], raw, accepted, broad, loose


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    dest = args.out / "observations" / args.series
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    raft = load_raft()
    with ThreadPoolExecutor(2) as io:
        for code in args.clips:
            done = dest / code / "ready.json"
            if done.exists():
                continue
            rgb, cameras = frames(args, code)
            tasks = []
            for j, ids, flow in bidirectional_pairs(rgb, *raft):
                assert ids == source_indices(j, len(rgb))
                for p, c in cameras.items():
                    path = frame_path(dest, code, p, j)
                    if not path.exists():
                        a = cache(args, code, rgb, j, c, p, flow, head)
                        if len(tasks) >= 4:
                            tasks.pop(0).result()
                        tasks.append(io.submit(store_arrays, path, a))
            for t in tasks:
                t.result()
            activity = {}
            for p, c in cameras.items():
                counts = np.zeros(4, dtype="int64")
                worst = 0
                for j in range(25):
                    with np.load(frame_path(dest, code, p, j)) as z:
                        counts += z["masks"].any(axis=(1, 2))
                        worst = max(worst, int(z["check"]))
                activity[p] = dict(
                    events=counts.tolist(), max_archive_delta=worst, fallback_enabled=bool(c.blocker)
                )
            dump(done, dict(code=code, frames=25, activity=activity))
            print(code, activity, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run(parser().parse_args())
