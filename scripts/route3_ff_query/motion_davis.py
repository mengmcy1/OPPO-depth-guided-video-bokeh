"""Same VDA track, focus and physical aperture as the 25-frame DAVIS Query comparison."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_disparity import RADIUS
from src.ff_quadrature import pupil
from src.ff_query_flow import stream_banks
from src.ff_query_inference import SIZE, layers, predict
from src.ff_query_observations import sensor_channels
from src.ff_rack_near import use_blocker
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .davis import EXAMPLES, rgb_only, shared_input
from .davis_score import frame, region_metrics
from .motion_replay import Models
from .motion_variants import Readers, read_frames, render_batch, store_frames


def inputs(args, name):
    return shared_input(name, run=args.data / "davis", guard=args.guard)


def evaluate(args, name, tag, masks, focus):
    atb = args.data / "davis/renders/autoATB" / name
    meta = json.loads((atb / "complete.json").read_text())
    np.testing.assert_array_equal(meta["focus"], focus)
    if meta["track"] != tag:
        raise ValueError("Mismatched focus control")

    def images(j):
        packed = read_frames(args.out / name / f"{j:05}.npz")
        views = {key: cv2.cvtColor(value, cv2.COLOR_RGB2GRAY) for key, value in packed.items()}
        views["ATB"] = frame(atb / f"{j:05}.png")
        return views

    stats = region_metrics(args.source / "eval" / name, masks, images)
    dump(args.out / name / "scores.json", dict(code=name, track=tag, **stats))
    print(name, {k: round(z["change"], 4) for k, z in stats["areas"]["boundary"].items()}, flush=True)


@torch.inference_mode()
def run(args, readers):
    started = time.monotonic()
    nets = Models()
    raft, transform = load_raft()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    strength = RADIUS * 0.8
    with ThreadPoolExecutor(1) as writer:
        for name in args.clips:
            if (args.out / name / "scores.json").exists():
                continue
            tag, masks, disparity, focus = inputs(args, name)
            bgr = rgb_only(name, source=args.source)
            rgb = np.stack([cv2.resize(img, SIZE, interpolation=cv2.INTER_LINEAR)[:, :, ::-1] for img in bgr])
            q = np.stack([
                cv2.resize(z.astype("d") / 255, SIZE, interpolation=cv2.INTER_LINEAR).astype("f")
                for z in disparity
            ])
            m = np.stack([
                cv2.resize(z.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
                for z in masks
            ])
            rounded = np.rint(255 * q).astype("uint8")
            use, _ = use_blocker(rounded, m, focus)
            last = None
            for j, bank in stream_banks(rgb, q, m, raft, transform, compact=True):
                path = args.out / name / f"{j:05}.npz"
                if path.exists():
                    continue
                source = np.concatenate(sensor_channels(rgb[j], m[j], rounded[j]), 2)
                x = torch.as_tensor(source, device="cuda").permute(2, 0, 1)[None]
                scene = predict(
                    nets.plate, rgb[j, :, :, ::-1].copy(), m[j], q[j], float(focus[j]), strength,
                    blocker=nets.near if use else None,
                )
                arms = readers(nets, layers(scene, radius=strength), x, bank)
                frames = render_batch(arms, rgb[j], 0.0, disk, close=j == 0, radius=strength)
                if last is not None:
                    last.result()
                last = writer.submit(store_frames, path, frames)
            if last is not None:
                last.result()
            evaluate(args, name, tag, masks, focus)
            print(name, round(time.monotonic() - started, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--guard", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--clips", nargs="+", default=EXAMPLES)
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(args, Readers(args.model_dir, args.models, diagnostics=True))
