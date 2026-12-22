"""Paired cost of the optional untracked step on a single physical card.

As in edge_profile, start before JPEG loading, stop at CPU RGB8, include
the 25-frame RAFT and both render paths. No disk writing or depth/track
inference, no loading checkpoints in the measured interval.
"""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_step_inference import StepRenderer
from src.ff_step_layers import integrate
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import prepare_tracked, read_heads
from .edge_profile import exclusive, memory_probe
from .edge_real import camera
from .motion_replay import Models
from .motion_variants import frame_path, read_frames
from .stats import read
from .step_real import byte, original


def reference(args, clip, p, enabled):
    answer = []
    for j in range(25):
        path = args.real / p / clip / f"{j:05}.npz"
        image = read_frames(path)["after"]
        if enabled:
            with np.load(frame_path(args.candidate, clip, p, j)) as z:
                if z["active"]:
                    image += z["fixed"]
        answer.append(image)
    return np.stack(answer)


def render(inputs, code, source, nets, cover, raft, disk, step):
    rgb, c, *_ = prepare_tracked(source, code, *inputs)
    if step:
        step.previous = step.current = None
        step.index = -1
    out = []
    with ThreadPoolExecutor(4) as pool:
        for j, _, flow in bidirectional_pairs(rgb, *raft):
            scene = original(rgb, c, j, flow, nets, cover, pool)
            if step:
                step.observe(j, rgb[j], c.guide[j], c.anchors[j], c.masks[j], scene, flow)
            im = byte(integrate(scene, c.radius, 0.0, disk))
            if step:
                im = step.render(im, c.radius, 1.0)
            out.append(im)
    return np.stack(out)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    assert gpu.isdecimal() and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    exclusive(gpu)
    nets, raft = Models(), load_raft()
    cover = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    schedule = [("vda", "goat"), ("dpL", "goat"), ("vda", "blackswan")]
    for repeat in (-1, 0, 1):
        for i, (p, code) in enumerate(schedule[:1] if repeat < 0 else schedule):
            inputs = camera(args, code, p)
            # Use the nominal calibration of the archived fixed-focus inputs.
            from src.ff_disparity import RADIUS

            step = StepRenderer(args.heads, disk, 0.8 * RADIUS, 0.8 * RADIUS, 1.5 * 0.8 * RADIUS)
            for use in [True, False] if (repeat + i) % 2 == 0 else [False, True]:
                dest = args.profile / f"{p}-{code}-{int(use)}-{repeat}.json"
                if repeat >= 0 and dest.exists():
                    assert read(dest)["gpu"] == gpu
                    continue
                expected = reference(args, code, p, use)
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                with memory_probe(gpu) as sample:
                    start = time.perf_counter()
                    outs = render(inputs, code, args.source, nets, cover, raft, disk, step if use else None)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                diff = abs(outs.astype("i2") - expected)
                if diff.max() > 1 or diff.mean() > 0.001:
                    raise ValueError((p, code, use, diff.max(), diff.mean()))
                item = dict(
                    clip=code,
                    prior=p,
                    step=use,
                    frames=25,
                    gpu=gpu,
                    model=torch.cuda.get_device_name(),
                    repeat=repeat,
                    seconds=elapsed,
                    allocated=torch.cuda.max_memory_allocated() / 2**30,
                    reserved=torch.cuda.max_memory_reserved() / 2**30,
                    device_mib=max(sample),
                    max_delta=int(diff.max()),
                    mean_delta=float(diff.mean()),
                )
                print(
                    code,
                    p,
                    use,
                    repeat,
                    round(elapsed, 2),
                    round(item["allocated"], 3),
                    item["max_delta"],
                    flush=True,
                )
                if repeat >= 0:
                    dump(dest, item)
                step.current = step.previous = None
            del step
    rows = [read(p) for p in sorted(args.profile.glob("*.json"))]
    assert len(rows) == 12 and len({v["gpu"] for v in rows}) == 1
    summary = {}
    for p, code in schedule:
        values = {}
        for use in (True, False):
            pairs = [v for v in rows if (v["prior"], v["clip"], v["step"]) == (p, code, use)]
            assert len(pairs) == 2
            values["enabled" if use else "baseline"] = dict(
                seconds=np.mean([q["seconds"] for q in pairs]),
                allocated_peak=max(q["allocated"] for q in pairs),
                max_delta=max(q["max_delta"] for q in pairs),
                device_mib=max(q["device_mib"] for q in pairs),
            )
        summary[p + "-" + code] = values
    dump(args.profile / "summary.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("real", "profile", "candidate", "heads", "archive", "source", "guard", "data"):
        cli.add_argument("--" + name, type=Path, required=True)
    opt = cli.parse_args()
    opt.out = opt.real
    run(opt)
