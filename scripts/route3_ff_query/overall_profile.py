"""Cost of the frozen motion + depth-step renderer. No checkpoint or fitting changes.

One explicit idle GPU, synchronized 25-frame calls, with independent timing and
operator-count passes. The optional repeated-post pass reuses the decoded
images and guide, without re-estimating motion or writing to a scratch disk.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from src.ff_disparity import RADIUS
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import colors
from src.ff_repeated_posts import (
    confirmed,
    detect,
    overlay,
    propose_posts,
    scene_for_posts,
)
from src.ff_step_inference import StepRenderer
from src.ff_step_layers import integrate
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import prepare_tracked, read_heads
from .davis import EXAMPLES
from .edge_profile import exclusive, memory_probe
from .motion_replay import Models
from .motion_variants import PRIORS
from .overall_real import control, parser, version_frames
from .stats import read
from .step_real import byte, original

N = 25
POST = "dog-agility"


def components(args):
    nets = Models()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    flow = load_raft()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    step = StepRenderer(args.steps, disk, 0.8 * RADIUS, 0.8 * RADIUS, 1.5 * 0.8 * RADIUS)
    modules = dict(
        plate=nets.plate,
        near=nets.near,
        query=nets.query,
        cover=head,
        step=step.head,
        verifier=step.verify,
        raft=flow[0],
    )
    return (nets, head, flow, step, disk), modules


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def render(raw, c, models):
    nets, head, flow, step, disk = models
    step.previous = step.current = None
    step.index = -1
    assert abs(step.unit - c.radius) < 1.0e-5
    frames = []
    with ThreadPoolExecutor(4) as pool:
        for j, _, ff in bidirectional_pairs(raw, *flow):
            state = original(raw, c, j, ff, nets, head, pool)
            step.observe(j, raw[j], c.guide[j], c.anchors[j], c.masks[j], state, ff)
            base = byte(integrate(state, c.radius, 0.0, disk))
            frames.append(step.render(base, c.radius, 1.0))
    step.current = step.previous = None
    return np.stack(frames)


def series(raw, c, frames, disk):
    # Pole trace stores signed CoC in steps of 1/256 px.
    h = (c.guide.astype("f") - np.array(c.anchors, dtype="f")[:, None, None]) * c.radius
    h = np.rint(h * 256.0).astype("i2").astype("f") / 256.0
    lines = confirmed([detect(depth) for depth in h], h.shape[1:])
    if not any(lines):
        return frames, 0
    out = frames.copy()
    count = 0
    for j, item in enumerate(lines):
        if item:
            post = propose_posts(raw[j], h[j], c.masks[j], item)
            scene = scene_for_posts(raw[j], post, c.radius, "cuda")
            out[j] = colors(overlay(frames[j], scene, post, 0.0, c.radius, disk))
            count += 1
    return out, count


def verify(args, code, p, raw, general, delivery):
    err = {}
    for k in ("step", "latest"):
        err[k] = [0, 0]
    for j in range(N):
        expected = version_frames(args, code, p, j)
        for k, stack in zip(("step", "latest"), (general, delivery), strict=True):
            diff = cv2.absdiff(expected[k], stack[j])
            err[k][0] = max(err[k][0], int(diff.max()))
            err[k][1] += int(diff.sum(dtype="i8"))
    for maximum, total in err.values():
        if maximum > 1 or total / raw.size > 0.001:
            raise ValueError((code, p, err))
    return err


def schedule():
    return [(p, code) for code in (*EXAMPLES, POST) for p in PRIORS]


@torch.inference_mode()
def timed(args, models, gpu):
    dest = args.out / "timing"
    for r in (-1, 0, 1):
        todo = schedule()
        if r < 0:
            todo = [("vda", "goat"), ("dpL", POST)]
        elif r % 2:
            todo = todo[::-1]
        for p, code in todo:
            path = dest / f"{p}-{code}-{r}.json"
            if path.is_file():
                assert read(path)["gpu"] == gpu
                continue
            signals = control(args, code, p)
            torch.manual_seed(0)
            exclusive(gpu)
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            with memory_probe(gpu) as samples:
                t0 = now()
                raw, c, *_ = prepare_tracked(args.source, code, *signals)
                t1 = now()
                general = render(raw, c, models)
                t2 = now()
                allocated = torch.cuda.max_memory_allocated() / 2**30
                reserved = torch.cuda.max_memory_reserved() / 2**30
                sample_count = len(samples)
                delivery, triggered = series(raw, c, general, models[-1])
                t3 = now()
            if triggered != (N if code == POST else 0):
                raise ValueError((code, p, triggered))
            comparison = verify(args, code, p, raw, general, delivery)
            report = dict(
                prior=p,
                clip=code,
                frames=N,
                repeat=r,
                screened_frames=N,
                post_frames=triggered,
                input_s=t1 - t0,
                core_s=t2 - t1,
                e2e_s=t2 - t0,
                post_s=t3 - t2,
                all_s=t3 - t0,
                allocated_gib=allocated,
                reserved_gib=reserved,
                sample_gib=max(samples[:sample_count]) / 1024,
                all_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                all_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                all_sample_gib=max(samples) / 1024,
                compared=comparison,
                gpu=gpu,
                device=torch.cuda.get_device_name(),
            )
            print(
                p, code, r, round(t2 - t0, 3), round(t3 - t2, 3), round(allocated, 3), comparison, flush=True
            )
            if r >= 0:
                dump(path, report)
            del general, delivery


if __name__ == "__main__":
    args = parser().parse_args()
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if not gpu.isdecimal() or os.environ["CUDA_DEVICE_ORDER"] != "PCI_BUS_ID":
        raise ValueError("Use a single explicit physical device")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    exclusive(gpu)
    loaded, _ = components(args)
    timed(args, loaded, gpu)
