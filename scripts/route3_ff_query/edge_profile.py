"""Matched DAVIS deployment probe. No change to the official efficiency harness.

Time the complete renderer for 25 frames with given controls. Start before
loading the original JPEGs, end at CPU RGB8. Include the public ATB adapter
including its input preparation. The shared depth/track stage, model loading,
writing final files and quality checks are outside. Run on one idle, explicit GPU.
"""
import argparse
import os
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_edge_repair import SELECTED, repair_scene
from src.ff_occluder_query import recover
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import decode
from src.ff_video_io import dump
from src.ff_video_models import configure_gpu, load_raft

from .cover_eval import prepare_tracked, read_heads
from .davis import EXAMPLES, N
from .edge_control import estimate
from .edge_real import camera
from .motion_replay import Models
from .motion_variants import PRIORS, read_frames
from .stats import read


def device_read(gpu, name):
    return subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-" + name,
                                    "--format=csv,noheader,nounits"], text=True).strip()


def exclusive(gpu):
    occupied = {int(v) for v in device_read(gpu, "compute-apps=pid").splitlines() if v}
    if occupied - {os.getpid()}:
        raise RuntimeError("Device shared, discard timing")


@contextmanager
def memory_probe(gpu):
    readings = []
    stop = threading.Event()
    errors = []

    def sample():
        try:
            while not stop.is_set():
                readings.append(int(device_read(gpu, "gpu=memory.used")))
                exclusive(gpu)
                stop.wait(.2)
        except Exception as err:
            errors.append(err)

    thread = threading.Thread(target=sample)
    thread.start()
    try:
        yield readings
    finally:
        stop.set()
        thread.join()
        if errors:
            raise errors[0]
        exclusive(gpu)


def ours(args):
    nets, raft = Models(), load_raft()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    disk = pupil(32, 1., device="cuda", dtype=torch.float32, scheme="split")

    def render(code, inputs, name):
        rgb, c, *_ = prepare_tracked(args.source, code, *inputs)
        frames = []
        with ThreadPoolExecutor(4) as pool:
            for j, _, flow in bidirectional_pairs(rgb, *raft):
                base, x, bank, views, options = estimate(nets, head, rgb, c, j, flow, pool)
                state = nets.query(base, x, bank)[0]
                if name == "after":
                    state = repair_scene(base, state, c.masks, c.guide[j], c.anchors[j], c.scale, j, SELECTED,
                                         x=x, bank=bank)
                if views:
                    state = recover(state, *views)
                frames.append(decode(state, 0., disk, "adaptive", True, radius=c.radius, **options))
        return np.stack(frames)
    return render


def baseline(args):
    import sys

    import route3_v2data_baseline_dev3_video as video

    from .edge_atb import model, verify

    verify(args.repo, args.tree, video.FROZEN["author_commit"])
    sys.path.insert(0, str(args.repo.resolve()))
    configure_gpu(24)
    pipe = model(args, False)

    def render(code, inputs, name):
        _, _, q, f = inputs
        files = [args.source / "eval" / code / "rgb" / f"{j:05}.jpg" for j in range(N)]
        with tempfile.TemporaryDirectory(dir=args.out) as work:
            result, _ = video.run_clip(pipe, Path(work), files, q, f, [16.] * N, 4, 2, range(1, N+1))
        return np.stack([result[k+1] for k in range(N)])
    return render


def reference(args, code, prior, arm):
    if arm == "ATB":
        folder = args.out / "atb" / prior / code
        if read(folder / "complete.json")["clip_frames"] != N:
            raise ValueError("Missing ATB reference")
        return np.stack([cv2.imread(str(folder / f"{k:05}.png"))[:, :, ::-1] for k in range(N)])
    root = args.out / prior / code
    return np.stack([read_frames(root / f"{k:05}.npz")[arm] for k in range(N)])


@torch.inference_mode()
def run(args):
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if not gpu.isdecimal() or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ValueError("Choose the idle physical card before starting")
    exclusive(gpu)
    renderer = baseline(args) if args.atb else ours(args)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    labels = ["ATB"] if args.atb else ["before", "after"]
    # Balanced method order, with one untimed warm-up per method on the same clip.
    settings = [(p, c) for p in args.priors for c in args.clips]
    for repeat in range(-1, args.repeats):
        for i, (p, code) in enumerate(settings[:1] if repeat < 0 else settings):
            controls = camera(args, code, p)
            meta = read(args.out / p / code / "ready.json")
            np.testing.assert_array_equal(meta["focus"], controls[-1])
            for arm in (labels if (repeat+i) % 2 == 0 else labels[::-1]):
                path = args.out / "time" / arm / f"{p}-{code}-{repeat}.json"
                if repeat >= 0 and path.exists():
                    continue
                expected = reference(args, code, p, arm)
                exclusive(gpu)
                torch.manual_seed(0)
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                with memory_probe(gpu) as memory:
                    start = time.perf_counter()
                    result = renderer(code, controls, arm)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                d = np.abs(result.astype("i2") - expected)
                print(p, code, arm, repeat, round(elapsed, 3), max(memory), int(d.max()), float(d.mean()), flush=True)
                if d.max() > 1 or d.mean() > 1e-3:
                    raise ValueError("Timing and evaluation images disagree")
                if repeat >= 0:
                    dump(path, dict(prior=p, clip=code, arm=arm, repeat=repeat, frames=N,
                                    seconds=elapsed, fps=N/elapsed, device=dict(index=gpu, name=torch.cuda.get_device_name(0)),
                                    allocated=torch.cuda.max_memory_allocated()/2**30,
                                    reserved=torch.cuda.max_memory_reserved()/2**30,
                                    device_sample=max(memory)/1024, checks=len(memory),
                                    max_delta=int(d.max()), mean_delta=float(d.mean())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "data", "guard", "out", "archive"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("repo", "tree", "svd", "checkpoint"):
        cli.add_argument("--" + name, type=Path)
    cli.add_argument("--clips", nargs="+", choices=EXAMPLES, default=EXAMPLES)
    cli.add_argument("--priors", nargs="+", choices=PRIORS, default=PRIORS)
    cli.add_argument("--repeats", type=int, default=2)
    cli.add_argument("--atb", action="store_true")
    config = cli.parse_args()
    if config.atb and not all([config.repo, config.checkpoint, config.svd]):
        cli.error("ATB requires its repo, checkpoint and SVD")
    run(config)
