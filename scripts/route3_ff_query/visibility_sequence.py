"""Apply a motion-supported depth split and a shared sparse Gaussian bank.

This is an opt-in experiment. All arms use a common center-view mask and the
same input frames and controls as the prior checkpoint. No reference images
participate in selection. The optical head uses the first training seed.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.aperture_renderer import srgb_to_linear
from src.ff_aperture_axes import ApertureAxes
from src.ff_aperture_motion import patch
from src.ff_depth_step import StepHead, StepVerifier
from src.ff_disparity import RADIUS as CONTROL
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import RADIUS, colors, restore
from src.ff_step_inference import refine_support
from src.ff_step_layers import propose
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import read_heads
from .davis import EXAMPLES
from .edge_sequence_score import load_frames
from .motion_replay import COUNT, Capture, Models, images
from .motion_variants import PRIORS, frame_path, read_frames, store_arrays
from .stats import read
from .step_real import inputs, original, quantize, unpack_inputs

ARMS = ("fixed", "flat", "deep", "collapse")


def process(args, code, p, j, rgb, c, flow, nets, cover, pool, heads, unit, previous):
    state = original(rgb, c, j, flow, nets, cover, pool)
    x, d, m = unpack_inputs(rgb, c, j)
    excluded = m | (state.alpha > 0.01)
    if state.blocker is not None:
        excluded |= state.blocker[0][None, 3:4] > 0.01
    if args.davis:
        focus = 1.0
        base = read_frames(args.real / p / code / f"{j:05}.npz")["after"]
    else:
        d = d * (0.8 * CONTROL / c.radius)
        focus = 1.0 - float(c.amount[j])
        base = load_frames(
            SimpleNamespace(archive=args.archive, frames=args.baseline / "sequence"), code, j, p
        )["after"]
    prop = propose(x, d, excluded, c.radius, heads["step"], verifier=heads["verify"])
    payload = {"active": np.array(False), "mass": np.zeros(3), "points": np.zeros(3)}
    if prop is None:
        previous[p] = None
        return payload
    scores, previous[p] = refine_support(
        prop, flow, d, previous.get(p), rgb[j], remember=args.remember, at_step=args.at_step
    )
    # Match the pre-existing confidence rule. Motion is an additional condition.
    motion = scores * prop.learned
    support = prop.support
    payload["mass"] = np.array(
        [float(support.sum()), float((support * prop.learned).sum()), float((support * motion).sum())]
    )
    block = patch(prop, d, motion, unit, maximum=1.5 * c.radius)
    if block is None:
        return payload
    payload["active"] = np.array(True)
    bank = block.bank
    payload["points"] = np.array([bank.alpha.numel(), bank.allocated, bank.opened])
    payload["gauge"] = np.array(block.gauge)
    roi = block.roi
    baseline = srgb_to_linear(torch.as_tensor(base[roi], device=d.device).float() / 255.0)
    if args.davis:
        payload["motion"] = quantize(scores * support)
        payload["weight"] = quantize(motion * support)
    for name in args.arms:
        axes = heads.get("deep" if name == "collapse" else name)
        output = block.paint(
            unit, c.radius, focus, axes=axes, volume=name != "flat", collapse=name == "collapse", pin=True
        )
        new = colors(torch.lerp(baseline, output, block.active[..., None]))
        frame = np.zeros_like(base)
        frame[roi] = new - base[roi]
        assert not frame[c.masks[j]].any()
        payload[name] = frame
    return payload


@torch.no_grad()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    nets, raft = Models(), load_raft()
    cover = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    heads = {k: restore(ApertureAxes(), args.axes / (k + ".pt")) for k in ("flat", "deep")}
    heads.update(
        step=restore(StepHead(), args.heads / "oriented/head.pt"),
        verify=restore(StepVerifier(), args.heads / "verify/head.pt"),
    )
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(2) as writer:
        for code in args.clips:
            folder = args.out / code
            if (folder / "ready.json").is_file():
                info = read(folder / "ready.json")
                if (
                    tuple(info["arms"]) != tuple(args.arms)
                    or info.get("remember", False) != args.remember
                    or info.get("at_step", False) != args.at_step
                ):
                    raise ValueError("Use separate output directories per experiment")
                continue
            if args.davis:
                camera = {}
                rgb = None
                for p in PRIORS:
                    inputs_p, camera[p] = inputs(args, code, p)
                    if rgb is not None:
                        np.testing.assert_array_equal(rgb, inputs_p)
                    rgb = inputs_p
            else:
                root = args.data / "more" / code
                camera = {p: Capture(root, p) for p in PRIORS}
                source = images(root, range(COUNT))
                rgb = np.stack([source[j] for j in range(COUNT)])
                del source
                for c in camera.values():
                    c.scale = c.radius = RADIUS
            assert len(rgb) == 25
            jobs = []
            previous = {}
            for j, ids, flow in bidirectional_pairs(rgb, *raft):
                for p, c in camera.items():
                    path = frame_path(args.out, code, p, j)
                    if path.exists() and not args.remember:
                        continue
                    out = process(args, code, p, j, rgb, c, flow, nets, cover, pool, heads, disk, previous)
                    if path.exists():
                        with np.load(path) as old:
                            for k, v in out.items():
                                np.testing.assert_array_equal(old[k], v)
                        continue
                    if len(jobs) >= 3:
                        jobs.pop(0).result()
                    jobs.append(writer.submit(store_arrays, path, out))
                if (j + 1) % 10 == 0:
                    print(code, j + 1, round(time.monotonic() - start, 2), flush=True)
            for job in jobs:
                job.result()
            totals = {}
            for p in PRIORS:
                active = 0
                mass = []
                gauge = []
                num = []
                for j in range(COUNT):
                    with np.load(frame_path(args.out, code, p, j)) as z:
                        active += int(z["active"])
                        mass.append(z["mass"])
                        num.append(z["points"])
                        gauge.append(float(z["gauge"]) if z["active"] else 0.0)
                        if z["active"]:
                            assert all(k in z for k in args.arms)
                totals[p] = dict(
                    active=active,
                    weight=np.sum(mass, 0).tolist(),
                    points=np.sum(num, 0).tolist(),
                    max_gauge=max(gauge),
                )
            dump(
                folder / "ready.json",
                dict(
                    clip=code,
                    arms=args.arms,
                    frames=COUNT,
                    totals=totals,
                    samples=len(disk),
                    remember=args.remember,
                    at_step=args.at_step,
                ),
            )
            print(code, "ready", totals, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("real", "guard", "source", "archive", "baseline", "data", "heads", "axes", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--davis", action="store_true")
    cli.add_argument("--remember", action="store_true")
    cli.add_argument("--at-step", action="store_true")
    cli.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    cli.add_argument("--clips", nargs="+", required=True)
    cfg = cli.parse_args()
    if cfg.at_step and not cfg.remember:
        cli.error("--at-step uses the retained motion evidence. Specify --remember.")
    if cfg.davis and not set(cfg.clips).issubset(EXAMPLES):
        raise ValueError(cfg.clips)
    run(cfg)
