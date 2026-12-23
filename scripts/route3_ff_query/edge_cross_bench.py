"""Matched dual-prior assessment of the additional straddling step only.

All four confidence conditions use identical learned RGBA/geometry. A fixed
reference strength determines the surface, not the requested focus command.
The baseline, previous depth-step support, repeated-post treatment, and the
predicted track are kept intact. Only the scorer loads target images.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.ff_disparity import RADIUS as CONTROL
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import colors
from src.ff_repeated_posts import overlay
from src.ff_step_inference import StepRenderer
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .continuity_inputs import parser
from .continuity_render import frozen_step, posts, uses_steps
from .cover_eval import read_heads
from .edge_cross_video import ARMS, difference, observe
from .motion_replay import Models
from .motion_variants import PRIORS, frame_path
from .order_replay import save
from .overall_real import version_frames
from .signed_insert import replayed, source, unchanged_field
from .stats import read
from .step_real import original

REFERENCE = 0.8 * CONTROL


def possible(camera):
    """Cheap, conservative necessary test before invoking either learned head.

    An eligible jump needs observed near and far seeds, no more than
    fourteen pixels from the site. The seed averages add two pixels.
    """
    kernel = np.ones((35, 35), np.uint8)
    values = []
    for d, m, t in zip(camera.guide, camera.masks, camera.anchors, strict=True):
        z = (d - float(t)) * REFERENCE
        a = (z > 1.99) & ~m
        b = (z < -1.99) & ~m
        values.append(bool(a.any() and b.any() and np.any(cv2.dilate(a.astype("uint8"), kernel)[b])))
    return values


def apply(args, code, p, j, step, block, votes, data, disks, rgb):
    controls = data[p]
    frames = replayed(args, code, p, j)
    additions = {}
    count = {}
    post = posts(args, code, p, controls, rgb, j)
    pre = None
    if post is not None:
        prev = SimpleNamespace(
            poles=args.poles, real=args.real, visibility=args.visibility, out=args.prior_run
        )
        pre = version_frames(prev, code, p, j)["step"]
        corrected = colors(overlay(pre, *post, 0.0, controls.radius, disks))
        np.testing.assert_array_equal(corrected, frames["native"])
    cache = {}
    for pos, (lens, before) in enumerate(frames.items()):
        amount = 0.0 if lens == "hold" else float(controls.amount[j])
        if amount not in cache:
            rendering = before if pre is None else pre
            diff, stats = difference(
                block,
                votes,
                rendering,
                rgb[j],
                controls.masks[j],
                disks,
                controls.radius,
                1.0 - amount,
                ARMS,
                pin=pos == 0,
            )
            if post is not None:
                for arm, delta in diff.items():
                    if not delta.any():
                        continue
                    merged = colors(overlay(pre + delta, *post, amount, controls.radius, disks))
                    diff[arm] = merged - before
            cache[amount] = diff, stats
        delta, stats = cache[amount]
        additions[lens] = {k: before + delta[k] if k in delta else before for k in ARMS}
        if pos == 0:
            count = {k: v["mass"] for k, v in stats.items()}
    return additions, frames, count


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    nets, raft = Models(), load_raft()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    root = args.out / ("native/" + args.name if args.dynamic else args.name + "/" + args.series)
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(3) as io:
        for code in args.clips:
            report = root / code / ("done.json" if args.dynamic else "ready.json")
            if report.is_file():
                saved = read(report)
                assert tuple(saved["arms"]) == ARMS and saved["clip"] == code
                continue
            history = {p: None for p in PRIORS}
            count = {p: dict.fromkeys(ARMS, 0) for p in PRIORS}
            mass = {p: dict.fromkeys(ARMS, 0.0) for p in PRIORS}
            rgb, cams = source(args, code)
            flags = {p: possible(c) for p, c in cams.items()}
            checks = 0
            queue = []
            steps = {
                p: StepRenderer(args.steps, disk, REFERENCE, c.radius, 1.5 * c.radius)
                for p, c in cams.items()
                if args.dynamic or any(flags[p])
            }
            reuse = {p: args.dynamic or uses_steps(args, code, p) for p in steps}
            if steps:
                for j, _, flow in bidirectional_pairs(rgb, *raft):
                    for p, step in steps.items():
                        c = cams[p]
                        if not flags[p][j] and not args.dynamic and not reuse[p]:
                            history[p] = None
                            continue
                        state = original(rgb, c, j, flow, nets, head, pool)
                        if reuse[p]:
                            frozen_step(step, j, rgb, c, state, flow)
                        if not flags[p][j] and not args.dynamic:
                            history[p] = None
                            continue
                        block, w, history[p], _ = observe(
                            step,
                            rgb[j],
                            c.guide[j],
                            c.anchors[j],
                            c.masks[j],
                            state,
                            None,
                            flow,
                            history[p],
                            ARMS,
                        )
                        if block is not None:
                            checks += 1
                            if not flags[p][j]:
                                raise ValueError("Necessary condition disagrees")
                        if block is None and not args.dynamic:
                            continue
                        output, base, area = apply(args, code, p, j, step, block, w, cams, disk, rgb)
                        rec = {}
                        if args.dynamic:
                            rec["field"] = unchanged_field(state)
                        for k in ARMS:
                            mass[p][k] += area[k]
                            count[p][k] += int(any(not np.array_equal(base[t], output[t][k]) for t in base))
                            if args.dynamic:
                                rec[k + "_hold"] = output["hold"][k]
                                rec[k + "_pull"] = output["pull"][k] - output["hold"][k]
                            else:
                                rec[k] = output["native"][k] - base["native"]
                        if len(queue) >= 3:
                            queue.pop(0).result()
                        queue.append(io.submit(save, frame_path(root, code, p, j), rec))
                        del block
            for t in queue:
                t.result()
            dump(
                report,
                dict(
                    clip=code,
                    frames=25,
                    n=25,
                    priors=PRIORS,
                    arms=ARMS,
                    changes=count,
                    mass=mass,
                    eligibility={p: sum(z) for p, z in flags.items()},
                    pin_checks=checks,
                    pin_max=0,
                    pupil=32,
                ),
            )
            print(code, checks, count, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    cli = parser()
    for k in ("dev", "poles"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--dynamic", action="store_true")
    cli.add_argument("--name", default="bracket")
    args = cli.parse_args()
    if args.dynamic and args.series != "synth":
        cli.error("Invalid series")
    run(args)
