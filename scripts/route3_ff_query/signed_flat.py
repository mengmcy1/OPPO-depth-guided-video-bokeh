"""Counterfactual for the old renderer on dev clips with planar backdrops.

Intervene only on the old far-surface disparity. Keep its colors, step
patches, front estimates and focal controls. Never select on label values.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import cv2
import numpy as np
import torch

from src.ff_disparity import RADIUS as CONTROL
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_step_inference import StepRenderer
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .continuity_render import frozen_step
from .cover_eval import read_heads
from .motion_replay import Models
from .motion_variants import frame_path
from .order_replay import arguments, controls, inputs, pair, save, surfaces
from .step_real import original


def planar(scene):
    z = scene.d.clone()
    z[:, 1] = 0.0
    return replace(scene, d=z)


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    nets, raft = Models(), load_raft()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    root = args.out / "native" / "flat"
    begin = time.monotonic()
    with ThreadPoolExecutor(4) as workers, ThreadPoolExecutor(3) as io:
        for i in range(args.start, args.stop):
            code = f"path-{i:02}"
            dest = root / code / "done.json"
            if dest.exists():
                continue
            rgb = inputs(args.dev / "dev" / code)
            cams = {p: controls(args.dev / "dev" / code, p) for p in args.priors}
            steps = {
                p: StepRenderer(args.steps, disk, 0.8 * CONTROL, c.radius, 1.5 * c.radius)
                for p, c in cams.items()
            }
            checks = 0
            queue = []
            for j, _, flow in bidirectional_pairs(rgb, *raft):
                for p, c in cams.items():
                    base = original(rgb, c, j, flow, nets, head, workers)
                    frozen_step(steps[p], j, rgb, c, base, flow)
                    with np.load(frame_path(args.dev / "replay", code, p, j)) as z:
                        np.testing.assert_array_equal(surfaces(base), z["base"])
                        if j == 12:
                            match = pair(c, j, base, disk, steps[p], rgb)
                            for key, value in match.items():
                                np.testing.assert_array_equal(value, z[key])
                                checks += 1
                    state = planar(base)
                    torch.testing.assert_close(state.pinhole(), base.pinhole(), atol=0, rtol=0)
                    output = pair(c, j, state, disk, steps[p], rgb)
                    # Save only actual old front and actor support for the common evaluator.
                    # Auxiliary middle sheet absent, last channel is an unused placeholder.
                    new = surfaces(base)
                    three = torch.zeros_like(base.alpha[0, 0])
                    fg = (base.alpha[0, 0] * 255).round().byte().cpu().numpy()
                    zero = three.byte().cpu().numpy()
                    field = np.stack([new[0], fg, zero, zero, zero])
                    values = dict(
                        field=field, flat_hold=output["hold"], flat_pull=output["pull"] - output["hold"]
                    )
                    if len(queue) >= 4:
                        queue.pop(0).result()
                    queue.append(io.submit(save, frame_path(root, code, p, j), values))
            for f in queue:
                f.result()
            dump(
                dest,
                dict(run="flat", priors=args.priors, n=len(rgb), pupil=len(disk), pin_max=0, checks=checks),
            )
            print(code, round(time.monotonic() - begin, 1), flush=True)


if __name__ == "__main__":
    from pathlib import Path

    cli = arguments()
    cli.add_argument("--dev", type=Path, required=True)
    run(cli.parse_args())
