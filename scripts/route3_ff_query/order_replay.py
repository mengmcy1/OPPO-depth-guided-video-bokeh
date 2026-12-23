"""Controlled focus pull and subject hold from one RGB-only reconstruction.

The tracker and near-layer policy do not receive any of the validation
billboards, their type, motion, projection, depth or time of crossing.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.ff_continuity import associate
from src.ff_disparity import RADIUS as CONTROL
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import RADIUS
from src.ff_step_inference import StepRenderer
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .continuity_inputs import masks
from .continuity_render import compose, frozen_step
from .cover_eval import prepare, read_heads
from .motion_replay import Capture, Models, images
from .motion_variants import frame_path, store_arrays
from .step_real import original


def controls(folder, prior):
    c = Capture(folder, prior)
    c.radius = c.scale = RADIUS
    return c


def inputs(folder):
    seq = images(folder, range(25))
    return np.stack([seq[j] for j in range(25)])


def analyze(c, rgb, flows, head):
    items = []
    for j, flow in enumerate(flows):
        sensor, align = prepare(rgb, c, j, flow)
        pred = head(sensor)
        _, strict, _, weak = masks(pred, align, c.masks[j])
        items.append([strict, weak, (pred.opacity[0, 0] * 255).round().byte().cpu().numpy()])
    direct, wide, alpha = [np.stack(x) for x in zip(*items, strict=True)]
    _, track = associate(rgb, direct, wide)
    _, cross = associate(rgb, direct, wide, subject=c.masks)
    return {"base": direct, "loose": wide, "track": track, "cross": cross}, alpha


def surfaces(scene):
    # Measurements only. Preserve the fallback scene if the sensor head is silent.
    if scene.blocker is None:
        return np.zeros((2, 576, 1024), dtype=np.uint8)
    color, z = scene.blocker
    alpha = color[3]
    lead = (z.reshape_as(alpha) - 1) * 128
    return torch.stack([alpha * 255, lead]).round().clamp(0, 255).byte().cpu().numpy()


def pair(c, j, state, unit, step, rgb):
    frames = {}
    for key, amount in (("pull", c.amount[j]), ("hold", 0.0)):
        if key == "hold" and c.amount[j] == 0:
            frames[key] = frames["pull"]
        else:
            ctrl = SimpleNamespace(radius=c.radius, amount={j: float(amount)})
            frames[key] = compose(state, ctrl, unit, step, None, rgb, j)
    return frames


def save(path, values):
    if path.is_file():
        with np.load(path) as z:
            for k, v in values.items():
                np.testing.assert_array_equal(z[k], v)
    else:
        store_arrays(path, values)


@torch.inference_mode()
def replay(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    nets, raft = Models(), load_raft()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    root = args.out / "replay"
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(4) as io:
        for i in range(args.start, args.stop):
            code = f"path-{i:02}"
            folder = args.out / "dev" / code
            todo = [p for p in args.priors if not (root / code / (p + ".json")).is_file()]
            if not todo:
                continue
            rgb = inputs(folder)
            flows = [None] * len(rgb)
            for j, ids, flow in bidirectional_pairs(rgb, *raft):
                flows[j] = flow
            for p in todo:
                if not (folder / ("cluster-" + p + ".json")).exists():
                    if args.available:
                        continue
                    raise FileNotFoundError(folder / p)
                camera = controls(folder, p)
                decisions, prob = analyze(camera, rgb, flows, head)
                step = StepRenderer(args.steps, disk, 0.8 * CONTROL, camera.radius, 1.5 * camera.radius)
                jobs = []
                changed = 0
                for j, flow in enumerate(flows):
                    base = original(rgb, camera, j, flow, nets, head, pool)
                    frozen_step(step, j, rgb, camera, base, flow)
                    out = pair(camera, j, base, disk, step, rgb)
                    out["base"] = surfaces(base)
                    out["raw"] = prob[j]
                    out["selection"] = np.packbits(np.stack([v[j] for v in decisions.values()]), axis=2)
                    if not np.array_equal(decisions["base"][j], decisions["cross"][j]):
                        state = original(
                            rgb, camera, j, flow, nets, head, pool, selected=decisions["cross"][j]
                        )
                        revised = pair(camera, j, state, disk, step, rgb)
                        out.update({"delta_" + k: im - out[k] for k, im in revised.items()})
                        out["appeared"] = surfaces(state)
                        changed += 1
                    if len(jobs) >= 6:
                        jobs.pop(0).result()
                    jobs.append(io.submit(save, frame_path(root, code, p, j), out))
                for future in jobs:
                    future.result()
                count = {k: int(v.any((1, 2)).sum()) for k, v in decisions.items()}
                dump(
                    root / code / (p + ".json"),
                    dict(
                        prior=p,
                        frames=len(rgb),
                        pupil=len(disk),
                        active=count,
                        order=list(decisions),
                        changed=changed,
                        pin_max=0,
                        legacy=camera.blocker,
                    ),
                )
                print(code, p, changed, count, round(time.monotonic() - start, 1), flush=True)


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "steps", "archive"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--priors", nargs="+", choices=("vda", "dpL"), default=["vda", "dpL"])
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--stop", type=int, default=24)
    cli.add_argument("--available", action="store_true")
    return cli


if __name__ == "__main__":
    replay(arguments().parse_args())
