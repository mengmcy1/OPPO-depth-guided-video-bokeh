"""Same-camera, all-surface GS versus bilinear splatting on three matched frames.

The inference stage returns no references. For an optional labelled diagnostic,
change only the nearest disparity after the retrieved colours, opacities and
all other geometry have been fixed. Never use that substitution at inference.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_disparity import RADIUS as STRENGTH
from src.ff_motion_cover import proposal
from src.ff_occluder_query import recover, retrieve
from src.ff_quadrature import pupil
from src.ff_query_inference import RADIUS, decode, layers, predict
from src.ff_rack_near import block

from .cover_eval import prepare, read_heads
from .more_inputs import codes
from .motion_blocker import with_depth
from .motion_replay import TIMES, Capture, Models, flow_path, images, observations
from .motion_variants import PRIORS, Readers, frame_path, read_frames, store_frames

PAIRS = {"paired": "motion_gs", "plane": "motion_2d", "paired2": "motion_gs2", "plane2": "motion_2d2"}


def infer(nets, heads, readers, rgb, camera, flow, j, pool):
    """Yield differently trained scenes for exactly the same observations."""
    bank, _ = observations(rgb, camera.q, camera.masks, j, flow, pool)
    base, x = nets.base(rgb[j], camera, j)
    sensor, alignment = prepare(rgb, camera, j, flow)
    plate = None
    for name, cover in PAIRS.items():
        net, cfg = heads[cover]
        reader, settings = readers.models[name]
        if cfg["project"] != settings["project"] or cfg["single"] or settings["directional"] != 0.5:
            raise ValueError((name, cover))
        found = proposal(net, sensor, alignment, camera.masks[j])
        if found is None:
            state = base
            axes = None
            views = ()
        else:
            if plate is None:
                plate = predict(nets.plate, rgb[j][:, :, ::-1].copy(), camera.masks[j], camera.guide[j],
                                float(camera.anchors[j]), 0.8 * STRENGTH)
            pred, _, opacity, lead = found
            state = layers(block(plate, opacity, lead * RADIUS, inferred=pred.behind))
            axes = pred.axes[0]
            reverse = torch.as_tensor(np.stack([v[1] for v in flow]), device="cuda").permute(0, 3, 1, 2)
            views = tuple(retrieve(*alignment, reverse, opacity))

        def estimate(model):
            fitted = model(state, x, bank)[0]
            return recover(fitted, *views) if views else fitted

        if name == "paired":
            yield "recovered", estimate(nets.query), axes
        yield name, estimate(reader), axes


def compare(nets, heads, readers, rgb, camera, flow, j, pool, previous, disk, diagnostic_depth):
    raw = rgb[j]
    result = {key: previous[key] for key in ("off", "on")}

    def scored(state, axes, op):
        near = op
        if state.blocker is not None and axes is None:
            # Original fixed near layer on fallback. A push ignores all controls.
            near = "push" if op in ("push", "push_gated") else "fixed"
            axes = torch.zeros_like(state.gs[0, :6])
        kw = dict(near_axes=axes, near_mode=near)
        closed = decode(state, 0.0, disk[:1], op, True, radius=0.0, **kw)
        np.testing.assert_array_equal(closed, raw)
        return decode(state, float(camera.amount[j]), disk, op, True, **kw)

    for key, state, axes in infer(nets, heads, readers, rgb, camera, flow, j, pool):
        method = "push" if key.startswith("plane") else "adaptive"
        result[key] = scored(state, axes, method)
        if key != "recovered":
            continue
        np.testing.assert_array_equal(result[key], previous[key])
        for op in ("push", "push_gated", "tangent", "fixed"):
            result["all_" + op] = scored(state, axes, op)
        # Only apply the known distance to accepted predicted blockers. The
        # optional score is never used to create any non-diagnostic condition.
        result["reference_lead"] = result[key]
        if diagnostic_depth is not None and axes is not None:
            result["reference_lead"] = scored(with_depth(state, diagnostic_depth), axes, "adaptive")
    return result


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    nets = Models()
    heads = read_heads(args.root / "models", PAIRS.values())
    readers = Readers(args.root / "models", PAIRS.keys())
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    labelled = {row["code"]: row["depth_extra"] for row in json.loads(args.plan.read_text())
                if row["kind"] == "front"}
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for code in args.clips:
            path = args.data / "more" / code
            rgb = images(path, TIMES)
            for p in PRIORS:
                camera = Capture(path, p)
                camera.scale = RADIUS
                for j in TIMES:
                    dest = frame_path(args.out, code, p, j)
                    if dest.exists():
                        continue
                    original = read_frames(frame_path(args.root / "matched", code, p, j))
                    flow = np.load(flow_path(args.root, code, j), "r")
                    result = compare(nets, heads, readers, rgb, camera, flow, j, pool,
                                     original, disk, labelled.get(code))
                    store_frames(dest, result)
            print(code, round(time.monotonic()-start, 1), round(torch.cuda.max_memory_reserved()/2**30, 2),
                  flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "data", "out", "plan"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--clips", nargs="+", default=codes(), choices=codes())
    run(p.parse_args())
