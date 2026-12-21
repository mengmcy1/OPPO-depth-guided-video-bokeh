"""Run a complete focus pull without using any label or archived rendering.

One RAFT forward/backward stream serves both depth priors. All trained heads see
the same RGB and tracking inputs. Keep outputs as lossless differences from
the existing Query, allowing independent evaluation after inference.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_disparity import RADIUS as STRENGTH
from src.ff_motion_cover import proposal
from src.ff_occluder_query import recover, retrieve
from src.ff_query_flow import bidirectional_pairs, source_indices
from src.ff_query_inference import RADIUS, decode, layers, predict
from src.ff_quadrature import pupil
from src.ff_rack_near import block
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import prepare, read_heads
from .more_inputs import codes
from .motion_replay import COUNT, Capture, Models, images, observations
from .motion_variants import PRIORS, frame_path, store_arrays


def render(nets, heads, disk, rgb, scene, j, flow, pool):
    raw = rgb[j]
    bank, _ = observations(rgb, scene.q, scene.masks, j, flow, pool)
    sensor, align = prepare(rgb, scene, j, flow)
    base, x = nets.base(raw, scene, j)
    old = nets.query(base, x, bank)[0]

    def image(state, **kw):
        return decode(state, float(scene.amount[j]), disk, "adaptive", True, **kw)

    baseline = image(old)
    # Byte differences wrap modulo 256 on write and read.
    payload = {"on": baseline, "off": image(base) - baseline}
    bare, reverse = None, None
    for key, (net, cfg) in heads.items():
        item = proposal(net, sensor, align, scene.masks[j], temporal=not cfg["single"])
        if item is None:
            payload[key] = np.zeros_like(raw)
            payload[key + "_alpha"] = np.zeros(raw.shape[:2], dtype=np.uint8)
            continue
        if bare is None:
            bare = predict(nets.plate, raw[:, :, ::-1].copy(), scene.masks[j], scene.guide[j],
                           float(scene.anchors[j]), 0.8 * STRENGTH)
            reverse = torch.as_tensor(np.stack([v[1] for v in flow]), device="cuda").permute(0, 3, 1, 2)
        pred, _, opacity, lead = item
        split = block(bare, opacity, lead * RADIUS, inferred=pred.behind)
        current = nets.query(layers(split), x, bank)[0]
        revised = recover(current, *retrieve(*align, reverse, opacity))
        kw = {"near_mode": cfg["project"], "near_axes": pred.axes[0]}
        closed = decode(revised, 0, disk[:1], "adaptive", True, radius=0, **kw)
        np.testing.assert_array_equal(closed, raw)
        payload[key] = image(revised, **kw) - baseline
        payload[key + "_alpha"] = (opacity[0, 0].clamp(0, 1) * 255).round().byte().cpu().numpy()
    return payload


def unpack(path):
    with np.load(path, allow_pickle=False) as z:
        on = z["on"]
        pictures = {"on": on}
        supports = {}
        for k in z.files:
            if k.endswith("_alpha"):
                supports[k[:-6]] = z[k]
            elif k != "on":
                pictures[k] = z[k] + on
    return pictures, supports


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    nets = Models()
    heads = read_heads(args.model_dir, args.models)
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    raft, transform = load_raft()
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(2) as writer:
        for code in args.clips:
            done = args.out / code / "complete.json"
            if done.exists():
                continue
            path = args.data / "more" / code
            inputs = images(path, range(COUNT))
            rgb = np.stack([inputs[j] for j in range(COUNT)])
            del inputs
            captures = {p: Capture(path, p) for p in args.priors}
            for c in captures.values():
                c.scale = RADIUS
            pending = []
            for j, ids, flow in bidirectional_pairs(rgb, raft, transform):
                assert ids == source_indices(j, COUNT)
                for p, c in captures.items():
                    dest = frame_path(args.out, code, p, j)
                    if dest.exists():
                        with np.load(dest) as z:
                            if not set(args.models).issubset(z.files):
                                raise ValueError(f"Different comparison in {dest}")
                        continue
                    payload = render(nets, heads, disk, rgb, c, j, flow, pool)
                    if len(pending) >= 2:
                        pending.pop(0).result()
                    pending.append(writer.submit(store_arrays, dest, payload))
            for job in pending:
                job.result()
            dump(done, dict(clips=code, frames=COUNT, models=args.models, priors=args.priors, samples=32))
            print(code, round(time.monotonic() - start, 1), round(torch.cuda.max_memory_reserved() / 2**30, 3),
                  flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "model-dir", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--clips", nargs="+", default=codes())
    p.add_argument("--models", nargs="+", default=["motion_gs", "motion_2d"])
    p.add_argument("--priors", nargs="+", choices=PRIORS, default=PRIORS)
    run(p.parse_args())
