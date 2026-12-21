"""Offline stability probe of foreground coverage. No image blending or truth masks.

The first pass aligns already accepted soft mattes from independent instances.
The second recomputes layers and observed colours with unchanged camera control.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_motion_matte import stabilize
from src.ff_disparity import RADIUS as STRENGTH
from src.ff_occluder_query import recover, retrieve
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import RADIUS, SIZE, decode, layers, predict
from src.ff_query_observations import sensor_channels
from src.ff_rack_near import block
from src.ff_video_models import load_raft
from src.ff_video_io import dump

from .cover_eval import prepare, prepare_real, read_heads
from .davis import EXAMPLES, rgb_only
from .motion_replay import COUNT, Capture, Models, images, observations
from .motion_sequence import unpack
from .motion_variants import PRIORS, frame_path, read_frames, store_arrays


def align(args, code):
    real = code in EXAMPLES
    path = args.out / "alpha" / f"{code}.npz"
    if path.exists():
        return
    stacks = []
    for prior in (("vda",) if real else PRIORS):
        maps = []
        for j in range(COUNT):
            if real:
                file = args.root / "real-motion" / code / f"{j:05}.geometry.npz"
                with np.load(file) as z:
                    maps.append(z["motion_gs"][0])
            else:
                file = frame_path(args.root / "sequence", code, prior, j)
                with np.load(file) as z:
                    maps.append(z["motion_gs_alpha"])
        stacks.append(np.stack(maps))
    raw = np.stack(stacks)
    if raw.any():
        if real:
            rgb = np.stack([cv2.resize(img, SIZE, interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
                            for img in rgb_only(code, source=args.source)])
        else:
            sequence = images(args.data / "more" / code, range(COUNT))
            rgb = np.stack([sequence[j] for j in range(COUNT)])
        revised = np.stack(list(stabilize(rgb, raw)), axis=1)
    else:
        revised = raw
    store_arrays(path, dict(before=raw, after=revised))
    print(code, "active", [(x.max(axis=(-2, -1)) > 0).sum().item() for x in raw],
          "edits", [int((x != y).sum()) for x, y in zip(raw, revised, strict=True)], flush=True)


def revised(nets, head, disk, rgb, c, j, flow, pool, before, after, on):
    # The original floating point prediction is preserved outside of edits.
    if (after <= 127).all():
        return on
    sensor, alignment = prepare(rgb, c, j, flow)
    pred = head(sensor)
    old = pred.opacity
    ref = torch.as_tensor(before, device="cuda")[None, None]
    value = torch.as_tensor(after, device="cuda")[None, None]
    alpha = torch.where(ref != value, value.float() / 255, old * (ref > 0))
    np.testing.assert_array_equal((alpha[0, 0] * 255).round().byte().cpu().numpy(), after)
    scene = predict(nets.plate, rgb[j][:, :, ::-1].copy(), c.masks[j], c.guide[j],
                    float(c.anchors[j]), 0.8 * STRENGTH)
    x = np.concatenate(sensor_channels(rgb[j], c.masks[j], c.z[j]), axis=2)
    x = torch.as_tensor(x, device="cuda").permute(2, 0, 1)[None]
    bank, _ = observations(rgb, c.q, c.masks, j, flow, pool)
    ready = layers(block(scene, alpha, pred.lead * c.scale, inferred=pred.behind), radius=c.radius)
    current = nets.query(ready, x, bank)[0]
    reverse = torch.as_tensor(np.stack([v[1] for v in flow]), device="cuda").permute(0, 3, 1, 2)
    corrected = recover(current, *retrieve(*alignment, reverse, alpha))
    kw = {"near_mode": "adaptive", "near_axes": pred.axes[0]}
    closed = decode(corrected, 0, disk[:1], "adaptive", True, radius=0, **kw)
    np.testing.assert_array_equal(closed, rgb[j])
    return decode(corrected, float(c.amount[j]), disk, "adaptive", True, radius=c.radius, **kw)


def get_frames(root, code, prior, j):
    if code in EXAMPLES:
        prev = read_frames(root / "real-motion" / code / f"{j:05}.npz")
        return prev["on"], prev["recovered"]
    prev = unpack(frame_path(root / "sequence", code, prior, j))[0]
    return prev["on"], prev["motion_gs"]


def with_change(out, code, prior, j, image):
    path = frame_path(out, code, prior, j)
    if path.is_file():
        with np.load(path) as z:
            return image + z["delta"]
    summary = json.loads((out / code / "complete.json").read_text())
    if summary["changed"][PRIORS.index(prior)][j]:
        raise FileNotFoundError(path)
    return image


@torch.inference_mode()
def run(args):
    nets = Models()
    raft, transform = load_raft()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    head = read_heads(args.root / "models", ["motion_gs"])["motion_gs"][0]
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for code in args.clips:
            done = args.out / code / "complete.json"
            if done.exists():
                continue
            real = code in EXAMPLES
            with np.load(args.out / "alpha" / f"{code}.npz") as z:
                before, after = z["before"], z["after"]
            rows = np.any(before != after, axis=(-2, -1))
            if rows.any():
                if real:
                    rgb, c, _, _ = prepare_real(args, code)
                    controls = {"vda": c}
                else:
                    path = args.data / "more" / code
                    source = images(path, range(COUNT))
                    rgb = np.stack([source[j] for j in range(COUNT)])
                    controls = {prior: Capture(path, prior) for prior in PRIORS}
                    for c in controls.values():
                        c.scale = c.radius = RADIUS
                for j, _, flow in bidirectional_pairs(rgb, raft, transform):
                    for i, (prior, c) in enumerate(controls.items()):
                        dest = frame_path(args.out, code, prior, j)
                        if not rows[i, j] or dest.exists():
                            continue
                        on, prev = get_frames(args.root, code, prior, j)
                        image = revised(nets, head, disk, rgb, c, j, flow, pool, before[i, j], after[i, j], on)
                        store_arrays(dest, dict(delta=image - prev))
            dump(done, {"changed": rows.tolist(), "code": code})
            print(code, int(rows.sum()), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["align", "render"])
    for key in ("root", "data", "out", "source"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--guard", type=Path)
    p.add_argument("--clips", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.action == "align":
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(lambda code: align(args, code), args.clips))
    else:
        run(args)
