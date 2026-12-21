"""Diagnostic evaluation of an intervening layer, independent of image quality.

Score the *new* support, not a fallback to the old camera. For the true front
clips, render the sensor again with the nearest object removed, leaving the
same shutter, subject and background. Use this second sensor only for scoring.
Check reconstructed RGB against the archived 32-sample outputs before measuring
the hidden image. The traced exposure masks measure a separate property.
"""

import argparse
import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_motion.scene import manifest

from src.ff_disparity import RADIUS as STRENGTH
from src.ff_motion_cover import proposal
from src.ff_occluder_query import recover, retrieve
from src.ff_quadrature import pupil
from src.ff_query_inference import RADIUS, colors, decode, layers, predict, resize
from src.ff_rack_near import block
from src.ff_video_io import dump

from .cover_eval import prepare, read_heads
from .more import Reference, sample_points
from .motion_identity import geometry, layer_scores, visibility
from .motion_replay import TIMES, Capture, Models, flow_path, images, observations
from .motion_variants import PRIORS, frame_path, read_frames


def coverage(path, target, *, model="motion_gs"):
    with np.load(path) as f:
        alpha, _ = f[model]
    active = alpha > 127
    count = int(active.sum())
    if target is None:
        return {"pixels": count}
    actual = target > 0.5
    return {
        "pixels": count, "true": int(actual.sum()), "overlap": int((actual & active).sum()),
        "soft_true": float(target.sum(dtype="d")),
        "soft_l1": float(np.abs(alpha / 255.0 - target).sum()),
    }


def behind(scene):
    radiance = scene.fg + (1 - scene.alpha) * scene.bg
    return colors(radiance[0].permute(1, 2, 0))


def reconstruct(nets, head, frame, capture, j, flow, pool, pictures, disk):
    # This part has no access to simulation parameters or GT masks.
    bank, _ = observations(frame, capture.q, capture.masks, j, flow, pool)
    base, x = nets.base(frame[j], capture, j)
    on = nets.query(base, x, bank)[0]
    sensor, alignment = prepare(frame, capture, j, flow)
    item = proposal(head, sensor, alignment, capture.masks[j])
    if item is None:
        states = dict(on=on, motion_gs=on, recovered=on, shuffled=on)
        opts = {}
    else:
        pred, _, opacity, lead = item
        scene = predict(
            nets.plate, frame[j][:, :, ::-1].copy(), capture.masks[j], capture.guide[j],
            float(capture.anchors[j]), 0.8 * STRENGTH,
        )
        ready = layers(block(scene, opacity, lead * RADIUS, inferred=pred.behind))
        current = nets.query(ready, x, bank)[0]
        reverse = torch.as_tensor(np.stack([v[1] for v in flow]), device="cuda").permute(0, 3, 1, 2)
        views = tuple(retrieve(*alignment, reverse, opacity))
        states = dict(on=on, motion_gs=current, recovered=recover(current, *views),
                      shuffled=recover(current, *views, shuffle=True))
        opts = dict(near_axes=pred.axes[0], near_mode="adaptive")
    for key, scene in states.items():
        estimate = decode(scene, float(capture.amount[j]), disk, "adaptive", True, **({} if key == "on" else opts))
        np.testing.assert_array_equal(estimate, pictures[key], err_msg=key)
    return {key: behind(scene) for key, scene in states.items()}


def without_blocker(ref):
    unblocked = copy.copy(ref)
    unblocked.colors = ref.colors[1:]
    unblocked.motion = ref.motion[1:]
    unblocked.d = ref.d[1:]
    assert ref.d[0] > 1 and unblocked.d == [1.0, 0.0]
    return unblocked


@torch.inference_mode()
def run(args):
    library = manifest(args.assets / "data/processed/route3-v2data-2026-11-20/A/manifest.json")
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    rays = sample_points(256)
    nets = Models()
    head = read_heads(args.root / "models", ["motion_gs"])["motion_gs"][0]
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for row in json.loads(args.plan.read_text()):
            code = row["code"]
            path = args.out / (code + ".json")
            if path.exists():
                continue
            front = row["kind"] == "front"
            if front:
                ref = Reference(row, root=args.assets, library=library)
                other = without_blocker(ref)
                source = args.data / "more" / code
                frames = images(source, TIMES)
                captures = {p: Capture(source, p) for p in PRIORS}
                for c in captures.values():
                    c.scale = RADIUS
                label = np.load(source / "target.npy", mmap_mode="r")
                with np.load(args.data / "occlusion/motion" / code / "exposure.npz") as z:
                    masks = dict(z)
            results = {}
            for i, j in enumerate(TIMES):
                truth = None
                if front:
                    truth = visibility(ref, j)[0]
                    # Shutter integration remains enabled on the unblocked input.
                    target, _ = other.sensor(j)
                    target = resize(target)
                    maps, _ = geometry(ref, j, rays, masks, i)
                    flow = np.load(flow_path(args.root, code, j), mmap_mode="r")
                results[j + 1] = {}
                for prior in PRIORS:
                    loc = frame_path(args.root, code, prior, j).relative_to(args.root)
                    stats = results[j + 1][prior] = {}
                    stats["support"] = {
                        rule: coverage(args.root / rule / loc.with_suffix(".geometry.npz"), truth)
                        for rule in ("cover", "thin", "line", "motion")
                    }
                    if not front:
                        continue
                    pictures = read_frames(args.root / "motion" / loc)
                    hidden = reconstruct(nets, head, frames, captures[prior], j, flow, pool, pictures, disk)
                    stats["behind"] = layer_scores(hidden, target, {
                        "alpha": truth, "core": truth >= 0.99, "edge": (truth > 0.01) & (truth < 0.99),
                    })
                    stats["exposure"] = layer_scores(
                        {k: pictures[k] for k in (*hidden, "subject", "distant")},
                        label[j], {"subject": maps[1], "far": maps[2]},
                    )
            dump(path, {"kind": row["kind"], "frames": results})
            if front:
                print(code, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "assets", "plan", "root", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    run(p.parse_args())
