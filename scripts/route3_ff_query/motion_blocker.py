"""Reference-only occluder diagnosis on the front subset of the motion development set.

Replace the activation decision, the shutter-averaged foreground opacity, and
the foreground disparity separately. No reference texture is supplied to the
network. Changing opacity necessarily recomputes the surfaces behind it.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_motion.scene import manifest

from src.ff_disparity import RADIUS as STRENGTH
from src.ff_quadrature import pupil
from src.ff_query_inference import RADIUS, layers, predict
from src.ff_query_observations import sensor_channels
from src.ff_rack_near import block
from src.ff_video_io import dump

from .more import Reference
from .motion_identity import visibility
from .motion_replay import TIMES, Capture, Models, flow_path, images, observations
from .motion_variants import PRIORS, frame_path, read_frames, render_batch, store_frames


def estimates(nets, rgb, c, j):
    strength = 0.8 * STRENGTH
    anchor = float(c.anchors[j])
    scene = predict(nets.plate, rgb[:, :, ::-1].copy(), c.masks[j], c.guide[j], anchor, strength)
    raw = torch.as_tensor(np.ascontiguousarray(rgb), device="cuda").float().permute(2, 0, 1)[None] / 255
    track = torch.as_tensor(c.masks[j], device="cuda").float()[None, None]
    signed = strength * (torch.as_tensor(c.guide[j], device="cuda")[None, None] - anchor)
    pred = nets.near(raw, track, signed)
    x = np.concatenate(sensor_channels(rgb, c.masks[j], c.z[j]), axis=2)
    return scene, pred, torch.as_tensor(x, device="cuda").permute(2, 0, 1)[None]


def with_depth(proposal, depth):
    emission, d = proposal.blocker
    return replace(proposal, blocker=(emission, torch.full_like(d, depth)))


def probes(nets, rgb, c, j, bank, coverage, depth):
    scene, pred, x = estimates(nets, rgb, c, j)
    reference = torch.as_tensor(coverage, device="cuda")[None, None]
    active = layers(block(scene, pred.opacity, pred.radius, inferred=pred.sharp))
    plain = layers(scene)
    baseline = active if c.blocker else plain
    # Closest-surface geometry affects rendering but is not an input depth
    # for the backing query. Hold every colour constant in this intervention.
    forced = nets.query(active, x, bank)[0]
    none = nets.query(plain, x, bank)[0]
    fixed = layers(block(scene, reference, pred.radius, inferred=pred.sharp))
    alpha = nets.query(fixed, x, bank)[0]
    arms = [
        ("off", baseline), ("on", forced if c.blocker else none), ("removed", none),
        ("forced", forced), ("lead", with_depth(forced, depth)), ("cover", alpha),
        ("both", with_depth(alpha, depth)), ("both_off", with_depth(fixed, depth)),
    ]
    a = pred.opacity
    area = (reference > 0.5)
    found = (a > 0.5)
    radius = RADIUS * (depth - 1)
    info = {
        "enabled": bool(c.blocker), "reference_area": int(area.sum()), "estimated_area": int(found.sum()),
        "intersection": int((area & found).sum()), "soft_area": float(reference.sum()),
        "predicted_mass_on_object": float((reference * a).sum()),
        "true_lead_px": float(radius),
        "median_lead_at_object_px": float(pred.radius[area].median()) if area.any() else None,
    }
    return arms, info


@torch.inference_mode()
def run(args):
    cases = [r for r in json.loads(args.plan.read_text()) if r["kind"] == "front"]
    library = manifest(args.assets / "data/processed/route3-v2data-2026-11-20/A/manifest.json")
    nets = Models()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for row in cases:
            code = row["code"]
            audit = args.out / code / "audit.json"
            if audit.exists():
                continue
            ref = Reference(row, root=args.assets, library=library)
            assert ref.d[0] > ref.d[1] == 1
            opacity = {j: visibility(ref, j)[0] for j in TIMES}
            root = args.data / "more" / code
            rgb = images(root, TIMES)
            stats = {}
            for prior in PRIORS:
                c = Capture(root, prior)
                stats[prior] = {}
                for j in TIMES:
                    path = frame_path(args.out, code, prior, j)
                    flow = np.load(flow_path(args.flows, code, j), mmap_mode="r")
                    bank, _ = observations(rgb, c.q, c.masks, j, flow, pool)
                    arms, stats[prior][j + 1] = probes(nets, rgb[j], c, j, bank, opacity[j], ref.d[0])
                    batch = render_batch(arms, rgb[j], float(c.amount[j]), disk, close=True)
                    other = read_frames(frame_path(args.baseline, code, prior, j))
                    for which in ("off", "on"):
                        diff = np.abs(other[which].astype("i") - batch[which])
                        stats[prior][j + 1][which + "_mae255"] = float(diff.mean())
                        if diff.mean() > 0.01:
                            raise ValueError((code, j, prior, which, diff.mean()))
                    if not path.exists():
                        store_frames(path, batch)
            dump(audit, stats)
            print(code, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "assets", "plan", "flows", "baseline", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    run(p.parse_args())
