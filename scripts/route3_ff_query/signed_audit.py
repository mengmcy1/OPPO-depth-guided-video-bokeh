"""Matched center and pupil-ray order audit for one uninterrupted real clip.

Only count a conflicting pair when both surfaces contribute after nearer
objects have attenuated the ray. Diagnostic eligibility is never passed to
the trained predictors. Directly recompute the original and local variants
at fixed camera controls. No saved focus-integrated image supplies depth.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.ff_context_gs import evidence_gate, insert, qualify, unclaimed, validate_depth
from src.ff_gs_scene import LocalGS
from src.ff_order_context import guidance
from src.ff_pupil import prefilter
from src.ff_quadrature import pupil
from src.ff_query_flow import raw_flow, source_indices
from src.ff_query_inference import RADIUS, resize
from src.ff_signed_layers import extend
from src.ff_signed_observations import measurements
from src.ff_surface_video import SurfaceVideo, render_byte
from src.ff_video_io import dump, read_clip, read_controls
from src.ff_video_models import load_raft
from src.ff_video_priors import lens_profile

from .cover_eval import read_heads
from .motion_replay import Models
from .stats import read
from .step_real import original


def parts(scene):
    return [
        (key, getattr(scene, key))
        for key in ("blocker", "front", "middle", "rear")
        if getattr(scene, key) is not None
    ]


def order_numbers(weights, z):
    # Arrays are layer x ray x height x width.
    any_bad = torch.zeros_like(weights[0], dtype=torch.bool)
    amount = torch.zeros_like(weights[0])
    by = {}
    for i in range(len(weights) - 1):
        for k in range(i + 1, len(weights)):
            wrong = z[i] + 0.01 < z[k]
            m = torch.minimum(weights[k], weights[i])
            affected = wrong & (m > 0.01)
            any_bad |= affected
            amount += wrong * m
            by[f"{i}-{k}"] = int(affected.sum())
    return dict(
        samples=any_bad.numel(), count=int(any_bad.sum()), overlap=float(amount.sum()), pairs=by
    ), any_bad


def values(scene):
    a = []
    z = []
    for name, part in parts(scene):
        a.append(part.texture[3] if name != "rear" else torch.ones_like(part.disparity))
        z.append(part.disparity)
    a = torch.stack(a)[:, None]
    t = torch.cat([torch.ones_like(a[:1]), 1.0 - a[:-1]], 0).cumprod(0)
    return order_numbers(a * t, torch.stack(z)[:, None])


def off_axis(scene, disk, focus, radius):
    # Use exactly the deployed prefiltered coverage. The scalar depth moment
    # is a first-moment proxy for each projected surface, not ray-traced GT.
    view = []
    for name, part in parts(scene):
        a = part.texture[3] if name != "rear" else torch.ones_like(part.disparity)
        d = part.disparity
        r = radius * (d + (1.0 - focus) - 1.0)
        opacity = prefilter(a[..., None], r, len(disk), 1.35)[..., 0]
        view.append(replace(part, texture=torch.stack([opacity * d, opacity])))
    results = []
    for points in (disk * radius).split(8):
        t = 1.0
        w = []
        depth = []
        for layer in view:
            v = layer.rays(points, points.new_full((len(points),), float(focus)))
            a = v[:, 1].clamp(0.0, 1.0)
            depth.append(v[:, 0] / a.clamp_min(1.0e-6))
            w.append(a * t)
            t = t * (1.0 - a)
        data, _ = order_numbers(torch.stack(w), torch.stack(depth))
        results.append(data)
    return {k: sum(sample[k] for sample in results) for k in ("samples", "count", "overlap")}


def conditioned(mixed, cue, g):
    # Diagnostic only. The old backing can contain an untracked closer
    # surface. Use reliable *farther* neighbors in an inserted interval.
    d = mixed.disparity.clone()
    a = mixed.alpha
    behind = d[3]
    reliable = (1 - a[0]) * (1 - a[1]) * (1 - a[2]) * (1 - g) * (behind < 1)
    fill = extend(behind, reliable.square(), torch.zeros_like(g), 55).clamp_max(1.0)
    conflict = (g > 0) & (behind > 1.0)
    farther = torch.where(conflict, fill, behind)
    d[3] = farther
    d[2] = torch.where(conflict, 1.0 - (1.0 - farther) * (1.0 - cue.disparity[2]), d[2])
    return mixed._replace(disparity=d)


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    home = args.root / "public"
    src = home / "libby-dpL"
    old = read(src / "run.json")
    image, _, _, _ = read_clip(args.source, None)
    q, m = read_controls(src / "controls.npz", image.shape[:3])
    profile, anchor, _ = lens_profile(q, m)
    mask = np.stack(
        [cv2.resize(x.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0 for x in m]
    )
    c = SimpleNamespace(
        q=np.stack([resize(x) for x in q]).astype("f") / 255.0,
        masks=mask,
        z=np.stack([resize(x) for x in q]),
        guide=np.stack([resize(x.astype("f") / 255.0) for x in profile]),
        anchors=anchor,
        blocker=old["occluder"],
        scale=RADIUS,
        radius=RADIUS,
    )
    vol = SurfaceVideo(args.weights, image, q, m, local=True, guard="none")
    raw = np.stack([resize(x) for x in image])
    raft = load_raft()
    models = Models()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    root = args.root / args.output
    root.mkdir(exist_ok=False)
    items = []
    with ThreadPoolExecutor(4) as pool:
        for j in (26, 23, 24, 25, 27, 29, 30, 31):
            if j in old["depth_steps"]["active_zero_based"]:
                raise ValueError("Unaccounted patch")
            ids = source_indices(j, len(image))
            flow = raw_flow(*raft, raw[j], raw[ids], pairs=1).cpu().numpy()
            base = original(raw, c, j, flow, models, head, pool)
            previous = LocalGS.encode(base, filtered=True)
            signed = vol.context[j : j + 1].float().cuda()
            new = vol.net(
                measurements(head, raw, c, j, flow), order_hint=guidance(signed, raw.shape[1:3], depth=False)
            )
            gate = qualify(evidence_gate(signed, raw.shape[1:3]), new)
            scenes = {"base": previous}
            free = unclaimed(validate_depth(gate, c.guide[j]), base)
            for key, g in (("all", gate), ("vacant", free)):
                if g is None:
                    scenes[key] = scenes[key + "_back"] = previous
                else:
                    m1 = insert(base, new, g)
                    scenes[key] = LocalGS.ordered(m1, original=base, gate=g)
                    scenes[key + "_back"] = LocalGS.ordered(conditioned(m1, new, g), original=base, gate=g)
            result = {}
            for key, s in scenes.items():
                stats, bad = values(s)
                pin = render_byte(s, disk[:1], 1.0, 0.0)
                assert int(cv2.absdiff(pin, raw[j]).max()) <= 1
                im = render_byte(s, disk, 1.0, RADIUS)
                if key in ("base", "all"):
                    archive = (
                        home / ("libby-old" if key == "base" else "libby-follow") / f"take-00/{j:05}.png"
                    )
                    err = cv2.absdiff(cv2.imread(str(archive))[:, :, ::-1], im)
                    stats.update(replay_max=int(err.max()), replay_mae=float(err.mean()))
                    if err.max() > 1 or err.mean() > 0.001:
                        raise ValueError((key, j, stats))
                cv2.imwrite(str(root / f"{j + 1:02}-{key}.png"), im[:, :, ::-1])
                cv2.imwrite(str(root / f"{j + 1:02}-{key}-bad.png"), bad[0].byte().cpu().numpy() * 255)
                result[key] = dict(
                    center=stats, hold=off_axis(s, disk, 1.0, RADIUS), far=off_axis(s, disk, 0.0, RADIUS)
                )
            dump(root / f"{j + 1:02}.json", result)
            items.append(result)
            print(
                j + 1,
                {k: (v["center"]["count"], v["hold"]["count"]) for k, v in result.items()},
                round(time.monotonic() - start, 2),
                flush=True,
            )
    summary = {
        key: {
            mode: {k: sum(z[key][mode][k] for z in items) for k in ("count", "samples", "overlap")}
            for mode in ("center", "hold", "far")
        }
        for key in items[0]
    }
    dump(root / "summary.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", default="order_check")
    for name in ("source", "root", "weights", "archive"):
        cli.add_argument("--" + name, type=Path, required=True)
    run(cli.parse_args())
