"""Replay the fixed DAVIS comparison, two priors and a lens sweep on the repaired scene.

Use one frozen, automatic RGB track per video. The controls are available to both
renderers. This file never reads the DAVIS annotations or evaluation metrics.
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_edge_repair import SELECTED
from src.ff_gs_scene import LocalGS
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import colors, decode, layers, predict
from src.ff_rack import background_plane, pull_curve
from src.ff_video_io import dump
from src.ff_video_models import dp2_disparity, load_dp2, load_raft
from src.ff_video_priors import focus_curve, quantize

from .cover_eval import prepare_tracked, read_heads
from .davis import EXAMPLES, N, rgb_only, scaled, shared_input
from .edge_control import paired
from .motion_replay import Models
from .motion_variants import PRIORS, read_frames, store_arrays, store_frames
from .stats import read

SNAP = 12
STEPS = 17
SCALES = (0.5, 1.0, 1.5)


def camera(args, code, prior):
    tag, masks, q, focus = shared_input(code, run=args.data / "davis", guard=args.guard)
    if prior == "dpL":
        folder = args.out / "depth" / code
        if read(folder / "info.json")["model"] != "depthpro2-l":
            raise ValueError(code)
        with np.load(folder / "disparity.npz") as data:
            q = data["q"]
        focus = focus_curve(q, masks)
    elif prior != "vda":
        raise ValueError(prior)
    if q.shape != (N, 720, 1280):
        raise ValueError(q.shape)
    return tag, masks, q, focus


@torch.inference_mode()
def depth(args):
    net, transform, info = load_dp2("dpL", dp_root=args.dp_root)
    for name in args.clips:
        folder = args.out / "depth" / name
        if (folder / "info.json").exists():
            camera(args, name, "dpL")
            continue
        start = time.monotonic()
        rgb = scaled(rgb_only(name, source=args.source))
        q = quantize(dp2_disparity(net, transform, rgb))
        store_arrays(folder / "disparity.npz", {"q": q})
        dump(folder / "info.json", dict(clip=name, shape=rgb.shape, **info))
        print("depth", name, q.shape, round(time.monotonic()-start, 2), flush=True)


def to_byte(x):
    return (x.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()


def check(path, rgb, expected, disk, radius):
    scene = LocalGS.load(path)
    for r, ref in [(0., rgb), (radius, expected)]:
        frame = scene.render(disk * r, 1., radius=r)
        np.testing.assert_array_equal(colors(frame.permute(1, 2, 0)), ref)


def render_frame(nets, head, disk, rgb, c, j, flow, pool, offset, root):
    extra = {}

    def record(key, scene, options, bank, x):
        if key == "on":
            if not options:
                return
            # Restore the original two-layer Query before the motion cover was added.
            base = predict(nets.plate, rgb[j][:, :, ::-1].copy(), c.masks[j], c.guide[j],
                           float(c.anchors[j]), c.radius, blocker=nets.near if c.blocker else None)
            default = nets.query(layers(base, radius=c.radius), x, bank)[0]
            extra["query"] = decode(default, 0., disk, "adaptive", True, radius=c.radius)
            return
        extra["alpha"] = to_byte(scene.alpha[0, 0])
        extra["back"] = colors(scene.bg[0].permute(1, 2, 0))
        if scene.blocker is not None:
            extra["near"] = to_byte(scene.blocker[0][3])
        for label, factor in (("pull", 1.), ("strong", 1.5)):
            if offset == 0. and factor == 1.:
                continue
            extra[label] = decode(scene, offset, disk, "adaptive", True, radius=c.radius * factor, **options)
        if j == SNAP:
            path = root / "scene.npz"
            if not path.exists():
                ready = replace(scene, blocker_axes=options.get("near_axes"))
                LocalGS.encode(ready, filtered=True).store(path)

    out = paired(nets, head, disk, rgb, c, j, flow, pool, repairs=(SELECTED,), capture=record)
    arms = dict(off=rgb[j], before=out["on"], after=out[SELECTED],
                query=extra.get("query", out["on"]), pull=extra.get("pull", out[SELECTED]), strong=extra["strong"])
    if j == SNAP:
        check(root / "scene.npz", rgb[j], arms["after"], disk, c.radius)
    return arms, {k: extra[k] for k in ("alpha", "back", "near") if k in extra}


def compare_vda(args, code, j, arms):
    path = Path(code) / f"{j:05}.npz"
    old = read_frames(args.archive / "real-matched" / path)
    with np.load(args.repair / path) as changes:
        for label, other in (("query", old["on"]), ("before", old["recovered"]),
                              ("after", old["recovered"] + changes[SELECTED])):
            np.testing.assert_array_equal(arms[label], other, err_msg=f"{code} {label} {j}")


def publish(root, j, frames, planes):
    path = root / f"{j:05}.npz"
    if path.exists():
        old = read_frames(path)
        for k, v in frames.items():
            np.testing.assert_array_equal(old[k], v)
    else:
        store_frames(path, frames)
    planes_path = root / f"layers-{j:05}.npz"
    if planes_path.exists():
        with np.load(planes_path) as saved:
            for k, v in planes.items():
                np.testing.assert_array_equal(saved[k], v)
    else:
        store_arrays(planes_path, planes)


@torch.inference_mode()
def render(args):
    nets, raft = Models(), load_raft()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    disk = pupil(32, 1., device="cuda", dtype=torch.float32, scheme="split")
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(2) as output:
        for code in args.clips:
            for p in args.priors:
                root = args.out / p / code
                root.mkdir(exist_ok=True, parents=True)
                if (root / "ready.json").exists():
                    continue
                tag, masks, q, focus = camera(args, code, p)
                far = background_plane(q, focus, masks)[0]
                curve, phase = pull_curve(focus, far, 5, 21)
                rgb, c, *_ = prepare_tracked(args.source, code, tag, masks, q, focus)
                start = time.monotonic()
                pending, active = [], []
                for j, _, flow in bidirectional_pairs(rgb, *raft):
                    frames, planes = render_frame(nets, head, disk, rgb, c, j, flow, pool,
                                                  float(focus[j] - curve[j]), root)
                    if p == "vda":
                        compare_vda(args, code, j, frames)
                    active.append("near" in planes)
                    if len(pending) >= 3:
                        pending.pop(0).result()
                    pending.append(output.submit(publish, root, j, frames, planes))
                for future in pending:
                    future.result()
                if len(active) != N:
                    raise ValueError(code)
                meta = dict(clip=code, prior=p, track=tag, frames=N, phase=phase.tolist(),
                            focus=focus.tolist(), far=far, sweep=curve.tolist(), active=active,
                            k=16, radius=c.radius, samples=32, snapshot=SNAP, repair=SELECTED)
                dump(root / "ready.json", meta)
                print("render", code, p, sum(active), round(time.monotonic()-start, 1), flush=True)


@torch.inference_mode()
def lens(args):
    disk = pupil(32, 1., device="cuda", dtype=torch.float32, scheme="split")
    for code in args.clips:
        for p in args.priors:
            root = args.out / p / code
            meta = read(root / "ready.json")
            out = root / ("lens-matched" if args.matched else "lens")
            if (out / "ready.json").exists():
                continue
            start = time.monotonic()
            scene = LocalGS.load(root / "scene.npz")
            gap = meta["focus"][SNAP] - meta["far"]
            ref = read_frames(root / f"{SNAP:05}.npz")
            if gap <= 0:
                raise ValueError("No lens separation")
            radius = meta["radius"]
            if args.matched:
                # Only decrease the stronger arm. This is a snapshot-only GS diagnostic.
                common = matched_gap(args.out, code)
                if gap * radius == common:
                    continue
                radius = common / gap
            for i, phase in enumerate(np.linspace(0, 1, STEPS)):
                for k, level in enumerate(SCALES):
                    r = radius * level
                    image = colors(scene.render(disk*r, float(1-phase*gap), radius=r).permute(1, 2, 0))
                    if not args.matched and i == 0 and level == 1.:
                        np.testing.assert_array_equal(image, ref["after"])
                    if not args.matched and i == 8 and level >= 1.:
                        np.testing.assert_array_equal(image, ref["pull" if level == 1. else "strong"])
                    dest = out / f"{k}-{i:02}.npz"
                    if dest.is_file():
                        with np.load(dest) as saved:
                            np.testing.assert_array_equal(image, saved["rgb"])
                    else:
                        store_arrays(dest, dict(rgb=image))
            params = dict(levels=SCALES, steps=STEPS, gap=gap, layers=2 + int(scene.blocker is not None))
            if args.matched:
                params.update(nominal_radius=meta["radius"], effective_radius=radius, common_px=common)
            dump(out / "ready.json", params)
            print("lens", code, p, round(time.monotonic()-start, 1), flush=True)


def matched_gap(out, code):
    """Predicted subject-to-background CoC distance at frame 13, in output pixels."""
    pair = [read(out / p / code / "ready.json") for p in PRIORS]
    if pair[0]["track"] != pair[1]["track"] or any(r["snapshot"] != SNAP for r in pair):
        raise ValueError("Lens diagnostic requires the same subject and image")
    target = min((r["focus"][SNAP] - r["far"]) * r["radius"] for r in pair)
    if not np.isfinite(target) or target <= 0:
        raise ValueError("Invalid lens target")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("depth", "render", "lens"))
    for opt in ("source", "out", "archive", "data", "repair", "guard", "dp-root"):
        parser.add_argument("--" + opt, type=Path, required=True)
    parser.add_argument("--clips", nargs="+", choices=EXAMPLES, default=EXAMPLES)
    parser.add_argument("--priors", nargs="+", choices=PRIORS, default=PRIORS)
    parser.add_argument("--matched", action="store_true", help="Compare with the smaller predicted lens gap")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args = parser.parse_args()
    if args.matched and args.action != "lens":
        parser.error("--matched applies only to single-frame lens checks")
    {"render": render, "lens": lens, "depth": depth}[args.action](args)
