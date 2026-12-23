"""Frozen real-video comparison of untracked depth steps. Never reads labels or ATB."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.ff_defocus import smooth
from src.ff_depth_step import StepHead, StepVerifier, features
from src.ff_edge_repair import SELECTED, repair_scene
from src.ff_occluder_query import recover
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import colors, restore
from src.ff_step_layers import (
    combine,
    footprint,
    integrate,
    observed_background,
    propose,
)
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import prepare_tracked, read_heads
from .davis import EXAMPLES
from .edge_control import estimate
from .edge_real import camera
from .motion_replay import Models
from .motion_variants import PRIORS, read_frames, store_arrays
from .stats import read


def inputs(args, key, prior):
    source = SimpleNamespace(data=args.data, guard=args.guard, out=args.real)
    return prepare_tracked(args.source, key, *camera(source, key, prior))[:2]


def unpack_inputs(rgb, c, j):
    x = torch.as_tensor(rgb[j], device="cuda").permute(2, 0, 1)[None].float() / 255
    d = (torch.as_tensor(c.guide[j], device="cuda") - float(c.anchors[j]))[None, None] * c.radius
    mask = torch.as_tensor(c.masks[j], device="cuda")[None, None]
    return x, d, mask


def original(rgb, c, j, flow, nets, cover, pool, *, selected=None, motion=None):
    base, x, bank, views, options = estimate(nets, cover, rgb, c, j, flow, pool,
                                             selected=selected, motion=motion)
    state = nets.query(base, x, bank)[0]
    state = repair_scene(base, state, c.masks, c.guide[j], c.anchors[j], c.scale, j, SELECTED, x=x, bank=bank)
    if views:
        state = replace(recover(state, *views), blocker_axes=options["near_axes"])
    return state


def byte(im):
    return colors(im.permute(1, 2, 0))


def witness(prop, rgb, c, j, ids, flow):
    frames = torch.as_tensor(rgb[ids], device="cuda").float().permute(0, 3, 1, 2) / 255
    guides = torch.as_tensor(c.guide[ids], device="cuda")[:, None]
    masks = torch.as_tensor(c.masks[ids], device="cuda")[:, None]
    forward, reverse = torch.as_tensor(np.stack(flow), device="cuda").permute(1, 0, 4, 2, 3)
    return observed_background(prop, frames, guides, masks, forward, reverse, float(c.anchors[j]), c.radius)


def quantize(x):
    return (x[0, 0].clamp(0.0, 1.0) * 255).round().byte().cpu().numpy()


def process(rgb, c, j, ids, flow, nets, cover, pool, heads, unit, prior, code, args):
    state = original(rgb, c, j, flow, nets, cover, pool)
    active = bool(state.blocker is not None)
    root = args.real / prior / code
    current = read_frames(root / f"{j:05}.npz")
    raw = rgb[j]
    baseline = integrate(state, c.radius, 0.0, unit)
    ref = byte(baseline)
    np.testing.assert_array_equal(ref, current["after"])
    np.testing.assert_array_equal(byte(integrate(state, 0.0, 0.0, unit[:1])), raw)
    x, d, m = unpack_inputs(rgb, c, j)
    # Protect the existing occluder and all already allocated front surfaces.
    excluded = m | (state.alpha > 0.01)
    if active:
        excluded = excluded | (state.blocker[0][None, 3:4] > 0.01)
    prop = propose(x, d, excluded, c.radius, heads["oriented"], verifier=heads.get("verify"))
    result = {}
    blank = np.zeros_like(raw)
    controls = {
        k: np.zeros_like(raw[:, :, 0])
        for k in ("area", "alpha", "depth", "edge", "pair", "donor", "accepted")
    }
    methods = ("hard", "color", "net", "time", "gated", "matte", "replica")
    if args.short:
        methods = ("net", "time", "gated")
    if args.footprint:
        methods = ("net", "sensor", "sensor_time")
    if args.verify:
        methods = ("net", "checked", "hidden")
    if prop is None:
        for name in methods:
            result[name] = blank
        np.testing.assert_array_equal(byte(integrate(state, 0.0, 0.0, unit[:1])), raw)
        return result, controls
    donor, reliability = witness(prop, rgb, c, j, ids, flow)
    if not (args.short or args.verify or args.footprint):
        cues = features(x, d)
        for tag in ("matte", "replica"):
            a = heads[tag](cues)[0].sigmoid()
            hard = prop.mattes["hard"]
            prop.mattes[tag] = torch.lerp(hard, a, smooth((6.0 - prop.distance) / 3.0))
    controls.update(
        area=quantize(prop.support),
        edge=quantize(prop.edge.float()),
        alpha=quantize(prop.mattes["net"] * prop.support),
        depth=quantize(prop.mattes["hard"] * prop.support),
        donor=quantize(reliability * prop.support * prop.mattes["net"]),
        accepted=quantize(prop.learned * prop.support),
        pair=quantize(prop.evidence),
    )
    net = None
    for name in methods:
        if name in ("gated", "checked"):
            assert net is not None, "The ungated rendering must precede the confidence ablations"
            result[name] = byte(combine(baseline, net, prop.support * prop.learned)) - ref
            continue
        is_time = name in ("time", "sensor_time", "hidden")
        aa = name.startswith("sensor")
        plate = donor if is_time else None
        if name == "hidden":
            # Use cross-frame color only well inside the hidden support.
            alpha = prop.mattes["net"]
            visibility = smooth((alpha - 0.85) / 0.13) * smooth((prop.distance - 1.0) / 2.0)
            plate = torch.lerp(prop.plate, donor, visibility)
        pair = prop.surfaces("net" if is_time or aa else name, plate)
        pin = byte(integrate(footprint(pair, 0.0) if aa else pair, 0.0, 0.0, unit[:1]))
        np.testing.assert_array_equal(pin, raw)
        if aa:
            pair = footprint(pair, c.radius)
        split = integrate(pair, c.radius, 0.0, unit)
        if name == "net":
            net = split
        image = byte(combine(baseline, split, prop.support))
        assert not (image[m[0, 0].cpu().numpy()] != ref[m[0, 0].cpu().numpy()]).any()
        result[name] = image - ref
    return result, controls


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    nets = Models()
    cover = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    heads = {
        key: restore(StepHead(), args.heads / path / "head.pt")
        for key, path in [("oriented", "oriented"), ("matte", "matte"), ("replica", "oriented2")]
    }
    if args.verify:
        heads["verify"] = restore(StepVerifier(), args.heads / "verify/head.pt")
    unit = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    raft = load_raft()
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(2) as saver:
        for code in args.clips:
            for p in args.priors:
                out = args.out / p / code
                if (out / "ready.json").exists():
                    if (
                        read(out / "ready.json")["short"] != args.short
                        or read(out / "ready.json").get("footprint", False) != args.footprint
                        or read(out / "ready.json").get("verify", False) != args.verify
                    ):
                        raise ValueError("Different existing output")
                    continue
                rgb, c = inputs(args, code, p)
                jobs = []
                for j, ids, flow in bidirectional_pairs(rgb, *raft):
                    dest = out / f"{j:05}.npz"
                    if dest.exists():
                        with np.load(dest) as f:
                            if (
                                ("matte" in f) != (not args.short and not args.footprint and not args.verify)
                                or ("checked" in f) != args.verify
                                or ("sensor" in f) != args.footprint
                            ):
                                raise ValueError("Inconsistent prior experiment")
                        continue
                    result, ctrl = process(
                        rgb, c, j, ids, flow, nets, cover, pool, heads, unit, p, code, args
                    )
                    if len(jobs) >= 3:
                        jobs.pop(0).result()
                    jobs.append(saver.submit(store_arrays, dest, {**result, **ctrl}))
                    if j % 5 == 4:
                        print(
                            p,
                            code,
                            j + 1,
                            "time",
                            round(time.monotonic() - start, 1),
                            "support",
                            round(float(ctrl["area"].mean() / 255), 5),
                            flush=True,
                        )
                for job in jobs:
                    job.result()
                if len(list(out.glob("?????.npz"))) != 25:
                    raise ValueError("Incomplete replay")
                dump(
                    out / "ready.json",
                    dict(
                        code=code,
                        prior=p,
                        frames=len(rgb),
                        short=args.short,
                        samples=len(unit),
                        footprint=args.footprint,
                        verify=args.verify,
                    ),
                )
    print("peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "archive", "real", "source", "guard", "heads", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--clips", nargs="+", choices=EXAMPLES, default=EXAMPLES)
    parser.add_argument("--priors", nargs="+", choices=PRIORS, default=PRIORS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--short", action="store_true")
    group.add_argument("--footprint", action="store_true")
    group.add_argument("--verify", action="store_true")
    run(parser.parse_args())
