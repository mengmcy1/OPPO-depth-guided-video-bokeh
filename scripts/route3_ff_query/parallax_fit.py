"""Correct the two layers of a 3D scene from its neighbouring frames, and score the wide aperture.

--camera true uses the poses of the scene and gives the ceiling. --camera flow uses
optical flow and the predicted depth only, frame by frame. --camera joint solves one
camera path for all frames on flow and colours, and leaves a scene alone where the
solutions from different evidence disagree by more than --trust. The aperture truth never enters the fit.
Every arm names the parts it may change, near the silhouette only except for "whole",
which corrects the depth of the entire picture. Reads the cache of contour_data.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from route3_ff_optics import data as optics
from route3_ff_optics import train

from src.ff_background_store import agreement, pixels
from src.ff_joint_motion import disagreement, solve_path
from src.ff_parallax import fit, offset, rectify, register, solve_view
from src.ff_quadrature import pupil
from src.ff_query_flow import raw_flow
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .contour_audit import score, sharp, show, summary
from .contour_data import layers

ARMS = {"all": ("front", "back", "alpha", "colour"), "depth": ("front", "back"), "whole": ("front", "back"), "front": ("front",), "no_depth": ("alpha", "colour")}
LABEL = 12.698  # label disparity times depth in metres, constant over the dataset
CENTRE = 30


def srgb(x):
    x = np.clip(x.astype("f"), 0, 1)
    return np.where(x < 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-8) ** (1 / 2.4) - 0.055)


def picture(unit, j):
    return srgb(np.load(unit / f"observations/f{j:03d}.npz")["rgb_linear"])


def gauge(r):
    """Inverse depth = a + b d, from the labels. Only used for the ceiling and to judge the estimate."""
    y = np.array(train.Data(r["name"]).y).astype("f8")
    front, back = r["front"][0, 0].double().numpy(), r["back"][0, 0].double().numpy()
    solid = (y[..., 0] > 0.98) & (y[..., 1] > 0) & np.isfinite(y[..., 1]) & r["front_ok"][0, 0].numpy()
    behind = r["back_ok"][0, 0].numpy()
    x = np.concatenate([front[solid], back[behind]])
    a, b = np.linalg.lstsq(np.stack([np.ones_like(x), x], 1), np.concatenate([y[..., 1][solid], y[..., 2][behind]]) / LABEL, rcond=None)[0]
    return a, b


def true_views(r, unit, centre):
    a, b = gauge(r)
    with np.load(unit / "labels/scene-geometry.npz") as z:
        cameras, k = np.linalg.inv(z["camera_c2w_opencv"]), z["intrinsics"]
    half = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])
    out = []
    for j in range(1, len(cameras) + 1):
        if j == CENTRE:
            continue
        m = cameras[j - 1] @ np.linalg.inv(cameras[CENTRE - 1])
        plane = np.linalg.inv(half) @ k @ (m[:3, :3] + np.outer(m[:3, 3], [0, 0, 1]) * a) @ np.linalg.inv(k) @ half
        direction = np.linalg.inv(half) @ (k @ m[:3, 3] * b)
        out.append((j, plane, offset(plane, direction, centre)))
    return out


def flow_views(unit, scene, distance, raft, centre, *, step=2):
    to = lambda im: torch.as_tensor(im, device="cuda").permute(2, 0, 1).float()
    byte = lambda im: np.rint(255 * im).astype("u1")
    here = picture(unit, CENTRE)
    uv, seen = pixels(*here.shape[:2], "cuda"), torch.where(scene.alpha > 0.5, scene.d[:, :1], scene.d[:, 1:])[0, 0]
    away, out = (distance.abs() > 3)[0, 0].double(), []
    for j in range(step, 61, step):
        if j == CENTRE:
            continue
        there = picture(unit, j)
        forward, backward = raw_flow(*raft, byte(here), byte(there)[None], pairs=1)[0].double()
        found = solve_view(seen, forward, agreement(to(here), to(there), forward, backward, uv) * away, uv, distance[0, 0] > 0)
        if found and found[2] < 1:
            out.append((j, found[0], offset(*found[:2], centre)))
    return out


def joint_views(unit, scene, distance, raft, centre, *, step=2):
    """One camera path. Returns the views and the path, or none."""
    to = lambda im: torch.as_tensor(im, device="cuda").permute(2, 0, 1).float()
    byte = lambda im: np.rint(255 * im).astype("u1")
    here = picture(unit, CENTRE)
    uv, seen = pixels(*here.shape[:2], "cuda"), torch.where(scene.alpha > 0.5, scene.d[:, :1], scene.d[:, 1:])[0, 0]
    pictures = {j: picture(unit, j) for j in range(step, 61, step) if j != CENTRE}
    flows, weights = {}, {}
    for j, there in pictures.items():
        forward, backward = raw_flow(*raft, byte(here), byte(there)[None], pairs=1)[0].double()
        flows[j], weights[j] = forward, agreement(to(here), to(there), forward, backward, uv)
    path = solve_path(seen, flows, weights, distance[0, 0], centre_frame=CENTRE, picture=to(here), pictures={j: to(v) for j, v in pictures.items()})
    if path is None:
        return [], None
    plane, direction = path.plane.cpu().numpy(), path.direction.cpu().numpy()
    return [(j, plane[i], offset(plane[i], direction[i], centre)) for i, j in enumerate(path.frames)], path


def choose(views, radius, *, low=0.15, high=1.2, count=10):
    """Frames whose pupil position lies within the lens, spread over the distances."""
    views = sorted((v for v in views if low * radius < np.linalg.norm(v[2]) < high * radius), key=lambda v: np.linalg.norm(v[2]))
    return views if len(views) <= count else [views[i] for i in np.linspace(0, len(views) - 1, count).round().astype(int)]


def main(args):
    optics.SPLIT, optics.DATA, train.OUT = args.split, args.data, args.batch
    names = (json.loads(args.names.read_text()) if args.names else json.loads(args.split.read_text())["validation"])[args.start :: args.step]
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    args.select = args.select or args.camera
    args.every = args.every or (1 if args.camera == args.select == "true" else 2)
    aligned = args.camera == "flow" if args.register is None else args.register
    raft = load_raft() if args.camera != "true" or args.select == "flow" else None
    table, held, motion = {}, {}, {}
    for name in names:
        start = time.monotonic()
        r = torch.load(args.cache / f"{name}.pt", map_location="cpu", weights_only=False)
        scene, distance, unit = layers(r), r["dist"].cuda().float(), args.data / "units/training" / name
        centre = (distance[0, 0].abs() < 4).nonzero().double().mean(0).cpu().numpy()[::-1]
        radius = float(r["command"][0, 1])
        exact = [v for v in true_views(r, unit, centre) if v[0] % args.every == 0]
        truth = {v[0]: v[2] for v in exact}
        with torch.no_grad():
            path = None
            if args.camera == "joint":
                guess, path = joint_views(unit, scene, distance, raft, centre, step=args.every)
            else:
                guess = flow_views(unit, scene, distance, raft, centre, step=args.every) if raft else []
        # Which frames are used and which motion they get are separate questions.
        motions = {v[0]: v for v in (exact if args.camera == "true" else guess)}
        chosen = [motions[v[0]] for v in choose(exact if args.select == "true" else guess, radius) if v[0] in motions]
        chosen = [(j, h, p * args.scale) for j, h, p in chosen]
        doubt = disagreement(path, [v[0] for v in chosen], lambda h, c: offset(h, c, centre)) if path else None
        views = [(*rectify(torch.as_tensor(picture(unit, j), device="cuda").permute(2, 0, 1).float(), h), torch.as_tensor(p, device="cuda", dtype=torch.float32)) for j, h, p in chosen]
        arms, held[name] = {"now": scene}, {}
        if len(views) >= 4:
            if aligned:
                torch.manual_seed(args.seed)
                views = register(scene, views, (distance.abs() <= 40).float()[0, 0])
            for arm in args.arms:
                arms[arm], *held[name][arm] = fit(scene, views, distance, ARMS[arm], seed=args.seed, whole=arm == "whole")
        ratio = [float(v[2].cpu().numpy() @ truth[c[0]] / (truth[c[0]] @ truth[c[0]])) for v, c in zip(views, chosen)]
        across = [float(abs(np.cross(v[2].cpu().numpy(), truth[c[0]])) / (truth[c[0]] @ truth[c[0]])) for v, c in zip(views, chosen)]
        reach = [float(np.linalg.norm(truth[c[0]]) / radius) for c in chosen]
        motion[name] = dict(doubt=doubt, across=float(np.median(across)) if across else None, true_reach=reach, frames=[c[0] for c in chosen], radius=radius, ratio=float(np.median(ratio)) if ratio else None)
        with torch.inference_mode():
            table[name], frames = score(r, arms, disk)
        if args.frames:
            args.frames.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.frames / f"{name}.npz", **frames, **{f"{k}-truth": r["target"][i].permute(1, 2, 0).numpy() for k, i in (("near", 0), ("far", 2))})
        print(name[9:12], len(views), "frames, offset over truth", motion[name]["ratio"], "doubt", doubt, round(time.monotonic() - start, 1), flush=True)
    dump(args.out, dict(scenes=table, held_out=held, motion=motion, camera=args.camera, select=args.select, cache=str(args.cache.parent.parent.name), register=aligned, scale=args.scale, every=args.every, seed=args.seed))


def report(args):
    """Merge the parts. With --gate an arm counts only where the frames left out agree better by that share."""
    parts = [json.loads(p.read_text()) for p in args.report]
    table = {k: v for p in parts for k, v in p["scenes"].items()}
    held = {k: v for p in parts for k, v in p["held_out"].items()}
    if args.trust:
        doubt = {k: v["doubt"] for p in parts for k, v in p["motion"].items()}
        table = {k: arms if doubt[k] is not None and doubt[k] <= args.trust else {a: arms["now"] for a in arms} for k, arms in table.items()}
    if args.gate:
        table = {k: {a: v if a == "now" or 1 - held[k][a][1] / held[k][a][0] >= args.gate else arms["now"] for a, v in arms.items()} for k, arms in table.items()}
    result = summary(table, other=sharp(args.sharp) if args.sharp else None)
    show(result, ("near_full", "near_edge", "far_full", "far_edge", "far_recoverable"))
    db = lambda v: -10 * np.log10(v[1] / v[0])
    for zone in ("far_edge", "far_recoverable"):
        for arm in sorted({a for v in table.values() for a in v} - {"now"}):
            change = {k[9:12]: db(v.get(arm, v["now"])[zone]) - db(v["now"][zone]) for k, v in table.items()}
            x = np.array(list(change.values()))
            print(zone, arm, "scene mean %+.2f median %+.2f changed %d, worst" % (x.mean(), np.median(x), (x != 0).sum()), " ".join("%s %+.2f" % v for v in sorted(change.items(), key=lambda v: v[1])[:4]))
    if args.out:
        dump(args.out, dict(summary=result, gate=args.gate, trust=args.trust, camera=parts[0]["camera"]))


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "split", "data", "batch", "out", "frames", "sharp"):
        c.add_argument("--" + k, type=Path)
    c.add_argument("--camera", choices=("true", "flow", "joint"), default="flow")
    c.add_argument("--select", choices=("true", "flow"), help="Motion that decides which frames are used (default: --camera)")
    c.add_argument("--register", action=argparse.BooleanOptionalAction, help="Refine the motion by rendering (default: with --camera flow)")
    c.add_argument("--scale", type=float, default=1.0, help="Multiply every parallax, to test whether the self-check notices")
    c.add_argument("--every", type=int, help="Use frames divisible by this (default: 1 with true motion, 2 with flow). Set it to compare conditions on one pool")
    c.add_argument("--arms", nargs="+", choices=list(ARMS), default=["all", "no_depth", "depth"])
    c.add_argument("--names", type=Path, help="List of scenes to use instead of the validation part")
    c.add_argument("--start", type=int, default=0)
    c.add_argument("--step", type=int, default=1)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--report", type=Path, nargs="+", help="Summarise finished parts instead")
    c.add_argument("--gate", type=float, default=0.0)
    c.add_argument("--trust", type=float, default=0.0, help="Leave a scene alone when solutions from different evidence differ by more than this share")
    options = c.parse_args()
    report(options) if options.report else main(options)
