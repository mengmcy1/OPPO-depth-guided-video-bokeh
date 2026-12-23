"""Matched optical readouts from the same learned surface sample set."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_query_inference import restore
from src.ff_signed_layers import OrderedGaussians, optical
from src.ff_video_io import dump

from .motion_variants import PRIORS
from .signed_targets import FRAMES, LENSES
from .signed_train import CORE, known
from .stats import read

BASE_METHODS = (
    "adaptive",
    "push_gated",
    "push",
    "fixed",
    "tangent",
    "aligned",
    "pull",
    "no_query",
    "no_shape",
)
OPTIONS = (*BASE_METHODS, "raw", "flat", "no_mid", "no_front", "no_time")


def infer(net, x, *, no_query=False):
    return net(x, use_query=not no_query)


def output(state, mode, disk, lens, scale):
    focus, radius = lens
    scene = state
    if mode == "raw":
        return display(scene.central()), scene.weights()[[1, 0, 2, 3], :, 0].transpose(0, 1)
    elif mode == "no_shape":
        a = scene.gauss.clone()
        a[:, :, :5] = 0.0
        a[:, :, 5] = -1.0
        scene = scene._replace(gauss=a)
    elif mode in ("flat", "no_mid", "no_front"):
        # Tie depth while preserving the central RGB and the surface order.
        z = scene.disparity.clone()
        if mode in ("flat", "no_mid"):
            z[2] = 0.0
        if mode in ("flat", "no_front"):
            z[0] = 1.0
        scene = scene._replace(disparity=z)
    method = (
        mode
        if mode in ("adaptive", "push_gated", "push", "fixed", "tangent", "aligned", "pull")
        else "adaptive"
    )
    return optical(scene, disk * radius, focus, method=method, prefilter_scale=scale)


def stats(scene, render, w, y):
    _, alpha, actual, truth = known(y)
    e = (render[CORE] - truth[CORE]).square().mean(1, keepdim=True)
    v = (w[CORE] - actual[CORE]).abs().sum(1, keepdim=True) * 0.5
    n, a, m, _ = alpha
    b = (n + m).clamp_max(1.0)
    edge = F.max_pool2d(b, 11, 1, 5) + F.max_pool2d(-b, 11, 1, 5)
    mask = torch.cat(
        [
            torch.ones_like(b),
            edge,
            b,
            n,
            m,
            b * a,
            F.max_pool2d(b, 23, 1, 11),
            a * (1 - b),
            1 - F.max_pool2d((a + b).clamp_max(1), 23, 1, 11),
        ],
        1,
    )[CORE]
    sums = lambda x: x.sum((0, 2, 3), dtype=torch.float64)
    material = (scene.alpha - alpha).abs()[:3].squeeze(2)
    layer = material[CORE].mean((1, 2, 3))
    return torch.cat([sums(mask), sums(mask * e), sums(mask * v), layer * len(y), y.new_tensor([len(y)])])


def summary(a):
    names = ("full", "edge", "post", "front", "middle", "crossing", "band", "actor", "floor")
    n = len(names)
    s = {"n": int(a[-1]), "mae": (a[-4:-1] / a[-1]).tolist()}
    for i, k in enumerate(names):
        s[k] = {
            "mass": float(a[i]),
            "sse": float(a[i + n]),
            "db": float(10 * np.log10(a[i] / max(1e-10, a[i + n]))) if a[i] > 0 else None,
            "wrong_mass": float(a[i + 2 * n] / a[i]) if a[i] > 0 else None,
        }
    return s


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    dest = args.root / "probe" / args.name
    cfg = read(args.root / "weights" / args.run / "config.json")
    if cfg["count"] > args.start:
        raise ValueError("Overlap with training clips")
    net = restore(OrderedGaussians(), args.root / "weights" / args.run / args.ckpt)
    disk = pupil(args.n, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    for i in range(args.start, args.stop):
        path = dest / f"{i:03}.json"
        if path.exists():
            continue
        with np.load(args.root / "labels" / f"{i:03}.npz") as file:
            y = file["labels"]
            settings = file["lens"]
        record = {}
        with np.load(args.root / "features" / f"{i:03}.npz") as f:
            for p in PRIORS:
                xs = f[p]
                entries = []
                for j, frame in enumerate(FRAMES):
                    lens = LENSES[settings[j]]
                    sensor = torch.as_tensor(xs[j], device="cuda")
                    reference = torch.as_tensor(y[j], device="cuda").float() / 255.0
                    state = infer(net, sensor, no_query=cfg["no_query"])
                    vals = {}
                    for method in args.methods:
                        sample = state
                        if method == "no_query":
                            sample = net(sensor, use_query=False)
                        elif method == "no_time":
                            sample = net(sensor, temporal=False)
                        rgb, owner = output(sample, method, disk, lens, args.scale)
                        vals[method] = stats(sample, rgb, owner, reference)
                    entries.append(torch.stack(list(vals.values())))
                record[p] = torch.stack(entries).cpu().tolist()
        dump(
            path,
            dict(
                record=record,
                methods=args.methods,
                run=args.run,
                pupil=args.n,
                filter=args.scale,
                ckpt=args.ckpt,
            ),
        )
        print(i, round(time.monotonic() - start, 1), flush=True)
    regions = {}
    for p in PRIORS:
        clips = []
        for i in range(args.start, args.stop):
            row = read(dest / f"{i:03}.json")
            assert row["methods"] == args.methods and row["run"] == args.run and row["pupil"] == args.n
            assert row["filter"] == args.scale and row["ckpt"] == args.ckpt
            clips.append(np.asarray(row["record"][p]).sum(0))
        regions[p] = {}
        for k, m in enumerate(args.methods):
            a = np.stack([c[k] for c in clips])
            measured = summary(a.sum(0))
            region = [summary(s) for s in a]
            measured["clip_db"] = float(np.mean([x["full"]["db"] for x in region]))
            measured["clip_psnr"] = [x["full"]["db"] for x in region]
            regions[p][m] = measured
            print(
                p,
                m,
                "clip",
                round(measured["clip_db"], 4),
                "edge",
                round(measured["edge"]["db"], 4),
                "post",
                round(measured["post"]["db"], 4),
                flush=True,
            )
    out = dest / "summary.json"
    if not out.exists():
        dump(out, regions)
    else:
        assert read(out) == regions


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--run", required=True)
    cli.add_argument("--name", required=True)
    cli.add_argument("--ckpt", default="ema.pt")
    cli.add_argument("--n", type=int, default=32)
    cli.add_argument("--scale", type=float, default=1.35)
    cli.add_argument("--methods", nargs="+", choices=OPTIONS, default=list(BASE_METHODS))
    cli.add_argument("--start", type=int, default=128)
    cli.add_argument("--stop", type=int, default=144)
    run(cli.parse_args())
