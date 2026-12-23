"""RGB-only deployment probe of four learned surfaces, independent of lens commands.

Produce native reconstructions. The unedited baseline and masks are loaded
separately by the evaluator. A single forward pass must serve both lenses.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_order_context import guidance
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import restore
from src.ff_signed_layers import OrderedGaussians
from src.ff_signed_observations import measurements
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import read_heads
from .motion_variants import frame_path
from .order_replay import controls, inputs, save
from .signed_probe import output
from .stats import read


def byte(v):
    return (v[0].permute(1, 2, 0).clamp(0, 1) * 255).round().byte().cpu().numpy()


def fields(state):
    n, s, m, _ = state.alpha[:, 0, 0]
    # Save the two surface mattes, not a hard class label. Middle-surface
    # support under the actor can contribute under an off-center ray.
    z = torch.cat((torch.stack([n, s, m]), state.gaps[0] / 1.6))
    return (z.clamp(0, 1) * 255).round().byte().cpu().numpy()


def image(state, unit, focus, radius, method):
    rgb, _ = output(state, method, unit, (focus, radius), 1.35)
    return byte(rgb)


@torch.inference_mode()
def render(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    start = time.monotonic()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    raft = load_raft()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    cfg = read(args.root / "weights" / args.run / "config.json")
    net = restore(OrderedGaussians(), args.root / "weights" / args.run / args.ckpt)
    root = args.root / "native" / args.name
    with ThreadPoolExecutor(3) as pool:
        for i in args.index:
            code = f"path-{i:02}"
            dest = root / code / "done.json"
            if dest.exists():
                checked = read(dest)
                assert (
                    checked["run"] == args.run
                    and checked["methods"] == args.methods
                    and checked["ckpt"] == args.ckpt
                    and checked.get("context") == (args.context.name if args.context is not None else None)
                    and checked.get("role_only", False) == args.role_only
                )
                continue
            original = args.dev / "dev" / code
            rgb = inputs(original)
            cameras = {p: controls(original, p) for p in args.priors}
            evidence = {}
            if args.context is not None:
                for p in args.priors:
                    with np.load(args.context / code / (p + ".npz")) as z:
                        evidence[p] = torch.as_tensor(z["y"].astype("f"), device="cuda")
            tasks = []
            pin_max = 0
            for j, _, flow in bidirectional_pairs(rgb, *raft):
                for p, c in cameras.items():
                    sensor = measurements(head, rgb, c, j, flow)
                    hint = None
                    if p in evidence:
                        hint = guidance(evidence[p][j : j + 1], sensor.shape[-2:], depth=not args.role_only)
                    state = net(sensor, use_query=not cfg["no_query"], order_hint=hint)
                    payload = dict(field=fields(state))
                    for method in args.methods:
                        pin, _ = output(state, method, disk[:1], (0.0, 0.0), 0.0)
                        err = int(cv2.absdiff(byte(pin), rgb[j]).max())
                        pin_max = max(pin_max, err)
                        if err > 1:
                            raise ValueError(("closed pupil", code, p, j, method, err))
                        pic = image(state, disk, 1.0, c.radius, method)
                        moved = (
                            pic
                            if c.amount[j] == 0
                            else image(state, disk, 1.0 - c.amount[j], c.radius, method)
                        )
                        payload[method + "_hold"] = pic
                        payload[method + "_pull"] = moved - pic
                    path = frame_path(root, code, p, j)
                    if len(tasks) >= 4:
                        tasks.pop(0).result()
                    tasks.append(pool.submit(save, path, payload))
            for job in tasks:
                job.result()
            dump(
                dest,
                dict(
                    run=args.run,
                    context=args.context.name if args.context is not None else None,
                    role_only=args.role_only,
                    methods=args.methods,
                    priors=args.priors,
                    ckpt=args.ckpt,
                    pupil=len(disk),
                    pin_max=pin_max,
                    n=len(rgb),
                    pixels=[1024, 576],
                ),
            )
            print(code, pin_max, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "dev", "archive"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--run", required=True)
    cli.add_argument("--name", required=True)
    cli.add_argument("--ckpt", default="ema.pt")
    cli.add_argument("--context", type=Path)
    cli.add_argument("--role-only", action="store_true")
    cli.add_argument("--priors", nargs="+", choices=["vda", "dpL"], default=["vda", "dpL"])
    cli.add_argument("--methods", nargs="+", default=["adaptive"])
    cli.add_argument("--index", nargs="+", type=int, default=list(range(24)))
    render(cli.parse_args())
