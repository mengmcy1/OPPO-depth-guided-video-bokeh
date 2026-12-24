"""Held-out B scenes with a correct subject and deployment-like focus. Labels only score."""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import cv2
import torch

from src.ff_exposure_query import ExposureQuery
from src.ff_quadrature import pupil
from src.ff_query_inference import RADIUS, restore
from src.ff_relief import ReliefNet, apply, measured
from src.ff_shutter import ShutterPlate
from src.ff_video_io import dump

from . import data as queries
from . import pupil_eval
from .angular_eval import inspect
from .assets import PORTABLE
from .relief_data import Masks, extended, load
from .static_width import parser, ray_ground, setup


def to_labels(scene, s):
    """Undo the gauge: label units place the near command at 1 and the far one at 0."""
    f = s.command[2, 0]
    gap = 1 / (s.command[0, 0] - f)
    return replace(scene, d=((scene.d - f) * gap).clamp(-6, 9))


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    _, names = setup(args)
    queries.DEST = args.banks
    masks = Masks(args.masks)
    member = Masks(args.member) if args.member else masks
    plate = restore(ShutterPlate(), args.portable / "plate.pt")
    query = restore(ExposureQuery(), args.query)
    nets = {r: restore(ReliefNet(), args.out / f"relief/{r}/ema.pt") for r in args.runs}
    unit = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    where = args.out / "eval" / args.study
    t0 = time.monotonic()
    for k in names[args.start : args.stop]:
        s = load(k, masks, plate, query, member)
        batch = list(s.item.crop())
        batch[0] = s.x
        target, _ = extended(s)
        v, inside, _ = measured(s.signed, s.dist, RADIUS)
        heights = {"flat": torch.zeros_like(target), "measured": v * inside, "truth": target} if args.anchors else {"flat": torch.zeros_like(target)}
        gates = {}
        for r, net in nets.items():
            heights[r], gate = net(s.base, s.rgb, s.signed, s.dist, RADIUS, s.scale)
            gates[r] = float(gate[s.solid].mean())
        scenes = {}
        for n, h in heights.items():
            g = to_labels(apply(s.base, h), s)
            scenes[n] = (g, "adaptive")
            if n in args.tent:
                scenes[n + "_tent"] = (g, "push_gated")
        disk = pupil_eval.labels(k, "cuda")[0]
        inspect(args, where, k, 1217, tuple(batch), s.item, scenes, unit, disk, ray_ground(args, s.item, disk, k), True)
        w = s.solid
        error = {n: float(((h - s.height)[w].square().mean().sqrt() * s.span)) for n, h in heights.items()}
        dump(where / "geometry" / (k + ".json"), dict(rms_px=error, gate=gates, span=s.span, iou=member.info["rows"][k]["iou"], category=s.item.meta["category"]))
        print(k, {n: round(e, 3) for n, e in error.items()}, round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    c = parser()
    c.add_argument("--portable", type=Path, default=PORTABLE)
    c.add_argument("--query", type=Path, required=True)
    c.add_argument("--masks", type=Path, required=True)
    c.add_argument("--member", type=Path, help="Masks for front membership only. Focus and gauge stay with --masks")
    c.add_argument("--runs", nargs="*", default=[])
    c.add_argument("--tent", nargs="*", default=[])
    c.add_argument("--study", required=True)
    c.add_argument("--anchors", action="store_true", help="Also score the raw prior and the labels")
    run(c.parse_args())
