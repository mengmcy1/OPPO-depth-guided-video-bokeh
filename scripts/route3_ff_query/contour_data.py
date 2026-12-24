"""Two-surface truth and the current prediction for every static scene, cached once.

The current prediction is the deployed candidate with relief and the edge repairs.
The truth comes from the peeled renders: colour and depth of the surface behind the
subject at the same pixel, coverage, and which of 16 aperture rays meet the subject.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_optics.data import srgb

from src.ff_backing_range import bounded_backing
from src.ff_depth_edges import settle_backing
from src.ff_exposure_query import ExposureQuery
from src.ff_optical_gs import Layers
from src.ff_query_inference import RADIUS, restore
from src.ff_relief import ReliefNet, apply
from src.ff_shutter import ShutterPlate

from . import data as queries
from .assets import PORTABLE
from .relief_data import Masks, extended, load
from .static_width import parser, setup

FIELDS = ("fg", "bg", "alpha", "d", "gs", "use")


class Kit:
    """The frozen networks of the current prediction."""

    def __init__(self, args):
        self.names = setup(args)
        queries.DEST = args.banks
        self.masks = Masks(args.masks)
        self.plate = restore(ShutterPlate(), args.portable / "plate.pt")
        self.query = restore(ExposureQuery(), args.query)
        self.query.match_exposure = True
        self.relief = restore(ReliefNet(), args.relief)
        self.data = args.data

    def scene(self, name):
        return load(name, self.masks, self.plate, self.query)

    def finish(self, layers, s):
        return settle_backing(bounded_backing(layers, s.dist, s.bank), float(s.command[0, 1]), window=3, rounds=1)

    def height(self, s):
        return self.relief(s.base, s.rgb, s.signed, s.dist, RADIUS, s.scale)[0]


def behind(s, data):
    """Depth and display colour of the surface behind the subject, and where both are known."""
    offset, strength, top, gap = s.gauge
    y = torch.as_tensor(np.array(s.item.y), device="cuda").float().permute(2, 0, 1)
    front, back = y[1], y[2]
    ok = (back > 0) & (back < front * 0.97) & torch.isfinite(back) & (y[0] > 0.02)
    depth = 1 + ((back - offset) / strength - top) / gap
    with np.load(data / "units/training" / s.name / "labels/f030-peeled-color.npz") as z:
        colour = torch.as_tensor(srgb(z["rgb_linear"]).copy(), device="cuda").permute(2, 0, 1)
    return torch.where(ok, depth, torch.zeros_like(depth))[None, None], colour[None], ok[None, None]


def rays(name, data):
    """Sixteen aperture points, and per focus which rays meet the subject, are known, are recoverable."""
    folder = data / "units/training" / name / "labels"
    with np.load(folder / "scene-geometry.npz") as z:
        ids = z["foreground_object_ids"]
    out = []
    for i in range(2):
        with np.load(folder / f"f030-focus{i}-K16.npz") as z:
            known = z["known"] & ~z["dynamic_occlusion"]
            out.append(np.stack([np.isin(z["object_id"], ids), known, z["hidden"] & z["recoverable"] & known]))
            disk = z["aperture_xy"] / (0.025 / 1.4)
    fg, known, recover = torch.as_tensor(np.stack(out, 1))
    return torch.as_tensor(disk, dtype=torch.float32), fg, known, recover


@torch.inference_mode()
def build(kit, name):
    s = kit.scene(name)
    height, known = extended(s)
    now = kit.finish(apply(s.base, kit.height(s)), s)
    depth, colour, ok = behind(s, kit.data)
    y = torch.as_tensor(np.array(s.item.y), device="cuda").float().permute(2, 0, 1)
    disk, front, valid, hidden = rays(name, kit.data)
    cpu = lambda v: v.detach().cpu().clone()
    return dict(
        name=name, now={k: cpu(getattr(now, k).half() if k != "gs" else getattr(now, k).half()) for k in FIELDS},
        rgb=cpu((s.rgb * 255).round().byte()), signed=cpu(s.signed.half()), dist=cpu(s.dist.half()), scale=cpu(s.scale), command=cpu(s.command),
        span=s.span, bank=cpu(s.bank.byte()), alpha=cpu(torch.nan_to_num(y[:1], nan=-1.0)[None].half()), front=cpu((1 + height).half()), front_ok=cpu(known),
        back=cpu(depth.half()), back_rgb=cpu(colour), back_ok=cpu(ok), target=torch.as_tensor(np.array(s.item.target)).permute(2, 0, 1).reshape(4, 3, 512, 512),
        rays=front, rays_ok=valid, disk=disk, recover=hidden.float().mean(1).half(), edge=torch.as_tensor(s.item.edge.astype("int32")),
    )


def layers(record, device="cuda"):
    return Layers(*[record["now"][k].to(device).float() for k in FIELDS])


def options(c):
    c.add_argument("--portable", type=Path, default=PORTABLE)
    for k in ("query", "masks", "relief"):
        c.add_argument("--" + k, type=Path, required=True)


def main(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    kit = Kit(args)
    root = args.out / "contour" / "cache"
    root.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    names = [n for part in kit.names for n in part][args.start : args.stop : args.step]
    for i, name in enumerate(names):
        path = root / f"{name}.pt"
        if path.exists():
            continue
        try:
            torch.save(build(kit, name), path)
        except ValueError as error:
            print("skipped", name, error, flush=True)
        if i % 40 == 0:
            print(i, name, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    c = parser()
    options(c)
    c.add_argument("--step", type=int, default=1)
    main(c.parse_args())
