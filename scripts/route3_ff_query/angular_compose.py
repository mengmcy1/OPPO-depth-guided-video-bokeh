"""A physically feasible countercheck to the front/back ray decomposition.

The change of material can require a compensating change of premultiplied
foreground. Only the foreground coverage, geometry and Gaussian attributes
are fixed. No camera command or target image affects the assignment.
"""

import time
from dataclasses import replace

import cv2
import torch

from src.ff_quadrature import pupil
from src.ff_shutter import feasible

from . import data as queries
from . import occlusion_b, pupil_eval, static
from .angular_eval import fitted, inspect, load_runs
from .static_width import SEEDS, parser, ray_ground, setup, train

INTERVENTIONS = ("all", "under", "color", "depth", "shape", "ray_rear", "relative_rear", "camera_rear")


def combine(front, donor, fields, *, opaque=False):
    if not fields or set(fields) - {"color", "depth", "shape"}:
        raise ValueError("Invalid intervention")
    if any(x.blocker is not None or x.hidden is not None for x in (front, donor)):
        raise ValueError("Two merged static surfaces required")
    weight = front.alpha.square() if opaque else torch.ones_like(front.alpha)
    d, gs = front.d, front.gs
    bg, fg = front.bg, front.fg
    if "color" in fields:
        raw = fg + (1.0 - front.alpha) * bg
        proposal = torch.lerp(bg, donor.bg, weight)
        bg, fg = feasible(raw, proposal, front.alpha)
    if "depth" in fields:
        back = torch.lerp(d[:, 1:], donor.d[:, 1:], weight)
        d = torch.cat((d[:, :1], torch.minimum(d[:, :1], back)), 1)
    if "shape" in fields:
        gs = torch.cat((gs[:, :6], torch.lerp(gs[:, 6:], donor.gs[:, 6:], weight)), 1)
    return replace(front, fg=fg, bg=bg, d=d, gs=gs)


def make(a, states):
    targets = {}
    all_fields = {"color", "depth", "shape"}
    new = states["both"][0]
    for k in ("all", "under", "color", "depth", "shape"):
        fields = all_fields if k in ("all", "under") else {k}
        targets[k] = combine(a, new, fields, opaque=k != "all")
    for key, source in (("ray_rear", "ray"), ("relative_rear", "relative_rgb")):
        targets[key] = combine(a, states[source][0], all_fields, opaque=True)
    targets["camera_rear"] = combine(states["camera"][0], new, all_fields)
    if set(targets) != set(INTERVENTIONS):
        raise ValueError("Mismatched conditions")
    return {k: (v, "adaptive") for k, v in targets.items()}


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    _, keys = setup(args)
    loaded = {
        s: (
            static.Arms([occlusion_b.METHODS[s]["on"]]),
            load_runs(args, s, ["both", "relative_rgb", "ray", "camera"]),
        )
        for s in SEEDS
    }
    queries.DEST = args.banks
    unit = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    begin = time.monotonic()
    for name in keys[args.start : args.stop]:
        item = train.Data(name)
        batch = item.crop()
        x = batch[0][:, :5].contiguous()
        disk = pupil_eval.labels(name, "cuda")[0]
        gt = ray_ground(args, item, disk, name)
        for seed, (frozen, models) in loaded.items():
            home = args.out / f"evaluation/compose/{seed}"
            if (home / f"metrics/{name}.json").exists():
                continue
            _, earlier, _ = next(frozen.predict(name, x))
            combos = make(earlier.merged(), fitted(models, name, x))
            inspect(args, home, name, seed, batch, item, combos, unit, disk, gt, seed == 1217)
        print(name, round(time.monotonic() - begin, 2), flush=True)


if __name__ == "__main__":
    args = parser().parse_args()
    run(args)
