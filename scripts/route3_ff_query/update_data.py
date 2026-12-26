"""Neighbouring frames of every static scene with their place on the lens, cached once for update_fit.

Each record holds every second frame, the true motion, the motion solved from flow and
colours alone, and the depth of the visible surface. Reads the cache of contour_data.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from route3_ff_optics import data as optics
from route3_ff_optics import train

from src.ff_joint_motion import disagreement
from src.ff_parallax import offset
from src.ff_video_models import load_raft

from .contour_data import layers
from .parallax_fit import CENTRE, choose, joint_views, picture, true_views


def surface(name, r):
    """Depth of whatever the pinhole camera sees, in the scene gauge. The cache only keeps it near the subject."""
    y = np.array(train.Data(name).y).astype("f8")
    visible, front, ok = y[..., 1], r["front"][0, 0].double().numpy(), (r["front_ok"] & (r["alpha"] > 0.98))[0, 0].numpy()
    behind, hidden = r["back"][0, 0].double().numpy(), r["back_ok"][0, 0].numpy()
    x, z = np.concatenate([visible[ok], y[..., 2][hidden]]), np.concatenate([front[ok], behind[hidden]])
    gain, base = np.linalg.lstsq(np.stack([x, np.ones_like(x)], 1), z, rcond=None)[0]
    valid = np.isfinite(visible) & (visible > 0)
    return torch.as_tensor(np.where(valid, gain * visible + base, 0), dtype=torch.float32)[None, None], torch.as_tensor(valid)[None, None]


@torch.no_grad()
def build(r, data, raft, step=2):
    scene, distance, unit = layers(r), r["dist"].cuda().float(), data / "units/training" / r["name"]
    centre = (distance[0, 0].abs() < 4).nonzero().double().mean(0).cpu().numpy()[::-1]
    frames = [j for j in range(step, 61, step) if j != CENTRE]
    out = dict(name=r["name"], frames=frames, centre=centre.copy(), pictures=torch.as_tensor(np.stack([np.rint(255 * picture(unit, j)).astype("u1") for j in frames])).permute(0, 3, 1, 2).contiguous())
    out["true"] = {j: (plane, p) for j, plane, p in true_views(r, unit, centre) if j in frames}
    views, path = joint_views(unit, scene, distance, raft, centre, step=step)
    used = [v[0] for v in choose(views, float(r["command"][0, 1]))]
    out["solved"] = {j: (plane, p) for j, plane, p in views}
    out["doubt"] = disagreement(path, used, lambda h, c: offset(h, c, centre)) if path else float("inf")
    out["surface"], out["surface_ok"] = surface(r["name"], r)
    return out


def main(args):
    torch.set_num_threads(2)
    optics.SPLIT, optics.DATA, train.OUT = args.split, args.data, args.batch
    args.out.mkdir(parents=True, exist_ok=True)
    raft, start = load_raft(), time.monotonic()
    for path in sorted(args.cache.glob("*.pt"))[args.start :: args.step]:
        if (args.out / path.name).exists():
            continue
        r = torch.load(path, map_location="cpu", weights_only=False)
        v = build(r, args.data, raft)
        torch.save(v, args.out / path.name)
        used = choose([(j, *v["true"][j]) for j in v["true"]], float(r["command"][0, 1]))
        ratio = [float(v["solved"][j][1] @ p / (p @ p)) for j, _, p in used if j in v["solved"]]
        print(path.stem[9:12], "close", len(used), "doubt %.2f" % v["doubt"], "solved over true %.2f" % np.median(ratio) if ratio else "", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "split", "data", "batch", "out"):
        c.add_argument("--" + k, type=Path, required=True)
    c.add_argument("--start", type=int, default=0)
    c.add_argument("--step", type=int, default=1)
    main(c.parse_args())
