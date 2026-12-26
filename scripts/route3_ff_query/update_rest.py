"""Does the solver know a subject at rest from one that moves? Real clips of both kinds, a few frames each.

--light-fields takes the clips of update_real, whose subjects stand still. Otherwise the
clips come from --videos with the controls of official runs.
"""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

import src.ff_query_inference as inference
from src.ff_alpha import distance as signed_distance
from src.ff_disparity import RADIUS as STRENGTH
from src.ff_layer_motion import at_rest, update_still
from src.ff_query_inference import RADIUS
from src.ff_update import load_update
from src.ff_video_io import dump
from src.ff_video_models import load_raft
from src.ff_video_priors import lens_profile

from .update_paste import read, scenes


def clip(args, name):
    if not args.light_fields:
        folder = next(p for p in args.controls if (p / name / "controls.npz").exists())
        return read(SimpleNamespace(videos=next(v for v in args.videos if (v / name).exists()), controls=folder), name)
    rgb = np.stack([np.load(f)["input"] for f in sorted((args.light_fields / name / "frames").glob("[0-9][0-9].npz"))])
    with np.load(args.light_fields / name / "controls.npz") as z:
        q = np.stack([inference.resize(v) for v in z["q"]]).astype("f") / 255
        masks = np.stack([cv2.resize(v.astype("u1"), rgb.shape[2:0:-1], interpolation=cv2.INTER_NEAREST_EXACT) for v in z["masks"]]) > 0
    return rgb, q, masks


def main(args):
    net, raft = load_update(args.net), load_raft()
    for name in args.names:
        path = args.out / f"{name}.json"
        if path.exists():
            continue
        rgb, q, masks = clip(args, name)
        profile, near, _ = lens_profile(np.rint(q * 255).astype("u1"), masks)
        rows, start = [], time.monotonic()
        source = scenes(rgb, q, masks)
        while True:
            with torch.no_grad():
                j, s = next(source, (None, None))
            if s is None or j > max(args.frames):
                break
            if j not in args.frames:
                continue
            distance = torch.as_tensor(signed_distance(masks[j]).clip(-120, 120), device="cuda")[None, None].float()
            guide = torch.as_tensor(inference.resize(profile[j].astype("f") / 255.0).copy(), device="cuda")[None, None].float()
            t = time.monotonic()
            new, row = update_still(net, s, rgb, j, 0.8 * STRENGTH * (guide - float(near[j])), distance, raft, RADIUS)
            inside = distance[0, 0] > 3
            relief = (new.d - s.d)[0, 0][inside]
            rows.append(row | dict(frame=j, seconds=time.monotonic() - t, relief=float(relief.std()) if len(relief) > 1 else 0.0))
        dump(path, dict(rows=rows, rest=at_rest(rows)))
        show = lambda v: "-" if v is None else "%.2f" % v
        print("%-16s %s" % (name, "REST " if at_rest(rows) else "moves"), " | ".join("%d frames doubt %s check %s relief %.2f" % (r["neighbours"], show(r["doubt"]), show(r["held_out"][1] / r["held_out"][0] if "held_out" in r else None), r["relief"]) for r in rows), "%.1f s" % np.mean([r["seconds"] for r in rows]), flush=True)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("names", nargs="+")
    c.add_argument("--videos", type=Path, nargs="+")
    c.add_argument("--controls", type=Path, nargs="+")
    c.add_argument("--light-fields", type=Path)
    c.add_argument("--net", type=Path, default=Path("models/ours/update/neighbours-20261226/update.pt"))
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--frames", type=int, nargs="+", default=[5, 12, 19])
    main(c.parse_args())
