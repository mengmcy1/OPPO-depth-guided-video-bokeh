"""Regression check on the 48 planar focus pulls at frames 3, 13 and 23.

Every subject here is a flat photograph, so its true relief is zero while the
depth prior still sees the shape in the picture. Relief can only lose. Report
the size of that loss next to the gain on real geometry.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_contour import load_contour, video_scene
from src.ff_exposure_query import ExposureQuery
from src.ff_layer_repair import repair_layers
from src.ff_motion_ownership import give_back, neighbours
from src.ff_quadrature import pupil
from src.ff_query_flow import source_indices
from src.ff_query_inference import RADIUS, decode, restore
from src.ff_relief import ReliefNet, apply, lens_scene, predict, scale_cues
from src.ff_video_io import dump

from .cover_eval import read_heads
from .motion_replay import TIMES, Capture, Models, flow_path, images
from .motion_scores import regions
from .motion_variants import PRIORS
from .order_measure import measured
from .relief_replay import scenes_and_bank, signals


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    nets = Models()
    nets.near.skip_own_rim = args.refine
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    reader = {"flat": restore(ExposureQuery(), args.query)}
    reader["flat"].match_exposure = args.refine
    net = restore(ReliefNet(), args.relief / "ema.pt")
    contour = load_contour(args.contour).net if args.contour else None
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for i in range(args.start, args.stop):
            code = f"take-{i:02}"
            root = args.data / "more" / code
            raw, gt = images(root, TIMES), np.load(root / "target.npy", mmap_mode="r")
            with np.load(args.data / f"occlusion/motion/{code}/exposure.npz") as v:
                labels = dict(v)
            result = {}
            for p in PRIORS:
                c = Capture(root, p)
                c.scale = c.radius = RADIUS
                for pos, j in enumerate(TIMES):
                    flow = np.load(flow_path(args.archive, code, j), mmap_mode="c")
                    found, bank = scenes_and_bank(nets, head, reader, raw, c, j, flow, pool)
                    scene = found["flat"]
                    x, signed, dist = signals(raw, c, j)
                    h, _ = predict(net, scene, x, signed, dist, c.scale, c.radius)
                    full = apply(scene, h)
                    t = float(c.amount[j])
                    arms = {"flat": scene, "relief": lens_scene(full, scene, 1 - t, c.radius), "physical": full, "repaired": repair_layers(scene, dist, c.radius, bank)}
                    if args.refine:
                        near = neighbours(raw, c.masks, source_indices(j, len(c.masks)), flow)
                        arms["refined"] = repair_layers(give_back(scene, dist.float(), bank, *near, signed)[0], dist, c.radius, bank)
                    if contour is not None:
                        ready = arms["refined"] if args.refine else arms["repaired"]
                        arms["contour"] = video_scene(contour, ready, x, signed, dist.float(), scale_cues(signed, dist, c.radius), bank, c.radius, 1 - t)
                    masks = regions(labels, pos)
                    for n, s in arms.items():
                        im = decode(s, t, disk, "adaptive", True, radius=c.radius)
                        for zone, val in measured(im, gt[j].astype("f"), masks).items():
                            result.setdefault(p, {}).setdefault(n, {}).setdefault(str(j), {})[zone] = [float(u) for u in np.ravel(val)]
            dump(args.out / args.study / (code + ".json"), result)
            print(code, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    import argparse

    q = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "archive", "query", "relief", "out"):
        q.add_argument("--" + k, type=Path, required=True)
    q.add_argument("--study", default="synth")
    q.add_argument("--contour", type=Path, help="Also score the joint contour network")
    q.add_argument("--refine", action="store_true", help="Also score the ownership corrections")
    q.add_argument("--start", type=int, default=0)
    q.add_argument("--stop", type=int, default=48)
    run(q.parse_args())
