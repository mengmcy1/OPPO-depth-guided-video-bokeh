"""Screen video Query weights at the same three times before depth-step postprocessing.

Re-render archived centers to check the inputs before reading evaluation
masks. All variants retain the same motion and optional blocker retrieval.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_edge_repair import SELECTED, repair_scene
from src.ff_exposure_query import ExposureQuery
from src.ff_occluder_query import recover
from src.ff_quadrature import pupil
from src.ff_query_inference import RADIUS, decode, restore
from src.ff_video_io import dump

from .cover_eval import read_heads
from .edge_control import estimate
from .edge_sequence_score import load_frames
from .motion_replay import TIMES, Capture, Models, flow_path, images
from .motion_scores import regions
from .motion_variants import PRIORS, frame_path
from .order_measure import measured
from .order_replay import save
from .stats import compare_sse, db, read


def states(nets, head, readers, rgb, c, j, flows, pool):
    base, x, bank, hidden, opts = estimate(nets, head, rgb, c, j, flows, pool)
    for name, reader in readers.items():
        scene = reader(base, x, bank)[0]
        scene = repair_scene(
            base, scene, c.masks, c.guide[j], c.anchors[j], c.scale, j, SELECTED, x=x, bank=bank
        )
        if hidden:
            scene = replace(recover(scene, *hidden), blocker_axes=opts["near_axes"])
        yield name, scene


def variants(root, names):
    return {x: restore(ExposureQuery(), root / f"motion/{x}/ema.pt") for x in names}


def with_plates(nets, head, readers, plates, rgb, camera, frame, flow, pool):
    """Share geometry only between readers which actually share their plate."""
    from copy import copy

    fixed = {k: q for k, q in readers.items() if k not in plates}
    if fixed:
        yield from states(nets, head, fixed, rgb, camera, frame, flow, pool)
    for name, plate in plates.items():
        candidate = copy(nets)
        candidate.plate = plate
        yield from states(candidate, head, {name: readers[name]}, rgb, camera, frame, flow, pool)


@torch.inference_mode()
def run(args):
    from .angular_motion import learned_plates

    start = time.monotonic()
    nets = Models()
    readers = dict(base=nets.query, **variants(args.out, args.models))
    plates = learned_plates(args.out, args.models)
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    home = args.out / "video-probe" / args.name
    with ThreadPoolExecutor(4) as pool:
        for idx in range(args.start, args.stop):
            code = f"take-{idx:02}"
            dst = home / code / "ready.json"
            if dst.is_file():
                if read(dst)["methods"] != list(readers):
                    raise ValueError(dst)
                continue
            raw = images(args.data / "more" / code, TIMES)
            pins, drift = [], []
            for p in PRIORS:
                c = Capture(args.data / "more" / code, p)
                c.scale = c.radius = RADIUS
                for j in TIMES:
                    flow = np.load(flow_path(args.archive, code, j), mmap_mode="c")
                    out = {}
                    for method, scene in with_plates(nets, head, readers, plates, raw, c, j, flow, pool):
                        pin = decode(scene, 0.0, disk[:1], "adaptive", True, radius=0.0)
                        diff = cv2.absdiff(pin, raw[j])
                        if diff.max():
                            raise ValueError(("Pinhole changed", method, code, j, diff.max()))
                        pins.append(int(diff.max()))
                        out[method] = decode(
                            scene, float(c.amount[j]), disk, "adaptive", True, radius=c.radius
                        )
                    ref = load_frames(args, code, j, p)["after"]
                    e = cv2.absdiff(ref, out["base"])
                    if e.max() > 1 or e.mean() > 0.001:
                        raise ValueError((code, p, j, e.max(), e.mean()))
                    drift.append(int(e.max()))
                    save(frame_path(home, code, p, j), {k: v - ref for k, v in out.items() if k != "base"})
            dump(
                dst,
                dict(
                    code=code,
                    methods=list(readers),
                    zero_max=max(pins),
                    checks=len(pins),
                    maximum_vs_archive=max(drift),
                ),
            )
            print(code, round(time.monotonic() - start, 2), flush=True)


def score(args):
    home = args.out / "video-probe" / args.name
    totals = {p: [] for p in PRIORS}
    for i in range(48):
        code = f"take-{i:02}"
        checked = read(home / code / "ready.json")
        if checked["methods"] != ["base", *args.models] or checked["zero_max"] != 0:
            raise ValueError(code)
        gt = np.load(args.data / f"more/{code}/target.npy", mmap_mode="r")
        with np.load(args.data / f"occlusion/motion/{code}/exposure.npz") as v:
            labels = dict(v)
        for p in PRIORS:
            table = []
            for pos, j in enumerate(TIMES):
                ref = load_frames(args, code, j, p)["after"]
                masks = regions(labels, pos)
                with np.load(frame_path(home, code, p, j)) as z:
                    current = dict(base=ref, **{name: ref + z[name] for name in args.models})
                table.append({key: measured(im, gt[j].astype("f"), masks) for key, im in current.items()})
            totals[p].append(
                {
                    key: {zone: np.sum([t[key][zone] for t in table], 0).tolist() for zone in masks}
                    for key in current
                }
            )
    for p, cases in totals.items():
        for zone in ("full", "ob", "weighted", "unobserved"):

            def matrix(k):
                return np.array([x[k][zone] for x in cases])

            base = matrix("base")
            print(
                p,
                zone,
                round(db(*base.sum(0)), 4),
                {m: round(compare_sse(matrix(m), base)["pooled"], 4) for m in args.models},
                flush=True,
            )
    path = home / "scores.json"
    if path.exists():
        assert read(path) == totals
    else:
        dump(path, totals)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "data", "frames", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--name", required=True)
    cli.add_argument("--models", nargs="+", required=True)
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--stop", type=int, default=48)
    cli.add_argument("--score", action="store_true")
    return cli


if __name__ == "__main__":
    args = parser().parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    (score if args.score else run)(args)
