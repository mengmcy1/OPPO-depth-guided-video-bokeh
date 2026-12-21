"""Read-only B video controls and raw correspondences. No scene labels or camera parameters."""

import argparse
import json
import time

import cv2
import numpy as np
import torch
from route3_ff_optics.context import FRAMES, calibrate
from route3_ff_optics.data import DATA, OUT, image, split

from src.ff_query_flow import raw_flow

DEST = OUT.parent / "route3-query-gs-2026-12-20"
INDICES = (0, 2, 4, 8, 10, 12)
SOURCES = tuple(FRAMES[i] for i in INDICES)


def names():
    train, dev = split()
    return train + dev


def frames(name, ids):
    root = DATA / "units/training" / name
    return np.stack([image(root, i) for i in ids])


def save(path, a):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".tmp")
    with tmp.open("xb") as f:
        np.save(f, a, allow_pickle=False)
    tmp.replace(path)


@torch.inference_mode()
def cache(route, limit=None):
    start = time.monotonic()
    if route in ("all", "depth"):
        from route3_v2data_baseline_dev3_methods import unit_range
        from route3_v2data_bokeh_dev15_video import load_video_depth_model

        vda, rev = load_video_depth_model()
    if route in ("all", "flow"):
        from route3_ff_optics.flow_cases import load_raft

        flow, trans = load_raft()
    for j, name in enumerate(names()[:limit], 1):
        depth = DEST / "depth" / (name + ".npy")
        pairs = DEST / "flow" / (name + ".npy")
        has_depth = depth.exists() or route == "flow"
        has_flow = pairs.exists() or route == "depth"
        if has_depth and has_flow:
            continue
        clip = frames(name, FRAMES)
        x = np.load(OUT / "batch" / name / "x.npy", mmap_mode="r")
        np.testing.assert_array_equal(x[:, :, :3], clip[6])
        if not has_depth:
            q, _ = vda.infer_video_depth(clip, 1, input_size=518, device="cuda", fp32=False)
            q, info = calibrate((unit_range(q) * 255).astype("uint8"), x[:, :, 3])
            prior = json.loads((OUT / "context" / (name + ".json")).read_text())
            if prior["author_commit"] != rev or list(FRAMES) != prior["frames"]:
                raise ValueError(name)
            err = {k: abs(info[k] - prior[k]) for k in ["mae", "scale", "bias"]}
            if err["mae"] > 0.5 or err["bias"] > 4:
                raise ValueError((name, info, prior))
            save(depth, q)
        if not has_flow:
            y = raw_flow(flow, trans, clip[6], clip[list(INDICES)])
            save(pairs, y.half().cpu().numpy())
        if j < 4 or j % 10 == 0 or j == 295:
            print(
                j,
                name,
                round(time.monotonic() - start, 2),
                round(torch.cuda.max_memory_reserved() / 2**30, 3),
                flush=True,
            )
    print("complete", time.monotonic() - start, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("route", choices=["all", "flow", "depth"])
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cache(args.route, args.limit)
