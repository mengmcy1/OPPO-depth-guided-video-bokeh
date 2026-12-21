"""Read-only B video controls and raw correspondences. No scene labels or camera parameters."""

import argparse
import json
import time

import cv2
import numpy as np
import torch
from route3_ff_optics.context import FRAMES, calibrate
from route3_ff_optics.data import DATA, OUT, image, split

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
def raw_flow(net, trans, x, neighbors, pairs=2):
    """Full-resolution forward and backward flow, divided into small batches."""
    if x.shape[-1] != 3 or x.dtype != np.uint8:
        raise ValueError("RGB 8-bit input expected")
    h, w = x.shape[:2]
    if h % 8 or w % 8:
        raise ValueError((h, w))
    t = (
        torch.from_numpy(np.concatenate([x[None], neighbors]))
        .cuda()
        .permute(0, 3, 1, 2)
        .contiguous()
        .float()
        / 255
    )
    results = []
    for b in t[1:].split(pairs):
        a = t[:1].expand_as(b)
        i, j = trans(torch.cat([a, b]), torch.cat([b, a]))
        y = net(i, j)[-1].float()
        results.append(torch.stack(y.chunk(2), dim=1))
    out = torch.cat(results).permute(0, 1, 3, 4, 2)
    if not torch.isfinite(out).all() or out.abs().max() > 60000:
        raise ValueError("Invalid RAFT output")
    return out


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
