"""Frozen Depth Pro 2 in relative-disparity mode.

Use the official inverse-depth output directly. No focal length, camera,
scene scale, optical target or segmentation label is supplied to the model.
"""

import argparse
import subprocess
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import quantize
from route3_ff_optics.data import FRAMES, ROOT, dump, split
from route3_v2data_thin_depth_external import depthpro_model

from .inputs import DEST, frames, save

DP = ROOT.parent / "ext-depthpro2"


def init():
    (net, transform), info = depthpro_model(DP / "repo", DP / "weights", DP / "deps")
    info["checkpoint"] = (DP / "weights" / "depthpro2-h-eivtm5w7m5.pt").name
    info["fov"] = "not required for normalized inverse depth"
    info["revision"] = subprocess.check_output(
        ["git", "-C", str(DP / "repo"), "rev-parse", "HEAD"], text=True
    ).strip()
    return net, transform, info


def inputs(part):
    if part in ("rack", "real", "videos"):
        from route3_ff_motion.camera_report import CODES
        from route3_ff_motion.rack_atb import REAL, source
        from route3_ff_optics.motion import read_rgb

        jobs = {"rack": CODES, "real": REAL, "videos": CODES + REAL}
        for code in jobs[part]:
            src = source(code)
            count = len(list((src / "input").glob("[0-9]*.png")))
            if count < 11:
                raise ValueError((code, count))
            yield code, lambda src=src, n=count: np.stack([read_rgb(src, i) for i in range(n)])
    elif part == "context":
        from route3_ff_optics.context import FRAMES as WIDE

        for name in split()[1]:
            yield name, lambda n=name: frames(n, WIDE)
    elif part in ("B", "devB"):
        train, dev = split()
        for name in dev + train if part == "B" else dev:
            yield name, lambda n=name: frames(n, FRAMES)
    else:
        raise ValueError(part)


@torch.inference_mode()
def process(part, window, overlap, limit, version="dp"):
    start = time.monotonic()
    if version == "dp":
        net, transform, info = init()
    else:
        from .sizes import load

        net, transform, info = load(version)
        info = {k: v for k, v in info.items() if k not in ("window", "overlap")}
    print("loaded", info, time.monotonic() - start, flush=True)
    folder = DEST / ("depthpro-wide" if part == "context" else "depthpro")
    if version != "dp":
        folder = folder / version
    for i, (key, reader) in enumerate(inputs(part)):
        if limit is not None and i >= limit:
            break
        path = folder / (key + ".npy")
        if path.exists():
            if not path.with_suffix(".json").is_file():
                raise ValueError("Missing record " + key)
            continue
        rgb = reader()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tick = time.monotonic()
        y = net.infer_video((transform(x) for x in rgb), window=window, overlap=overlap, mode="buffered")
        inv = torch.stack([v["inverse_depth"] for v in y]).float().cpu().numpy()
        if (
            inv.shape != rgb.shape[:3]
            or not np.isfinite(inv).all()
            or inv.min() < 0
            or inv.max() <= inv.min()
        ):
            raise ValueError((key, inv.shape, inv.min(), inv.max()))
        seconds = time.monotonic() - tick
        mem = torch.cuda.max_memory_reserved() / 2**30
        data = quantize(inv)
        save(path, data)
        dump(
            path.with_suffix(".json"),
            dict(
                **info,
                shape=list(inv.shape),
                window=window,
                overlap=overlap,
                seconds=seconds,
                peak_gib=mem,
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                inverse_min=float(inv.min()),
                inverse_max=float(inv.max()),
                input_multiple=32,
                normalization="one min/max per clip, uint8 truncate",
            ),
        )
        print(
            i + 1,
            key,
            rgb.shape,
            round(seconds, 3),
            round(mem, 2),
            round(time.monotonic() - start, 2),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["rack", "real", "videos", "B", "devB", "context"])
    p.add_argument("--window", type=int, default=16)
    p.add_argument("--overlap", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--version", choices=["dp", "dpL", "dpS", "dpB"], default="dp")
    a = p.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    process(a.part, a.window, a.overlap, a.limit, a.version)
