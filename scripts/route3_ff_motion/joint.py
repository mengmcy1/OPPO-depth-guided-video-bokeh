"""Ablate local subject defocus with fixed predicted plates and common pupil samples."""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import OUT, put
from route3_ff_atb_review import SIZES
from route3_ff_controlled import RADIUS

from route3_ff_motion.cache import CODES, RUN, load, previous
from route3_ff_motion.data import DATA, read
from route3_ff_motion.guard import pixels
from route3_ff_motion.movie_inputs import KEYS, MOVIE, N
from route3_ff_motion.new import COUNT, NEW, POINTS
from route3_ff_motion.plate import camera, tensor
from route3_ff_motion.plate_data import PLATES
from route3_ff_motion.render import restore
from src.ff_alpha import distance
from src.ff_plate_optics import joint_lens
from src.ff_shutter import ShutterPlate


def render(net, d, low, cam, *, direct=False):
    out = joint_lens(
        net,
        tensor(d["raw"]) / 255,
        tensor(d["distance"]),
        tensor(d["free"]),
        tensor(low) / 255,
        camera=None if direct else cam,
    )
    if not all(torch.isfinite(im).all() for im in out):
        raise ValueError("Invalid sample")
    return {k: pixels(v)[0] for k, v in zip(["joint", "offset"], out, strict=True)}


def clips(net, codes, short, start):
    for code in codes:
        extra = code in POINTS
        out = RUN / "joint" / code
        out.mkdir(exist_ok=True, parents=True)
        ids = sorted(previous(code)) if short else range(1, 1 + (COUNT if extra else SIZES[code]))
        for j in ids:
            dest = out / f"{j:03d}.npz"
            if dest.exists():
                continue
            d = load(code, j)
            with np.load(RUN / "guard" / code / f"{j:03d}.npz") as f:
                low = f["low"]
            cam = camera(NEW if extra else OUT, code, j)
            y = render(net, d, low, cam)
            tmp = dest.with_suffix(".part.npz")
            np.savez(tmp, **y)
            tmp.replace(dest)
        print(code, round(time.monotonic() - start, 2), flush=True)


def stress(net, start):
    for k in ("joint", "offset"):
        (DATA / k).mkdir(exist_ok=True)
    cam = (
        torch.tensor([[800.0, 0, 72.0], [0, 800.0, 72.0], [0, 0, 1]], device="cuda"),
        800 * 0.025 / 1.4 / 48,
        0.025 / 1.4,
    )
    for i, (_, d) in enumerate(read("dev")):
        res = render(net, d, np.load(DATA / "low" / f"{i:04d}.npy"), cam)
        for key, value in res.items():
            path = DATA / key / f"{i:04d}.npy"
            if not path.exists():
                np.save(path, value)
        if i % 100 == 0:
            print(i, round(time.monotonic() - start, 2), flush=True)


def movies(net, start):
    for code in KEYS:
        root = MOVIE / code
        out = root / "vda/joint"
        out.mkdir(exist_ok=True)
        with np.load(root / "input/controls.npz") as data:
            q, fd = data["q"], data["focus"]
        with np.load(root / "track.npz") as data:
            masks = data["masks"]
        for i in range(N):
            dest = out / f"{i:03}.npz"
            if dest.exists():
                continue
            d = {
                "raw": cv2.imread(str(root / f"input/{i + 1:05}.png"))[:, :, ::-1].copy(),
                "free": RADIUS * (q[i].astype("f") / 255.0 - float(fd[i])),
                "distance": distance(masks[i]),
            }
            with np.load(root / "vda" / f"{i:03}.npz") as entry:
                low = entry["low"]
            res = render(net, d, low, camera(MOVIE, code, i + 1))
            tmp = dest.with_suffix(".part.npz")
            np.savez(tmp, **res)
            tmp.replace(dest)
        print(code, round(time.monotonic() - start, 2), flush=True)


@torch.inference_mode()
def main(mode):
    net = restore(ShutterPlate(), PLATES / "fit/net.pt")
    start = time.monotonic()
    (RUN / "joint").mkdir(exist_ok=True)
    if mode == "dev":
        stress(net, start)
    elif mode == "movie":
        movies(net, start)
    else:
        clips(net, list(POINTS) if mode == "extra" else CODES, mode == "short", start)
    put(RUN / "joint" / (mode + ".json"), {"seconds": time.monotonic() - start})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("short", "dev", "all", "extra", "movie"))
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    main(p.parse_args().mode)
