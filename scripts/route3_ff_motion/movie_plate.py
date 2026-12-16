"""Compare the shutter plate with either the original renderer or R1 behind its safety mask."""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from route3_ff_controlled import RADIUS
from route3_ff_expand import read

from route3_ff_motion.guard import pixels
from route3_ff_motion.movie_inputs import KEYS, MOVIE, N
from route3_ff_motion.plate import tensor
from route3_ff_motion.plate_data import PLATES
from route3_ff_motion.render import restore
from src.ff_alpha import distance
from src.ff_detail import crop_scale_intrinsics
from src.ff_plate_optics import compose_plate
from src.ff_shutter import ShutterPlate


def variants(net, src, dist, r, base, r1, cam):
    x = tensor(src) / 255
    y = tensor(base) / 255
    out, info = compose_plate(net, x, tensor(dist), tensor(r), y, camera=cam, inspect=True)
    w = info["trust"]
    blend = (out + (1 - w) * (tensor(r1) / 255 - y)).clamp(0, 1)
    return {k: pixels(v)[0] for k, v in [("shutter", out), ("planar", info["lookup"]), ("hybrid", blend)]}


def movie(net, mode, name):
    root = MOVIE / name
    out = root / mode / "plate"
    out.mkdir(exist_ok=True)
    info = read(root / "scene.json")
    if mode == "vda":
        with np.load(root / "input/controls.npz") as inputs:
            q = inputs["q"].astype("f") / 255
            focus = inputs["focus"]
    masks = np.load(root / "track.npz")["masks"]
    for i in range(N):
        path = out / f"{i:03d}.npz"
        if path.exists():
            continue
        src = cv2.imread(str(root / f"input/{i + 1:05d}.png"))[:, :, ::-1].copy()
        if mode == "given":
            with np.load(root / f"frames/{i:03d}.npz") as data:
                r = np.choose(data["ids"], [-info["k"], 0.0, info["ro"]]).astype("f")
            fd = 0.56
        else:
            fd = float(focus[i])
            r = RADIUS * (q[i] - fd)
        with np.load(root / "gaussians" / f"{i:06d}.npz") as f:
            k = crop_scale_intrinsics(f["K"], (0, 112, 512, 288), (1280, 720))
        cam = (
            torch.as_tensor(k, device="cuda", dtype=torch.float32),
            float(k[0, 0]) * 0.025 / 1.4 / (RADIUS * (1 + fd)),
            0.025 / 1.4,
        )
        with np.load(root / mode / f"{i:03d}.npz") as entry:
            pred = variants(net, src, distance(masks[i]), r, entry["base"], entry["low"], cam)
        tmp = path.with_suffix(".part.npz")
        np.savez(tmp, **pred)
        tmp.replace(path)


@torch.inference_mode()
def main(mode):
    start = time.monotonic()
    net = restore(ShutterPlate(), PLATES / "fit/net.pt")
    for name in KEYS:
        movie(net, mode, name)
        print(mode, name, round(time.monotonic() - start, 2), flush=True)
    put(MOVIE / (mode + "-plate-time.json"), {"n": N * len(KEYS), "seconds": time.monotonic() - start})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["given", "vda"])
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    main(p.parse_args().mode)
