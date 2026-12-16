"""Transfer of the new rear field to fixed videos, with identical R1 endpoints."""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import OUT, origin, put
from route3_ff_controlled import RADIUS

from route3_ff_motion.cache import CODES, RUN
from route3_ff_motion.guard import pixels
from route3_ff_motion.movie_inputs import KEYS, MOVIE
from route3_ff_motion.new import NEW, POINTS
from route3_ff_motion.occlusion import DEST
from route3_ff_motion.plate import tensor
from route3_ff_motion.render import restore
from route3_ff_motion.tilt import KEYS as TILTED
from route3_ff_motion.tilt import TILT
from src.ff_detail import crop_scale_intrinsics
from src.ff_plate_optics import joint_lens
from src.ff_rear import RearField
from src.ff_shutter import ShutterPlate, motion_blend
from src.ff_subject import distance_at, pair


def files(code):
    if code in KEYS:
        root = MOVIE / code
        return root, root, root / "vda", root / "vda/occlusion"
    if code in TILTED:
        root = TILT / code
        return root, root, root / "joint-vda", root / "joint-vda/occlusion"
    if code == "horse":
        root = RUN / code
        return root, root, root / "joint-horse", DEST / code
    if code in POINTS:
        root = NEW / code
        return root, root, RUN / "guard" / code, DEST / code
    return origin(code), OUT / code, RUN / "guard" / code, DEST / code


def render(code, nets):
    plate, head = nets
    root, source, cache, folder = files(code)
    masks = np.load(root / "track.npz")["masks"]
    with np.load(source / "input/controls.npz") as item:
        q = item["q"]
        fd = item["focus"]
    distance = distance_at(masks)
    folder.mkdir(parents=True, exist_ok=True)
    for i, m in enumerate(masks):
        name = f"{i + 1 if code in CODES or code in POINTS else i:03}.npz"
        out = folder / name
        if out.exists():
            continue
        src = cv2.imread(str(source / f"input/{i + 1:05d}.png"))[:, :, ::-1].copy()
        with np.load(root / "gaussians" / f"{i:06}.npz") as item:
            k = crop_scale_intrinsics(item["K"], (0, 112, 512, 288), (1280, 720))
        with np.load(cache / name) as f:
            low = tensor(f["low"]) / 255
        r = tensor((q[i].astype("f") / 255.0 - float(fd[i])) * RADIUS)
        cam = (
            torch.as_tensor(k, device="cuda", dtype=torch.float32),
            float(k[0, 0]) * 0.025 / 1.4 / (RADIUS * (1 + float(fd[i]))),
            0.025 / 1.4,
        )
        d = tensor(distance(i))
        raw = tensor(src) / 255
        adjacent = pair(masks, i, distance)
        if adjacent is not None:
            adjacent = (tensor(adjacent[0]), tensor(adjacent[1]), adjacent[2])
        results = {}
        for mode in ("copy", "soft", "discrete"):
            first, second = joint_lens(
                plate,
                raw,
                d,
                r,
                low,
                camera=cam,
                prune=True,
                rear_field=None if mode == "copy" else head,
                discrete=mode == "discrete",
            )
            merged = motion_blend(first, second, raw, d, adjacent)
            if not torch.isfinite(merged).all():
                raise ValueError(code)
            results[mode] = pixels(merged)[0]
        tmp = out.with_suffix(".part.npz")
        np.savez(tmp, **results)
        tmp.replace(out)


@torch.inference_mode()
def main(scope):
    start = time.monotonic()
    nets = (restore(ShutterPlate(), RUN / "shutter/plates/fit/net.pt"), restore(RearField(), DEST / "rear.pt"))
    codes = {"old": CODES + ["horse"], "extra": list(POINTS), "flat": KEYS, "tilted": TILTED}[scope]
    for code in codes:
        render(code, nets)
        print(code, round(time.monotonic() - start, 2), flush=True)
    put(DEST / (scope + "-time.json"), {"seconds": time.monotonic() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=["old", "extra", "flat", "tilted"])
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    main(parser.parse_args().scope)
