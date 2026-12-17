"""Stream the two-render candidate to the same full-reference quality worker."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

from route3_ff_motion.camera_report import CODES
from route3_ff_motion.input_aperture_equal import DEST, OUT, SETS, optics
from route3_ff_motion.stability import read
from src.ff_disparity import RADIUS, background_gain

MODULE = "route3_ff_motion.input_aperture_pairs"
SAVE = DEST / "paired"


@torch.inference_mode()
def render(key, base, net):
    from route3_ff_motion.input_aperture_budget import fields
    from route3_ff_motion.input_aperture_eval import blade, read_input, source
    from route3_ff_motion.occlusion_clips import files
    from route3_ff_motion.rack_probe import resize
    from src.ff_input_aperture import discontinuity, dual

    if key in SETS:
        directory = base / key
        q, f, m, scale = optics(key)
        radius = scale["applied_px"]
        strength = RADIUS * scale["gain"]
        ratio = read(OUT / (key + ".json"))
        prior = read(DEST / f"edges/{key}.json")["metrics"]["full"]["dual"][0]
    else:
        directory, q, f, m = source(key)
        radius = background_gain(q, f, m, RADIUS, 8)["native_px"]
        strength = RADIUS
        ratio = read(DEST / f"augmented/{key}.json")
        prior = None
    used = ratio["estimates"]["aug"]["used"]
    frames = np.empty((11, 2, 576, 1024, 3), dtype="uint8")
    seconds = []
    checks = []
    for j, mask, z, adj in fields(q, m):
        bgr = read_input(directory, j)
        if base is not None:
            target = base / f"sequence-{key[-2:]}"
            ref = resize(cv2.imread(str(target / f"{j + 1:05}.png"))[:, :, ::-1])
        else:
            with np.load(files(key)[0] / f"frames/{j:03}.npz") as a:
                ref = resize(a["ref"])
        t = time.monotonic()
        args = (bgr, None, None, mask, z, float(f[j]))
        options = dict(adjacent=adj, strength=strength * 0.8, samples=32, scheme="split")
        full = net(*args, **options)["adaptive"]
        a = time.monotonic()
        comp = net(*args, stop=blade(used), **options)["adaptive"]
        b = time.monotonic()
        weight = discontinuity((z - float(f[j])) * (strength * 0.8), mask, radius * 0.8)
        raw = resize(bgr)[:, :, ::-1]
        output = dual(raw, full, comp, used, weight)
        seconds.append([a - t, b - a, time.monotonic() - t])
        frames[j] = np.stack([ref, output])
        checks.append([np.mean(((y.astype("f") - ref) / 255.0) ** 2, dtype="d") for y in (full, comp, output)])
    db = -10 * np.log10(np.mean(checks, axis=0))
    old = read(DEST / f"quality/{key}.json")
    np.testing.assert_allclose(db[:2], [old[k]["PSNR"] for k in ["S32", "aug"]], rtol=0, atol=1e-4)
    if prior is not None:
        np.testing.assert_allclose(db[2], prior, rtol=0, atol=1e-5)
    return frames, dict(radius=radius, times_median=np.median(seconds[1:], axis=0).tolist(), psnr=db[2])


@torch.inference_mode()
def measure(names):
    from route3_ff_motion.metrics import models, quality

    nets = models()
    batch = np.empty((11, 2, 576, 1024, 3), dtype="uint8")
    for key in names:
        if sys.stdin.buffer.readinto(batch) != batch.nbytes:
            raise RuntimeError("Missing frames in " + key)
        report = quality(batch, nets, ["dual32"])["dual32"]
        info = read(SAVE / (key + "-time.json"))
        np.testing.assert_allclose(report["PSNR"], info["psnr"], rtol=0, atol=0.0001)
        put(SAVE / (key + ".json"), dict(quality=report, **info))
        print(key, round(report["PSNR"], 4), round(report["LPIPS"], 5), flush=True)


def run(base):
    from route3_ff_motion.post_factors import simulator

    SAVE.mkdir(exist_ok=True)
    keys = [k for k in (SETS if base else CODES) if not (SAVE / (k + ".json")).exists()]
    if not keys:
        return
    net = simulator(("adaptive",))
    exe = ROOT.parent / "envs/conda-magicbokeh/bin/python"
    meter = subprocess.Popen([str(exe), "-u", "-m", MODULE, "--meter", *keys], stdin=subprocess.PIPE)
    try:
        with meter.stdin as pipe:
            for k in keys:
                frames, info = render(k, base, net)
                path = SAVE / (k + "-time.json")
                if not path.exists():
                    put(path, info)
                pipe.write(memoryview(frames).cast("B"))
                del frames
    finally:
        rc = meter.wait()
    if rc:
        raise RuntimeError(f"Metric worker exited with {rc}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meter", action="store_true")
    p.add_argument("--folder", type=Path)
    p.add_argument("keys", nargs="*")
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.meter:
        measure(args.keys)
    else:
        run(args.folder)
