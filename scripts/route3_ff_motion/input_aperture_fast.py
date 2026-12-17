"""One-pass emitter for supervised aperture control. Preserve chronological input."""

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

from route3_ff_motion.camera_report import CODES
from route3_ff_motion.input_aperture_equal import DEST, SETS, optics
from route3_ff_motion.input_aperture_integer import region, replay
from route3_ff_motion.input_aperture_moving import camera
from route3_ff_motion.moving_source import CODES as MOVING
from route3_ff_motion.stability import read
from src.ff_disparity import RADIUS, background_gain

SAVE = DEST / "single"
MODULE = "route3_ff_motion.input_aperture_fast"


@torch.inference_mode()
def sample(key, base, net):
    from route3_ff_motion.input_aperture_budget import fields
    from route3_ff_motion.input_aperture_equal import row
    from route3_ff_motion.input_aperture_eval import read_input, source
    from route3_ff_motion.movies import load_assets
    from route3_ff_motion.moving_source import planes
    from route3_ff_motion.occlusion_clips import files
    from route3_ff_motion.rack_probe import measure, resize, stats
    from src.ff_input_aperture import adjusted, discontinuity, single

    definition = None
    if key in CODES:
        folder, q, f, m = source(key)
        radius = background_gain(q, f, m, RADIUS, 8)["native_px"]
        strength = RADIUS
        statsdir = "augmented"
    else:
        folder = base / key
        q, f, m, detail = optics(key) if key in SETS else camera(key)
        radius = detail["applied_px"]
        strength = RADIUS * detail["gain"]
        if key in MOVING:
            if not folder.exists():
                replay(key, base)
            statsdir = "moving"
            definition = planes(key)
        else:
            statsdir = "equal"
            scene = row(key)
            definition = (load_assets(scene)[-1], scene["pole_x"])
    used = read(DEST / statsdir / (key + ".json"))["estimates"]["aug"]["used"]
    sequence = np.empty((11, 2, 576, 1024, 3), dtype="uint8")
    observations = []
    seconds = []
    previous = None
    for j, mask, z, adj in fields(q, m):
        src = read_input(folder, j)
        raw = resize(src)[:, :, ::-1]
        if definition is None:
            with np.load(files(key)[0] / f"frames/{j:03}.npz") as a:
                ref = resize(a["ref"])
            areas = {"full": np.ones_like(z)}
        else:
            ref, areas, cx = region(key, base if key in SETS else folder, j, definition)
        start = time.monotonic()
        anchor = float(f[j])
        gate = discontinuity((z - anchor) * (strength * 0.8), mask, radius * 0.8)
        d = adjusted(z, anchor, used, gate)
        v = net(
            src, None, None, mask, d, anchor, adjacent=adj, strength=strength * 0.8, samples=32, scheme="split"
        )["adaptive"]
        pred = single(raw, v, used, gate)
        seconds.append(time.monotonic() - start)
        sequence[j] = np.stack([ref, pred])
        metric, previous = measure({"raw": raw, "single": pred}, ref, areas, previous)
        observations.append(metric)
        if j == 5 and key in MOVING:
            strip = np.s_[134:434, cx - 112 : cx + 112]
            with np.load(DEST / f"moving/{key}-06.npz") as old:
                np.testing.assert_array_equal(old["raw"], raw[strip])
                np.testing.assert_array_equal(old["ref"], ref[strip])
            out = SAVE / (key + "-f06.npz")
            if not out.exists():
                with out.open("xb") as file:
                    np.savez_compressed(file, single=pred[strip])
    keys = ["raw", "single"]
    m = stats(observations, keys)
    if key in SETS:
        old = read(DEST / f"localized/{key}.json")
        for area in ("full", "near_edge"):
            np.testing.assert_allclose(m[area]["single"], old["metrics"][area]["local"], atol=1.0e-5, rtol=0)
    if key in MOVING:
        old = read(DEST / f"moving/{key}-scores.json")
        for area in ("full", "near_edge"):
            np.testing.assert_allclose(m[area]["raw"], old["metrics"][area]["raw"], atol=1.0e-5, rtol=0)
    d = dict(
        metrics=m,
        keys=keys,
        median_s=float(np.median(seconds[1:])),
        radius=radius,
        totals={k: np.sum([a[k] for a in observations], 0).tolist() for k in observations[0]},
    )
    return sequence, d


@torch.inference_mode()
def meter(keys, temp):
    from route3_ff_motion.metrics import models, quality

    nets = models()
    clip = np.empty((11, 2, 576, 1024, 3), dtype="uint8")
    for key in keys:
        if sys.stdin.buffer.readinto(clip) != clip.nbytes:
            raise RuntimeError("Clip ended early " + key)
        r = read(temp / (key + ".json"))
        d = quality(clip, nets, ["single"])["single"]
        np.testing.assert_allclose(d["PSNR"], r["metrics"]["full"]["single"][0], rtol=0, atol=0.0001)
        put(SAVE / (key + ".json"), dict(**r, quality=d))
        print(key, round(d["PSNR"], 4), round(d["LPIPS"], 5), round(r["median_s"], 3), flush=True)


def run(base):
    from route3_ff_motion.post_factors import simulator

    SAVE.mkdir(exist_ok=True)
    items = (SETS + MOVING) if base else CODES
    todo = [key for key in items if not (SAVE / (key + ".json")).exists()]
    if not todo:
        return
    net = simulator(("adaptive",))
    with tempfile.TemporaryDirectory(dir=SAVE) as folder:
        exe = ROOT.parent / "envs/conda-magicbokeh/bin/python"
        child = subprocess.Popen(
            [str(exe), "-u", "-m", MODULE, "--meter", folder, *todo], stdin=subprocess.PIPE
        )
        try:
            with child.stdin as pipe:
                for key in todo:
                    frames, meta = sample(key, base, net)
                    put(Path(folder) / (key + ".json"), meta)
                    pipe.write(memoryview(frames).cast("B"))
                    del frames
        finally:
            code = child.wait()
        if code:
            raise RuntimeError(f"Metric worker exited with {code}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meter", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("cases", nargs="*")
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.meter:
        meter(args.cases, args.meter)
    else:
        run(args.folder)
