"""Stream fixed-focus comparison metrics in the same environment as previous 576p studies."""

import argparse
import json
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
from src.ff_disparity import RADIUS

OUTPUT = DEST / "quality"
MODULE = "route3_ff_motion.input_aperture_quality"
STANDARD = ["ATB", "S32", "rgb", "guided", "aug", "boundary"]
EXTRA = ["raw", "ATB", "S32", "rgb", "guided", "aug", "boundary", "aug_near", "mix"]


def read(f):
    return json.loads(f.read_text())


@torch.inference_mode()
def measure(names, keys):
    from route3_ff_motion.metrics import models, quality

    nets = models()
    methods = EXTRA if keys else STANDARD
    data = np.empty((11, len(methods) + 1, 576, 1024, 3), np.uint8)
    for name in names:
        if sys.stdin.buffer.readinto(data) != data.nbytes:
            raise ValueError("Missing frames at " + name)
        report = quality(data, nets, methods)
        if keys:
            old = read(OUT / f"{name}-metrics.json")["metrics"]["full"]
        else:
            old = read(DEST / f"scored/{name}.json")["metrics"]["full"]
            stable = read(DEST.parent / f"route3-ff-stability-2026-12-17/common/{name}.json")["mean"]["ATB"]
            old["ATB"] = [stable["PSNR"], stable["RM"] * 255]
        for k in methods:
            if k in old:
                np.testing.assert_allclose(old[k][0], report[k]["PSNR"], atol=1.0e-4, rtol=0)
                np.testing.assert_allclose(old[k][1] / 255, report[k]["RM"], atol=1.0e-6, rtol=0)
        print("quality", name, [round(t["LPIPS"], 4) for t in report.values()], flush=True)
        put(OUTPUT / (name + ".json"), report)


@torch.inference_mode()
def clip(name, base, engine, angular, estimator):
    from route3_ff_motion.input_aperture_eval import (
        adjust,
        blade,
        predict,
        read_input,
        source,
    )
    from route3_ff_motion.occlusion_clips import files
    from route3_ff_motion.post_eval import infer
    from route3_ff_motion.rack_probe import SIZE, resize
    from src.ff_rack_near import use_blocker
    from src.ff_subject import distance_at, pair

    if base:
        methods = EXTRA
        directory = base / name
        q, focus, masks, scale = optics(name)
        level = RADIUS * 0.8 * scale["gain"]
        external = np.load(directory / "atb.npy", mmap_mode="r")
        settings = read(OUT / (name + ".json"))["estimates"]
        active, _ = use_blocker(q, masks, focus)
        assert active == read(OUT / (name + "-metrics.json"))["gate"]
    else:
        methods = STANDARD
        directory, q, focus, masks = source(name)
        level = RADIUS * 0.8
        settings = read(DEST / f"observed/{name}.json")["estimates"]
        settings.update(read(DEST / f"augmented/{name}.json")["estimates"])
        settings.update(predict(name, {"boundary": estimator}, directory, q, focus, masks, group="boundary"))
        active = False
    m = np.stack(
        [cv2.resize(a.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0 for a in masks]
    )
    distance = distance_at(m)
    video = np.empty((11, 1 + len(methods), 576, 1024, 3), np.uint8)
    for j in range(11):
        raw = read_input(directory, j)
        fields = raw, m[j], resize(q[j].astype("f") / 255), float(focus[j]), pair(m, j, distance), level
        if base:
            ref = resize(cv2.imread(str(base / f"sequence-{name[-2:]}/{j + 1:05}.png"))[:, :, ::-1])
            atb = external[j]
        else:
            with np.load(files(name)[0] / f"frames/{j:03}.npz") as z:
                ref = resize(z["ref"])
            atb = cv2.imread(str(directory / f"atb/{j + 1:05}.png"))[:, :, ::-1]
        out = dict(raw=resize(raw)[:, :, ::-1], ATB=atb)
        for key in ["S32", *settings]:
            stop = 1.4 if key == "S32" else blade(settings[key]["used"])
            if key == "aug" and active:
                outputs, _ = infer(engine, {"response": angular}, *fields, stop=stop)
                out[key], out["aug_near"] = outputs["S32"], outputs["response"]
            else:
                bgr, mask, depth, f, adj, s = fields
                out[key] = engine(
                    bgr,
                    None,
                    None,
                    mask,
                    depth,
                    f,
                    strength=s,
                    stop=stop,
                    adjacent=adj,
                    samples=32,
                    scheme="split",
                )["adaptive"]
        if base:
            out.setdefault("aug_near", out["aug"])
            out["mix"] = adjust(out["raw"], out["S32"], settings["aug"]["used"])
        video[j] = np.stack([ref, *(out[k] for k in methods)])
        if not base and j == 5 and name in ("tilt-00", "sequence-10", "sequence-09", "tilt-05"):
            rect = {
                "tilt-00": (50, 252),
                "sequence-10": (72, 110),
                "sequence-09": (110, 99),
                "tilt-05": (110, 180),
            }[name]
            x, y0 = rect
            sl = np.s_[y0 : y0 + 248, x : x + 286]
            path = OUTPUT / (name + "-frame6.npz")
            if not path.exists():
                with path.open("xb") as f:
                    np.savez_compressed(
                        f,
                        ref=ref[sl],
                        **{k: a[sl] for k, a in out.items()},
                        x=x,
                        y=y0,
                        context=cv2.resize(out["raw"], (384, 216), interpolation=cv2.INTER_AREA),
                    )
    return video


def run(base):
    from route3_ff_motion.post_factors import DEST as LAST
    from route3_ff_motion.post_factors import simulator
    from route3_ff_motion.render import restore
    from src.ff_aperture_response import Response
    from src.ff_input_aperture import InputAperture

    OUTPUT.mkdir(exist_ok=True)
    (DEST / "boundary").mkdir(exist_ok=True)
    names = [k for k in (SETS if base else CODES) if not (OUTPUT / (k + ".json")).exists()]
    if not names:
        return
    engine = simulator(("adaptive",))
    response = restore(Response(True, normalize=True), LAST / "supervised/angular/net.pt")
    estimator = restore(InputAperture(), DEST / "aug/net.pt") if not base else None
    cmd = [str(ROOT.parent / "envs/conda-magicbokeh/bin/python"), "-u", "-m", MODULE, "--meter"]
    meter = subprocess.Popen([*cmd, *(["--equal"] if base else []), *names], stdin=subprocess.PIPE)
    try:
        with meter.stdin as pipe:
            for name in names:
                t = time.monotonic()
                batch = clip(name, base, engine, response, estimator)
                pipe.write(memoryview(batch).cast("B"))
                print("frames", name, round(time.monotonic() - t, 2), flush=True)
                del batch
    finally:
        code = meter.wait()
    if code:
        raise RuntimeError(f"Quality worker returned {code}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meter", action="store_true")
    p.add_argument("--equal", action="store_true")
    p.add_argument("--folder", type=Path)
    p.add_argument("names", nargs="*")
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.meter:
        measure(args.names, args.equal)
    else:
        run(args.folder)
