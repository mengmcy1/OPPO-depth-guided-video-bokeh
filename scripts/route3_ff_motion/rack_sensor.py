"""Does matching an area pixel's variance matter after lens integration?

Keep all surfaces, visibility and pupil positions fixed. Stream the reference
and the three predictions to the same external scorer as the original run.
"""

import argparse
import subprocess
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

from route3_ff_motion.camera_report import CODES, R3
from route3_ff_motion.rack_atb import CONTROL_RADIUS, OUT, PAN, REAL, path_specs
from route3_ff_motion.rack_footprint import DEST
from route3_ff_motion.rack_quality import pan_reference, scorer
from src.ff_disparity import RADIUS
from src.ff_near import NearLayer
from src.ff_rack import transport
from src.ff_rack_near import use_blocker
from src.ff_shutter import ShutterPlate

METHODS = ["auto", "auto_pull", "moment"]


def views(scene, focus):
    from route3_ff_motion.rack_probe import (
        colors,
    )

    original = transport(scene, focus, methods=("forward", "pull"))
    new = transport(scene, focus, footprint="moment")["forward"]
    return {"auto": colors(original["forward"]), "auto_pull": colors(original["pull"]), "moment": colors(new)}


def evaluate(code, nets):
    from route3_ff_flicker import correspondence, luma

    from route3_ff_motion.movies import load_assets
    from route3_ff_motion.rack_probe import (
        SIZE,
        ground_truth,
        measure,
        resize,
        stats,
        zones,
    )
    from route3_ff_motion.rack_video import predict
    from route3_ff_motion.scores import full_measure
    from route3_ff_motion.stability import read
    from route3_ff_motion.validation import check_annotation
    from src.ff_alpha import distance

    src, q, f, m, focus, t, _ = path_specs(code, "profile")
    enabled, _ = use_blocker(q, m, f)
    synthetic = code not in REAL
    if synthetic:
        row = read(src / "scene.json")
        row["k"] = CONTROL_RADIUS
        assets = load_assets(row)
        reference = pan_reference if code in PAN else ground_truth
        clip = np.empty((len(q), 1 + len(METHODS), 576, 1024, 3), np.uint8)
    else:
        reference_log = read(OUT / f"blocker/real/{code}.json")["frames"]
    previous = last = None
    logs = []
    for j in range(len(q)):
        raw = cv2.imread(str(src / f"input/{j + 1:05d}.png"))
        img = resize(raw)
        d = resize(q[j].astype("f") / 255)
        mask = cv2.resize(m[j].astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
        scene = predict(nets[0], img, mask, d, float(f[j]), RADIUS * 0.8, blocker=nets[1] if enabled else None)
        images = views(scene, float(focus[j]))
        if synthetic:
            old, gold, alpha = reference(row, assets, j, float(t[j]))
            np.testing.assert_array_equal(old, raw[:, :, ::-1])
            values, previous = measure(images, gold, zones(alpha), previous)
            clip[j] = np.stack([gold, *images.values()])
        else:
            label, _ = check_annotation(code, j + 1)
            target = cv2.resize(label.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
            rgb = img[:, :, ::-1].copy()
            light = luma(rgb)
            flow = correspondence(last, light) if j else None
            values, previous = full_measure(rgb, distance(target), images, previous, flow)
            last = light
            if j:
                ref = reference_log[j]["hf"]["diagnostic"]["net" if enabled else "plain"]
                np.testing.assert_allclose(values["auto"]["temporal"], ref["temporal"], atol=0.00001, rtol=0)
        logs.append(values)
    if synthetic:
        areas = stats(logs, METHODS)
        old = read(OUT / f"quality/{code}.json")
        assert old["auto"] == enabled
        for name, a in areas.items():
            for k in METHODS[:2]:
                np.testing.assert_allclose(a[k], old["zones"][name][k], atol=0.0001, rtol=0)
        sums = {area: np.sum([v[area] for v in logs], axis=0).tolist() for area in logs[0]}
        dest = DEST / f"{code}-areas.json"
        if dest.exists():
            assert read(dest)["totals"] == sums
        else:
            put(dest, dict(keys=METHODS, auto=enabled, zones=areas, totals=sums))
        return clip
    score = {
        k: [
            float(np.mean([frame[k][m] for frame in logs[skip:]]))
            for m, skip in (("core", 0), ("far", 0), ("temporal", 1))
        ]
        for k in METHODS
    }
    put(DEST / f"{code}.json", dict(keys=METHODS, auto=enabled, n=len(q), scores=score, details=logs))
    print(code, "real", score, flush=True)


def pole(nets):
    from route3_ff_motion.camera import Clip
    from route3_ff_motion.rack_video import predict
    from route3_ff_motion.rail import panels
    from route3_ff_motion.stability import PREVIOUS, read

    clip = Clip("libby")
    crops = []
    for row in read(PREVIOUS / "rail.json")["frames"]:
        i, x, y = (row[k] for k in ("j", "x", "y"))
        bgr, mask, q, f, _ = clip.frame(i - 1)
        scene = predict(nets[0], bgr, mask, q, f, clip.strength, blocker=nets[1])
        images = {"raw": bgr[:, :, ::-1], **views(scene, f)}
        crops.append({k: v[y : y + 85, x - 20 : x + 21].copy() for k, v in images.items()})
    result = panels(crops)
    before = read(OUT / "fixed/libby.json")["post"]
    np.testing.assert_allclose(result["auto"]["centre"], before["net"]["centre"], atol=0.00001)
    put(DEST / "fixed-pole.json", result)


@torch.inference_mode()
def run(codes):
    from route3_ff_motion.rack_video import NEAR_WEIGHTS
    from route3_ff_motion.render import restore

    assert all(c in CODES + REAL for c in codes)
    models = restore(ShutterPlate(), R3 / "shutter/plates/fit/net.pt"), restore(NearLayer(), NEAR_WEIGHTS)
    pending = [c for c in codes if not (DEST / f"{c}.json").exists()]
    synthetic = [c for c in pending if c in CODES]
    if synthetic:
        with subprocess.Popen(
            [
                str(ROOT.parent / "envs/conda-magicbokeh/bin/python"),
                "-u",
                "-m",
                "route3_ff_motion.rack_sensor",
                "--score",
                *synthetic,
            ],
            stdin=subprocess.PIPE,
        ) as meter:
            with meter.stdin as stream:
                for code in synthetic:
                    start = time.monotonic()
                    clip = evaluate(code, models)
                    stream.write(memoryview(clip).cast("B"))
                    del clip
                    print(code, "seconds", round(time.monotonic() - start, 2), flush=True)
        if meter.returncode:
            raise RuntimeError(f"Scoring stopped with {meter.returncode}")
    if "libby" in codes and not (DEST / "fixed-pole.json").exists():
        pole(models)
    for code in pending:
        if code in REAL:
            evaluate(code, models)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--score", action="store_true")
    p.add_argument("codes", nargs="*")
    args = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    DEST.mkdir(exist_ok=True)
    if args.score:
        scorer(args.codes, dest=DEST, methods=METHODS)
    else:
        run(args.codes or CODES + REAL)
