"""Examine fixed-focus input optics on existing RGB/guide pairs.

All processed frames are scored, but only small diagnostic crops persist.
For the two newly exposed cases, recreate the rendered RGB in temporary
storage and reuse the corresponding SAM2 and VDA estimates. Never put
scene names, known aperture ratios or output labels into the predictor.
"""

import argparse
import math
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.camera_report import CODES, FOUR, tidy
from route3_ff_motion.input_aperture_train import DEST, models
from route3_ff_motion.movies import load_assets
from route3_ff_motion.occlusion_clips import files
from route3_ff_motion.post_eval import infer
from route3_ff_motion.post_factors import DEST as LAST
from route3_ff_motion.post_factors import simulator
from route3_ff_motion.post_video import CASES, controls, inputs
from route3_ff_motion.rack_atb import POLE
from route3_ff_motion.rack_probe import SIZE, measure, pole_masks, resize, stats, zones
from route3_ff_motion.rack_stress import stage
from route3_ff_motion.render import restore
from route3_ff_motion.scene import expose, shift
from route3_ff_motion.stability import HOME, read
from src.ff_aperture_response import Response
from src.ff_disparity import RADIUS
from src.ff_input_aperture import InputAperture, estimate, patches
from src.ff_motion import byte, linear, srgb
from src.ff_rack_near import use_blocker
from src.ff_subject import distance_at, pair

ORDINARY = [code for code in CODES if code not in POLE]
FOCUS_REAL = (*FOUR, "dog-agility")


def read_input(folder, j):
    frame = cv2.imread(str(folder / f"input/{j + 1:05d}.png"))
    if frame is None:
        raise FileNotFoundError(folder)
    return frame


def source(code, temp=None):
    if code in CASES:
        q, f, m = controls(code)
        folder = temp / code
    else:
        root, folder, _, _ = files(code)
        with np.load(folder / "input/controls.npz") as z, np.load(root / "track.npz") as t:
            q, f, m = z["q"], z["focus"], t["masks"]
    assert q.shape == m.shape and q.shape[1:] == (720, 1280)
    return folder, q, f, m


@torch.inference_mode()
def predict(code, nets, folder, q, f, m, *, group="observed", strength=RADIUS):
    start = time.monotonic()
    ids = np.rint(np.linspace(0, len(q) - 1, min(11, len(q)))).astype(int)
    data = [patches(read_input(folder, j)[:, :, ::-1], m[j], q[j], float(f[j]), strength) for j in ids]
    result = {k: estimate(net, data, boundary=k == "boundary") for k, net in nets.items()}
    row = dict(estimates=result, indices=(ids + 1).tolist(), count=len(q), seconds=time.monotonic() - start)
    path = DEST / group / (code + ".json")
    if path.exists():
        assert read(path)["estimates"] == result
    else:
        put(path, row)
    print(
        code,
        "radius/remaining",
        [(round(v["ratio"], 3), round(v["remaining"], 3)) for v in result.values()],
        flush=True,
    )
    return result


def blade(used):
    remaining = math.sqrt(1 - used)
    return 1.4 / remaining if remaining > 0 else math.inf


def adjust(src, old, used):
    a = linear(src.astype("f") / 255)
    b = linear(old.astype("f") / 255)
    return byte(srgb(a * used + b * (1 - used)))


def lens(model, response, bgr, m, q, f, adj, exposure):
    out, _ = infer(model, response, bgr, m, q, f, adj, 0.8 * RADIUS, stop=blade(exposure))
    return out


def load_clip(code):
    return "sequence-" + code[-2:] if code in CASES else code


def panels(code, j, visible, ref, center):
    if j not in [0, 5, 10] or center is None:
        return
    folder = DEST / "images"
    stored = folder / f"{code}-{j + 1:02}.npz"
    if stored.exists():
        return
    region = np.s_[128:448, center - 126 : center + 126]
    keys = ("raw", "S32", "guided", "mix", "guided_near", "near")
    crops = {k: visible[k][region] for k in keys}
    if code in CASES:
        with np.load(LAST / f"video/{code}-{j + 1:02}.npz") as old:
            for k, orig in [("raw", "input"), ("S32", "S32"), ("near", "supervised_angular")]:
                np.testing.assert_array_equal(crops[k], old[orig])
            np.testing.assert_array_equal(ref[region], old["ref"])
            crops["ATB"] = old["ATB"]
    else:
        crops["ATB"] = cv2.imread(str(files(code)[1] / f"atb/{j + 1:05}.png"))[region][:, :, ::-1]
    with stored.open("xb") as out:
        np.savez_compressed(
            out,
            ref=ref[region],
            context=cv2.resize(visible["raw"], (384, 216), interpolation=cv2.INTER_AREA),
            x=center - 126,
            **crops,
        )


def evaluate(code, sources, estimated, model, angular):
    start = time.monotonic()
    root, q, focus, mask = sources
    assert len(q) == 11
    active, _ = use_blocker(q, mask, focus)
    extra = {"near": angular} if active else {}
    name = load_clip(code)
    target = files(name)[0]
    center = None
    if name in POLE:
        row = read(target / "scene.json")
        fg, canvas, bar = load_assets(row)
        motion = np.array(row["velocity"])
        center = round(0.8 * row["pole_x"])
    masks = np.stack(
        [cv2.resize(a.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0 for a in mask]
    )
    dist = distance_at(masks)
    rows = []
    last = None
    for j in range(len(q)):
        bgr = read_input(root, j)
        args = bgr, masks[j], resize(q[j].astype("f") / 255), float(focus[j]), pair(masks, j, dist)
        old = lens(model, extra, *args, 0.0)
        vis = dict(raw=resize(bgr)[:, :, ::-1], S32=old["S32"], near=old.get("near", old["S32"]))
        for k in estimated:
            used = estimated[k]["used"]
            now = lens(model, extra if k == "guided" else {}, *args, used)
            vis[k] = now["S32"]
            if k == "guided":
                vis["guided_near"] = now.get("near", now["S32"])
                vis["mix"] = adjust(vis["raw"], vis["S32"], used)
        with np.load(target / f"frames/{j:03}.npz") as z:
            ref = resize(z["ref"])
            region = zones(z["subject"].astype("f"))
        if center is not None:
            obj = shift(fg, motion, j - 5)
            _, _, subject = expose(obj, canvas[80:800, 192:1472], motion * row["fraction"], (0, 0), 0)
            region.update(
                {
                    k: d
                    for k, d in pole_masks(bar, subject[..., 3]).items()
                    if k in ("near_edge", "over_subject", "over_far")
                }
            )
        items, last = measure(vis, ref, region, last)
        rows.append(items)
        panels(code, j, vis, ref, center)
    metrics = stats(rows, list(vis))
    if code in CASES:
        prior = read(LAST / f"video/{code}.json")
        assert prior["gate"] == active
        for old, actual in (("input", "raw"), ("S32", "S32"), ("auto_supervised_angular", "near")):
            for zone in ["full", "near_edge"]:
                np.testing.assert_allclose(
                    metrics[zone][actual], prior["metrics"][zone][old], rtol=0, atol=1e-5
                )
    else:
        prior = read(HOME / f"common/{code}.json")
        np.testing.assert_allclose(metrics["full"]["S32"][0], prior["mean"]["S32"]["PSNR"], rtol=0, atol=1e-4)
    print(code, "dB", tidy(metrics["full"]), flush=True)
    put(
        DEST / f"scored/{code}.json",
        dict(
            n=len(q),
            active=active,
            metrics=metrics,
            keys=list(vis),
            seconds=time.monotonic() - start,
            totals={k: np.sum([y[k] for y in rows], 0).tolist() for k in rows[0]},
            details=rows,
        ),
    )


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("estimate", "bars", "other"))
    args = cli.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    for k in ("observed", "scored", "images"):
        (DEST / k).mkdir(exist_ok=True)
    nets = models()
    if args.mode == "estimate":
        for code in [*POLE, *FOCUS_REAL, *ORDINARY]:
            predict(code, nets, *source(code))
        return
    if args.mode == "other":
        aug = restore(InputAperture(), DEST / "aug/net.pt")
        (DEST / "augmented").mkdir(exist_ok=True)
        for code in [*POLE, *FOCUS_REAL]:
            predict(code, {"aug": aug}, *source(code), group="augmented")
    model = simulator(("adaptive",))
    angular = restore(Response(True, normalize=True), LAST / "supervised/angular/net.pt")
    group = ORDINARY if args.mode == "other" else [*POLE, *CASES]
    todo = [s for s in group if not (DEST / "scored" / (s + ".json")).exists()]
    disk = Path("/dev/shm")
    if not disk.is_dir() or shutil.disk_usage(disk).free < 2**30:
        disk = DEST
    with tempfile.TemporaryDirectory(dir=disk, prefix="source-blur-") as temp:
        root = Path(temp)
        with ThreadPoolExecutor(4) as pool:
            jobs = {k: pool.submit(stage, k, root, generator=inputs) for k in todo if k in CASES}
            for code in todo:
                if code in jobs:
                    jobs[code].result()
                fields = source(code, root)
                estimated = predict(code, nets, *fields)
                if args.mode == "other":
                    estimated.update(predict(code, {"aug": aug}, *fields, group="augmented"))
                evaluate(code, fields, estimated, model, angular)


if __name__ == "__main__":
    main()
