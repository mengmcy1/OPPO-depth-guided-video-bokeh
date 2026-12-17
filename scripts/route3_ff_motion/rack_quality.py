"""The common 27-clip focus-pull evaluation, including background pans.

Every method sees the same requested trajectory. Real frame labels and
clean layer assets are isolated from inference. The registered original
focus study and the paired layer-order interventions are scored separately.
"""

import argparse
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

from route3_ff_motion.camera_report import CODES
from route3_ff_motion.rack_atb import (
    CONTROL_RADIUS,
    OUT,
    PAN,
    external,
    load,
    path_specs,
    scratch,
    source,
)
from src.ff_disparity import RADIUS
from src.ff_rack_near import use_blocker

DEST = OUT / "quality"
N = 11
METHODS = ["ATB", "two", "three", "auto", "auto_pull"]


def pan_reference(row, assets, j, amount, *, samples=256):
    """Both moving planes see the same time and lens position.

    Sum the premultiplied foreground radiance over time first. To retain
    occlusion correlation, pack the shutter samples of opacity and background
    into channels. The full set of samples stays paired until after compositing.
    """
    from torch.nn import functional as F

    from route3_ff_motion.movies import H, W
    from route3_ff_motion.rack_probe import colors, resize
    from route3_ff_motion.scene import shift
    from src.ff_motion import byte, srgb

    assert row["kind"] == "pan" and samples > 0 and not samples % 2
    fg, canvas, bar = assets
    assert bar is None
    center = j - (N - 1) / 2
    vf, vb = np.asarray(row["velocity"]), np.asarray(row["bg_velocity"])
    fg = shift(fg, vf, center)
    bg = shift(canvas, vb, center)[80 : 80 + H, 192 : 192 + W].copy()
    vf = vf * row["fraction"]
    vb = vb * row["fraction"]
    count = max(9, 2 * math.ceil(0.7 * max(np.linalg.norm(vf), np.linalg.norm(vb))) + 1)
    sharp = np.zeros_like(bg)
    mean = np.zeros_like(fg)
    alpha = []
    backing = []
    for i in range(count):
        time_index = (i + 0.5) / count - 0.5
        f = shift(fg, vf, time_index)
        b = shift(bg, vb, time_index)
        sharp += f[..., :3] + (1 - f[..., 3:]) * b
        mean += f
        alpha.append(f[..., 3])
        backing.append(b)
    sharp /= count
    mean /= count
    front = torch.as_tensor(
        np.concatenate([mean[..., :3].transpose(2, 0, 1), np.stack(alpha)], 0), device="cuda"
    )
    rear = torch.as_tensor(np.stack(backing).transpose(0, 3, 1, 2).copy(), device="cuda").flatten(0, 1)
    y, x = torch.meshgrid(torch.arange(H, device="cuda"), torch.arange(W, device="cuda"), indexing="ij")
    cam = torch.stack((x, y), -1).float()
    scale = cam.new_tensor([2 / (W - 1), 2 / (H - 1)])
    i = torch.arange(samples // 2, device="cuda", dtype=torch.float64)
    angle = i * (math.pi * (3 - math.sqrt(5.0)))
    r = ((i + 0.5) / (samples // 2)).sqrt()
    uv = torch.stack((r * angle.cos(), r * angle.sin()), -1).float()
    coords = torch.stack((uv, -uv), 1).reshape(-1, 1, 1, 2)
    k = row["k"]
    out = front.new_zeros((3, H, W))

    def query(tensor, u, delta):
        if delta == 0:
            return tensor[None].expand(len(u), -1, -1, -1)
        return F.grid_sample(
            tensor[None].expand(len(u), -1, -1, -1),
            (cam + u * delta) * scale - 1,
            align_corners=True,
            padding_mode="border",
        )

    for p in coords.split(4):
        a = query(front, p, k * amount)
        b = query(rear, p, k * (amount - 1)).unflatten(1, (count, 3))
        scene = a[:, :3] + ((1 - a[:, 3:, None]) * b).mean(1)
        out += scene.sum(0)
        del a, b, scene
    return byte(srgb(sharp)), resize(colors(out.permute(1, 2, 0) / samples)), mean[..., 3]


@torch.inference_mode()
def validate_pan():
    from route3_ff_motion.movies import load_assets
    from route3_ff_motion.rack_probe import resize

    logs = []
    for code in PAN:
        src = source(code)
        row = json.loads((src / "scene.json").read_text())
        assets = load_assets(row)
        raw, gold, a = pan_reference(row, assets, 5, 0.0)
        with np.load(src / "frames/005.npz") as z:
            np.testing.assert_array_equal(raw, z["raw"])
            np.testing.assert_array_equal(a.astype("float16"), z["subject"])
            err = resize(z["ref"]).astype("f") - gold
        rms = float(np.sqrt(np.mean(err**2)))
        assert rms < 1.0
        print(code, "anchored", rms, flush=True)
        logs.append(dict(code=code, rms_original=rms))
    row["k"] = CONTROL_RADIUS
    _, v, _ = pan_reference(row, assets, 5, 0.5)
    _, w, _ = pan_reference(row, assets, 5, 0.5, samples=512)
    rms = float(np.sqrt(np.mean((v.astype("f") - w) ** 2)))
    assert rms < 1.0
    put(DEST / "pans-check.json", dict(original=logs, convergence_last=rms))
    print("midpoint convergence", rms, flush=True)


@torch.inference_mode()
def scorer(codes, *, dest=DEST, methods=METHODS):
    from route3_ff_motion.metrics import models, quality

    nets = models()
    batch = np.empty((N, 1 + len(methods), 576, 1024, 3), np.uint8)
    for code in codes:
        if sys.stdin.buffer.readinto(batch) != batch.nbytes:
            raise RuntimeError("Video input interrupted before " + code)
        summary = quality(batch, nets, methods)
        area = json.loads((dest / (code + "-areas.json")).read_text())
        for name in methods:
            psnr, rm = area["zones"]["full"][name]
            np.testing.assert_allclose(summary[name]["PSNR"], psnr, atol=0.001, rtol=0)
            np.testing.assert_allclose(summary[name]["RM"], rm / 255.0, atol=1e-6, rtol=0)
        put(dest / (code + ".json"), dict(mean=summary, **area))
        print(code, "quality", [round(v["PSNR"], 3) for v in summary.values()], flush=True)


def verify(code, values):
    """Separate replay check, including the actual full-resolution focus controls."""
    if code in PAN:
        return
    base = json.loads((OUT / "blocker/profile" / (code + ".json")).read_text())
    atb = json.loads((OUT / "atb-profile" / (code + ".json")).read_text())
    for name, ref in (("two", "plain"), ("three", "net"), ("ATB", "ATB")):
        record = atb if name == "ATB" else base
        previous = record["scores"]["full"]["full"][ref]
        np.testing.assert_allclose(values["full"][name], previous, atol=1.0e-4, rtol=0)


def frame_row(ims, rect):
    x, y, w, h = rect
    return np.hstack([im[y : y + h, x : x + w] for im in ims])


def snapshots(code, j, raw, truth, frames, subject):
    if j not in (0, 5, 10):
        return
    if code not in ("sequence-05", "sequence-10", "sequence-07", "sequence-11", "sequence-15", "tilt-10"):
        return
    from route3_ff_motion.rack_probe import resize
    from src.ff_alpha import distance

    # For inspection only. In pole cases keep the crop centred on the bar.
    if code in ("sequence-07", "sequence-11", "sequence-15"):
        x = round(0.8 * json.loads((source(code) / "scene.json").read_text())["pole_x"])
        rect = (x - 89, 108, 178, 360)
    else:
        m = resize((abs(distance(subject > 0.5)) <= 6).astype("f"))
        error = ((frames["auto"].astype("f") - truth) ** 2).mean(-1) * m
        y, x = np.unravel_index(cv2.boxFilter(error, -1, (178, 232)).argmax(), error.shape)
        rect = (int(np.clip(x - 89, 0, 846)), int(np.clip(y - 116, 0, 344)), 178, 232)
    out = DEST / f"{code}-{j + 1:02d}.png"
    views = [resize(raw), truth, frames["ATB"], frames["two"], frames["auto"], frames["auto_pull"]]
    if not out.exists():
        assert cv2.imwrite(str(out), frame_row(views, rect)[:, :, ::-1])


@torch.inference_mode()
def evaluate(code, folder, models):
    from route3_ff_motion.movies import load_assets
    from route3_ff_motion.rack_probe import (
        SIZE,
        colors,
        ground_truth,
        measure,
        resize,
        stats,
        zones,
    )
    from route3_ff_motion.rack_video import predict
    from src.ff_rack import transport

    src, q, f, m, focus, t, meta = path_specs(code, "profile")
    frames, atb_meta = load(folder, code)
    np.testing.assert_array_equal(atb_meta["focus"], focus)
    enabled, sizes = use_blocker(q, m, f)
    row = json.loads((src / "scene.json").read_text())
    row["k"] = CONTROL_RADIUS
    assets = load_assets(row)
    clip = np.empty((N, len(METHODS) + 1, 576, 1024, 3), dtype=np.uint8)
    logs = []
    groups = defaultdict(list)
    old = None
    for j in range(N):
        raw = cv2.imread(str(src / f"input/{j + 1:05d}.png"))
        bgr = resize(raw)
        d = resize(q[j].astype("f") / 255)
        mask = cv2.resize(m[j].astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
        views = {"ATB": frames[j]}
        for name, extra in (("two", None), ("three", models[1])):
            scene = predict(models[0], bgr, mask, d, float(f[j]), RADIUS * 0.8, blocker=extra)
            active = enabled == (name == "three")
            y = transport(scene, float(focus[j]), methods=("forward", "pull") if active else ("forward",))
            views[name] = colors(y["forward"])
            if active:
                lookup = colors(y["pull"])
        views["auto"] = views["three" if enabled else "two"]
        views["auto_pull"] = lookup
        assert list(views) == METHODS
        reference = pan_reference if code in PAN else ground_truth
        original, truth, a = reference(row, assets, j, float(t[j]))
        np.testing.assert_array_equal(original, raw[:, :, ::-1])
        snapshots(code, j, original, truth, views, a)
        fields = zones(a)
        values, old = measure(views, truth, fields, old)
        phase = "start" if t[j] == 0 else "end" if t[j] == 1 else "move"
        groups[phase].append(values)
        logs.append(values)
        clip[j] = np.stack((truth, *views.values()))
    zones_all = stats(logs, METHODS)
    verify(code, zones_all)
    values = dict(
        camera=meta,
        auto=enabled,
        crossing=sizes,
        keys=METHODS,
        zones=zones_all,
        phases={k: stats(v, METHODS) for k, v in groups.items()},
        totals={area: np.sum([v[area] for v in logs], axis=0).tolist() for area in logs[0]},
    )
    target = DEST / (code + "-areas.json")
    if not target.exists():
        put(target, values)
    else:
        original = json.loads(target.read_text())
        for key, zone in original["totals"].items():
            np.testing.assert_allclose(zone, values["totals"][key], rtol=1.0e-7)
    return clip


def run(codes):
    from route3_ff_motion.camera_report import R3
    from route3_ff_motion.rack_video import NEAR_WEIGHTS
    from route3_ff_motion.render import restore
    from src.ff_near import NearLayer
    from src.ff_shutter import ShutterPlate

    selected = [c for c in codes if not (DEST / (c + ".json")).exists()]
    if not selected:
        return
    assert all(c in CODES for c in selected)
    if not (DEST / "pans-check.json").exists():
        validate_pan()
        torch.cuda.empty_cache()
    with scratch(selected) as name:
        folder = Path(name)
        external(selected, folder, "profile")
        models = restore(ShutterPlate(), R3 / "shutter/plates/fit/net.pt"), restore(NearLayer(), NEAR_WEIGHTS)
        meter = subprocess.Popen(
            [
                str(ROOT.parent / "envs/conda-magicbokeh/bin/python"),
                "-u",
                "-m",
                "route3_ff_motion.rack_quality",
                "--score",
                *selected,
            ],
            stdin=subprocess.PIPE,
        )
        try:
            with meter.stdin as stream:
                for code in selected:
                    start = time.monotonic()
                    clip = evaluate(code, folder, models)
                    stream.write(memoryview(clip).cast("B"))
                    print(code, "replay time", round(time.monotonic() - start, 2), flush=True)
                    del clip
        finally:
            rc = meter.wait()
        if rc:
            raise RuntimeError(f"Metric subprocess exited with {rc}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--score", action="store_true")
    p.add_argument("codes", nargs="*")
    args = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    DEST.mkdir(exist_ok=True, parents=True)
    (scorer if args.score else run)(args.codes or CODES)
