"""Paired changes of occluder width, slant and order on the four existing bar clips.

The original first-frame click is retained. Make the exposures, rerun tracking
and video depth on each new movie, then compare the frozen approaches. All
working RGB frames and full-resolution external outputs are temporary.
"""

import argparse
import json
import math
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

from route3_ff_motion.camera_report import R3
from route3_ff_motion.rack_atb import CONTROL_RADIUS, OUT, POLE
from src.ff_disparity import RADIUS
from src.ff_rack import background_plane, pull_curve, reframe
from src.ff_rack_near import use_blocker

FOLDER = OUT / "stress"
CASES = [kind + "-" + s[-2:] for kind in ("thin", "slant", "behind") for s in POLE]


def assets(code):
    from route3_ff_motion.movies import H, W, load_assets

    kind, idx = code.split("-")
    row = json.loads((R3 / f"movies/sequence-{idx}/scene.json").read_text())
    fg, canvas, bar = load_assets(row)
    row["k"] = CONTROL_RADIUS
    row["rear_strip"] = kind == "behind"
    if row["rear_strip"]:
        row["ro"] = -0.5 * CONTROL_RADIUS
    else:
        y, x = np.indices((H, W), dtype="f")
        slope = 0.04 if kind == "thin" else 0.85 * (-1) ** (int(idx) // 4)
        half = 3 if kind == "thin" else 8
        axis = (x - row["pole_x"] + slope * (y - H / 2)) / math.hypot(1, slope)
        alpha = (half + 0.5 - abs(axis)).clip(0, 1)
        color = bar[H // 2, int(row["pole_x"]), :3] / 0.90
        tone = 0.64 + 0.26 * np.cos(axis / 10)
        bar = np.dstack((color * (alpha * tone)[..., None], alpha))
    x0, y0 = row["click"]
    if bar[y0, x0, 3] != 0:
        raise ValueError("The new occluder touches the original prompt")
    return row, (fg, canvas, bar)


def inputs(code):
    from route3_ff_motion.movies import H, N, W
    from route3_ff_motion.scene import expose, shift
    from src.ff_motion import byte, srgb

    row, (fg, canvas, bar) = assets(code)
    bg = canvas[80 : 80 + H, 192 : 192 + W].copy()
    velocity = np.asarray(row["velocity"])
    for j in range(N):
        obj = shift(fg, velocity, j - (N - 1) / 2)
        raw, _, mean = expose(obj, bg, velocity * row["fraction"], (0, 0), 0.0)
        if row["rear_strip"]:
            raw = mean[..., :3] + (1 - mean[..., 3:]) * (bar[..., :3] + (1 - bar[..., 3:]) * bg)
        else:
            raw = bar[..., :3] + (1 - bar[..., 3:]) * raw
        yield byte(srgb(raw))


def stage(code, base, *, generator=inputs):
    p = base / code
    folder = p / "input"
    folder.mkdir(parents=True)
    for j, raw in enumerate(generator(code), 1):
        path = folder / f"{j:05d}.png"
        if not cv2.imwrite(str(path), raw[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(path)
    return p


def track(code, directory, *, row=None):
    from route3_ff_track import subject_track

    from route3_ff_motion.movies import H, N, W

    if row is None:
        row, _ = assets(code)
    point = tuple(np.asarray(row["click"]) / [W - 1, H - 1])
    clip = {"roi": [0, 112, 512, 288], "count": N}
    frames = ((cv2.imread(str(directory / f"input/{i + 1:05d}.png")), 24.0) for i in range(N))
    m = subject_track(
        directory,
        clip,
        point,
        ROOT.parent / "ext-sam2-20261216/sam2.1_hiera_large.pt",
        directory / "sam",
        frames,
        (W, H),
    )
    masks = np.stack([m[i] for i in range(N)])
    np.savez_compressed(directory / "track.npz", masks=masks)


@torch.inference_mode()
def depth(codes, base):
    from route3_v2data_bokeh_dev15_video import load_video_depth_model

    from route3_ff_motion.movie_inputs import estimate_depth
    from src.ff_video_memory import defer_high_resolution

    net, rev = load_video_depth_model()
    defer_high_resolution(net)
    for code in codes:
        folder = base / code
        estimate_depth(folder, net, rev, 11, compressed=True, active_windows=True)
        print("depth", code, flush=True)


def specs(code, *, folder=FOLDER):
    with np.load(folder / f"{code}.npz") as data:
        q, anchor, mask = data["q"], data["focus"], data["masks"]
    far, n = background_plane(q, anchor, mask)
    z, f, d = reframe(q, anchor, mask, far, CONTROL_RADIUS, RADIUS)
    focus, t = pull_curve(f, d, 2, 10)
    use, counts = use_blocker(z, mask, f)
    return z, mask, f, focus, t, {"far": far, "support": n, "auto": use, "crossing": counts}


def worker(module, mode, codes, base, *, entry="route3_ff_motion.rack_stress"):
    exe = ROOT.parent / f"envs/conda-{module}/bin/python"
    subprocess.run(
        [str(exe), "-u", "-m", entry, mode, "--folder", str(base), "--cases", *codes],
        check=True,
    )


def prepare(codes, base):
    codes = [c for c in codes if not (FOLDER / f"{c}.npz").exists()]
    if not codes:
        return
    for code in codes:
        track(code, stage(code, base))
        print("track", code, flush=True)
    torch.cuda.empty_cache()
    worker("magicbokeh", "depth", codes, base)
    for code in codes:
        with np.load(base / code / "input/controls.npz") as z, np.load(base / code / "track.npz") as m:
            with (FOLDER / f"{code}.npz").open("xb") as out:
                np.savez_compressed(out, q=z["q"], focus=z["focus"], masks=m["masks"])
        print("decision", code, specs(code)[-1]["auto"], specs(code)[-1]["crossing"], flush=True)


@torch.inference_mode()
def atb(codes, base, *, controls=FOLDER):
    import route3_v2data_baseline_dev3_video as video
    from route3_v2data_bokeh_dev15 import configure_gpu

    rev = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
    assert rev == video.FROZEN["author_commit"]
    configure_gpu(30)
    torch.manual_seed(0)
    pipe = video.get_pipeline()
    for code in codes:
        q, _, _, focus, _, _ = specs(code, folder=controls)
        ids = range(1, len(q) + 1)
        rgb = [base / code / f"input/{j:05d}.png" for j in ids]
        torch.manual_seed(0)
        frames, info = video.run_clip(pipe, base / code / "adapter", rgb, q, focus, [16.0] * len(q), 4, 2, ids)
        np.save(base / code / "atb.npy", np.stack([frames[j] for j in ids]))
        print("ATB", code, info["clip_render_s"], flush=True)


@torch.inference_mode()
def score(codes, base):
    from route3_ff_motion.rack_occlusion import put_panel, region_study
    from route3_ff_motion.rack_probe import (
        SIZE,
        ground_truth,
        measure,
        pole_masks,
        resize,
        stats,
    )
    from route3_ff_motion.rack_video import NEAR_WEIGHTS, predict
    from route3_ff_motion.render import restore
    from src.ff_near import NearLayer
    from src.ff_shutter import ShutterPlate

    models = (restore(ShutterPlate(), R3 / "shutter/plates/fit/net.pt"), restore(NearLayer(), NEAR_WEIGHTS))
    for code in codes:
        start = time.monotonic()
        row, parts = assets(code)
        q, m, anchors, focus, t, decision = specs(code)
        ref = np.load(base / code / "atb.npy", mmap_mode="r")
        assert ref.shape == (len(q), 576, 1024, 3)
        records = []
        scores = defaultdict(list)
        prev = None
        for j, frame in enumerate(ref):
            raw = cv2.imread(str(base / code / f"input/{j + 1:05d}.png"))
            bgr = resize(raw)
            mask = cv2.resize(m[j].astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
            d = resize(q[j].astype("f") / 255)
            scene = predict(models[0], bgr, mask, d, float(anchors[j]), RADIUS * 0.8)
            views, w, err = region_study(scene, float(focus[j]), bgr[:, :, ::-1], mask, d, models[1])
            views["ATB"] = frame
            # Reference layers become available only at scoring time.
            rgb, gold, behind = ground_truth(row, parts, j, float(t[j]), behind=True)
            np.testing.assert_array_equal(raw, rgb[:, :, ::-1])
            regions = pole_masks(parts[2], behind)
            s, prev = measure(views, gold, regions, prev)
            phase = "start" if t[j] == 0 else "end" if t[j] == 1 else "move"
            scores["full"].append(s)
            scores[phase].append(s)
            valid = resize(parts[2][..., 3]) > 0.75
            if row["rear_strip"]:
                valid &= resize(behind) < 0.02
            hit = float((w["net"][valid] > 0.5).mean()) if valid.any() else None
            records.append(dict(frame=j + 1, phase=phase, sums=s, max_replay=err, strip_activation=hit))
            if j == 5 or (j == 10 and code.endswith("11")):
                x = round(row["pole_x"] * 0.8)
                bounds = (x - 172, 96, 344, 384)
                put_panel(
                    FOLDER / f"{code}-{j + 1:02d}.png",
                    [bgr[:, :, ::-1], gold, frame, views["plain"], views["threshold"], views["net"]],
                    [],
                    bounds,
                )
        keys = list(views)
        levels = {k: stats(v, keys) for k, v in scores.items()}
        put(
            FOLDER / f"{code}.json",
            dict(keys=keys, scores=levels, frames=records, decision=decision, time=time.monotonic() - start),
        )
        print(
            code,
            decision["auto"],
            keys,
            np.round([levels["full"]["near_edge"][k][0] for k in keys], 2),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "depth", "atb", "score"])
    p.add_argument("--folder", type=Path)
    p.add_argument("--cases", nargs="+", choices=CASES)
    args = p.parse_args()
    codes = args.cases or CASES
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    FOLDER.mkdir(exist_ok=True)
    if args.mode in ("atb", "depth"):
        return {"atb": atb, "depth": depth}[args.mode](codes, args.folder)
    root = Path("/dev/shm")
    if not root.is_dir() or shutil.disk_usage(root).free < 2 * 1024**3:
        root = FOLDER
    if shutil.disk_usage(root).free < 2 * 1024**3:
        raise OSError("Insufficient scratch space")
    with tempfile.TemporaryDirectory(dir=root, prefix="rack-stress-") as temp:
        base = Path(temp)
        if args.mode == "prepare":
            return prepare(codes, base)
        codes = [code for code in codes if not (FOLDER / f"{code}.json").exists()]
        if codes:
            for code in codes:
                if not (FOLDER / f"{code}.npz").is_file():
                    raise ValueError("Prepare the RGB-only inputs first")
                stage(code, base)
            worker("any2bokeh", "atb", codes, base)
            score(codes, base)


if __name__ == "__main__":
    main()
