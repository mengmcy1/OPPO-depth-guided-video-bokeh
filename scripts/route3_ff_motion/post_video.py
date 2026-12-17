"""New exposures on the four earlier moving subjects. Only RGB and first click are provided."""

import argparse
import json
import math
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.camera_report import R3
from route3_ff_motion.rack_atb import POLE, source
from route3_ff_motion.rack_stress import depth, stage, track, worker

MODULE = "route3_ff_motion.post_video"
OUT = R3.parent / "route3-ff-post-2026-12-17/video"
CASES = [f"pre{n}-{s[-2:]}" for n in (50, 85) for s in POLE]


def scene(code):
    if code not in CASES:
        raise ValueError(code)
    path = source("sequence-" + code[-2:])
    return json.loads((path / "scene.json").read_text()), path, int(code[3:5]) * 0.01


def inputs(code):
    from route3_ff_motion.movies import N, load_assets, render_frame

    row, path, scale = scene(code)
    assets = load_assets(row)
    exposure = dict(row, k=row["k"] * scale, ro=row["ro"] * scale)
    for j in range(N):
        sharp, rgb, _, _ = render_frame(exposure, j, assets)
        with np.load(path / f"frames/{j:03}.npz") as d:
            np.testing.assert_array_equal(sharp, d["raw"])
        yield rgb


def save_controls(base, codes):
    wait = []
    for code in codes:
        path = OUT / f"{code}.npz"
        if path.exists():
            continue
        row = scene(code)[0]
        track(code, base / code, row=row)
        print(code, "tracking", flush=True)
        wait.append(code)
    if wait:
        torch.cuda.empty_cache()
        worker("magicbokeh", "depth", wait, base, entry=MODULE)
        for code in wait:
            folder = base / code
            with np.load(folder / "input/controls.npz") as z, np.load(folder / "track.npz") as m:
                with (OUT / f"{code}.npz").open("xb") as f:
                    np.savez_compressed(f, q=z["q"], focus=z["focus"], masks=m["masks"])


def controls(code):
    with np.load(OUT / f"{code}.npz") as z:
        return z["q"], z["focus"], z["masks"]


@torch.inference_mode()
def external(codes, base):
    import route3_v2data_baseline_dev3_video as video
    from route3_v2data_bokeh_dev15 import configure_gpu

    rev = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
    assert rev == video.FROZEN["author_commit"]
    configure_gpu(30)
    torch.manual_seed(0)
    pipe = video.get_pipeline()
    for code in codes:
        q, focus, _ = controls(code)
        ids = range(1, len(q) + 1)
        rgb = [base / code / f"input/{j:05d}.png" for j in ids]
        torch.manual_seed(0)
        frames, info = video.run_clip(pipe, base / code / "adapter", rgb, q, focus, [16.0] * len(q), 4, 2, ids)
        np.save(base / code / "atb.npy", np.stack([frames[j] for j in ids]))
        print(code, "comparison", info["clip_render_s"], flush=True)


def score(code, folder, model, heads):
    from route3_ff_motion.movies import load_assets
    from route3_ff_motion.post_eval import infer
    from route3_ff_motion.rack_probe import (
        SIZE,
        measure,
        pole_masks,
        resize,
        stats,
        zones,
    )
    from route3_ff_motion.scene import expose, shift
    from src.ff_disparity import RADIUS
    from src.ff_rack_near import use_blocker
    from src.ff_subject import distance_at, pair

    start = time.monotonic()
    q, focus, m = controls(code)
    auto, counts = use_blocker(q, m, focus)
    masks = np.stack(
        [cv2.resize(a.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0 for a in m]
    )
    dist = distance_at(masks)
    row, gt_path, ratio = scene(code)
    atb = np.load(folder / "atb.npy", mmap_mode="r")
    fg, canvas, bar = load_assets(row)
    v = np.asarray(row["velocity"])
    last = None
    rows = []
    for j in range(len(q)):
        path = folder / f"input/{j + 1:05}.png"
        raw = cv2.imread(str(path))
        args = raw, masks[j], resize(q[j].astype("f") / 255), float(focus[j]), pair(masks, j, dist)
        level = 0.8 * RADIUS
        predicted, _ = infer(model, heads, *args, level)
        output = dict(input=resize(raw)[:, :, ::-1], ATB=atb[j], **predicted)
        for k in heads:
            output["auto_" + k] = output[k] if auto else output["S32"]
        # Known source aperture only in this diagnostic. Match the sum of
        # variances for two uniform disks on a single stationary plane.
        variance = math.sqrt(1 - ratio * ratio)
        output["given_variance"] = infer(model, {}, *args, level, stop=1.4 / variance)[0]["S32"]
        with np.load(gt_path / f"frames/{j:03}.npz") as z:
            ref = resize(z["ref"])
            region = zones(z["subject"].astype("f"))
        obj = shift(fg, v, j - 5)
        _, _, subject = expose(obj, canvas[80:800, 192:1472], v * row["fraction"], (0, 0), 0)
        region.update(
            {
                k: d
                for k, d in pole_masks(bar, subject[..., 3]).items()
                if k in ("near_edge", "over_subject", "over_far")
            }
        )
        items, last = measure(output, ref, region, last)
        rows.append(items)
        if j in [0, 5, 10]:
            x = round(0.8 * row["pole_x"])
            part = np.s_[128:448, x - 126 : x + 126]
            path = OUT / f"{code}-{j + 1:02}.npz"
            if not path.exists():
                with path.open("xb") as fp:
                    np.savez_compressed(
                        fp,
                        ref=ref[part],
                        **{k: value[part] for k, value in output.items() if not k.startswith("auto_")},
                    )
    metrics = stats(rows, list(output))
    put(
        OUT / (code + ".json"),
        dict(
            ratio=ratio,
            gate=auto,
            sizes=counts,
            keys=list(output),
            n=len(rows),
            metrics=metrics,
            details=rows,
            seconds=time.monotonic() - start,
        ),
    )
    print(code, auto, [round(v[0], 3) for v in metrics["near_edge"].values()], flush=True)


@torch.inference_mode()
def run(todo):
    from route3_ff_motion.post_eval import trained
    from route3_ff_motion.post_factors import simulator

    OUT.mkdir(exist_ok=True)
    pending = [code for code in todo if not (OUT / (code + ".json")).exists()]
    if not pending:
        return
    work = Path("/dev/shm")
    if not work.is_dir() or shutil.disk_usage(work).free < 2**30 * 3:
        work = OUT
    with tempfile.TemporaryDirectory(prefix="ff-input-optics-", dir=work) as tmp:
        base = Path(tmp)
        t0 = time.monotonic()
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(lambda code: stage(code, base, generator=inputs), pending))
        print("emulated inputs", len(pending), time.monotonic() - t0, flush=True)
        save_controls(base, pending)
        worker("any2bokeh", "atb", pending, base, entry=MODULE)
        model = simulator(("adaptive",))
        heads = trained()
        for code in pending:
            score(code, base / code, model, heads)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["run", "atb", "depth"])
    p.add_argument("--folder", type=Path)
    p.add_argument("--cases", nargs="+", choices=CASES)
    args = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    selected = args.cases or CASES
    if args.mode == "run":
        run(selected)
    elif args.mode == "atb":
        external(selected, args.folder)
    else:
        depth(selected, args.folder)
