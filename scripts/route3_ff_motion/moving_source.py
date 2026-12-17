"""An independent 6-pixel/step post above the original four moving development subjects.

The foreground and the near surface share shutter times, as well as pupil
coordinates. Only the rendered input RGB and first-frame click are supplied
to tracking and depth. The plate is static during each exposure.
"""

import argparse
import math
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from route3_ff_motion.rack_atb import OUT, POLE
from route3_ff_motion.rack_stress import assets, atb, depth, specs, stage, track, worker

DEST = OUT.parent / "route3-ff-moving-2026-12-17"
CODES = ["moving-" + p[-2:] for p in POLE]
MODULE = "route3_ff_motion.moving_source"


def planes(code, *, stationary=False):
    from route3_ff_motion.movies import H, W

    if code not in CODES:
        raise ValueError(code)
    row, (fg, canvas, bar) = assets("thin-" + code[-2:])
    df = np.array(row["velocity"])
    v = np.array([0 if stationary else -6 * np.sign(df[0]), 0.0])
    assert row["fraction"] == 0.55 and max(map(abs, row["bg_velocity"])) == 0
    x, y = row["click"]
    assert abs(x - (row["pole_x"] - 5 * v[0])) > 30
    return row, (fg, canvas[80 : 80 + H, 192 : 192 + W].copy(), bar), df, v


def expose_frame(scene, j, *, components=False, substeps=1):
    from route3_ff_motion.scene import shift
    from src.ff_motion import byte, srgb

    row, (fg, bg, bar), df, v = scene
    current = shift(fg, df, j - 5)
    near = shift(bar, v, j - 5)
    uf = df * row["fraction"]
    up = v * row["fraction"]
    n = substeps * max(9, 2 * math.ceil(0.7 * max(np.linalg.norm(uf), np.linalg.norm(up))) + 1)
    raw = np.zeros_like(bg)
    center = int(row["pole_x"] + (j - 5) * v[0])
    # All nonzero near samples lie inside +/- 48 even at the far endpoint.
    strip = np.s_[:, center - 64 : center + 64]  # pad the source for moving taps
    if components:
        mean_f = np.zeros_like(current)
        mean_n = np.zeros_like(near)
        middle = []
        masks = []
    for t in (np.arange(n) + 0.5) / n - 0.5:
        a = shift(current, uf, t)
        b = shift(near, up, t)
        raw += b[..., :3] + (1 - b[..., 3:]) * (a[..., :3] + (1 - a[..., 3:]) * bg)
        if components:
            mean_f += a
            mean_n += b
            middle.append(a[strip].copy())
            masks.append(b[strip][..., 3].copy())
    obs = byte(srgb(raw / n))
    if not components:
        return obs
    return obs, (mean_f / n, mean_n / n, np.stack(middle), np.stack(masks), center)


def inputs(code):
    scene = planes(code)
    for j in range(11):
        yield expose_frame(scene, j)


def prepare(codes):
    pending = [c for c in codes if not (DEST / f"{c}.npz").exists()]
    if not pending:
        return
    root = Path("/dev/shm")
    if not root.is_dir() or shutil.disk_usage(root).free < 1024**3:
        root = DEST
    with tempfile.TemporaryDirectory(dir=root, prefix="ff-moving-") as temp:
        work = Path(temp)
        with ThreadPoolExecutor(2) as executor:
            list(executor.map(lambda c: stage(c, work, generator=inputs), pending))
        for code in pending:
            row = planes(code)[0]
            track(code, work / code, row=row)
            print("tracked", code, flush=True)
        torch.cuda.empty_cache()
        worker("magicbokeh", "depth", pending, work, entry=MODULE)
        for code in pending:
            with np.load(work / code / "input/controls.npz") as z, np.load(work / code / "track.npz") as m:
                with (DEST / (code + ".npz")).open("xb") as f:
                    np.savez_compressed(f, q=z["q"], focus=z["focus"], masks=m["masks"])
            plan = specs(code, folder=DEST)[-1]
            print(code, plan["auto"], plan["crossing"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "depth", "atb"])
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--cases", choices=CODES, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    DEST.mkdir(exist_ok=True)
    todo = args.cases or CODES
    if args.mode == "prepare":
        prepare(todo)
    elif args.mode == "depth":
        depth(todo, args.folder)
    else:
        atb(todo, args.folder, controls=DEST)
