"""Moving post, short edge and no-post supervision on A training assets only.

Same physical coordinate convention as order_scene. Material, velocities,
orientation, depth spacing, turn time and background movement are randomized.
No independent video or benchmark scene is sampled by this script.
"""

import argparse
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_motion import linear
from src.ff_video_io import dump

from .order_scene import COUNT, H, Stage, W, byte, library, save_sensor
from .stats import read

SEED = 1262326
TRAIN = 128
TOTAL = 144


def source(assets):
    fg, bg = library(assets)
    # The original asset loader expects "dev" keys; both lists here are
    # selected from the training manifest, before the local identity split.
    return dict(dev=fg["train"]), dict(dev=bg["train"])


def plan(assets):
    fg, bg = source(assets)
    actors = []
    for item in fg["dev"]:
        a = cv2.imread(str(assets / item["alpha_original"]), 0)
        if max(a[0].max(), a[-1].max(), a[:, 0].max(), a[:, -1].max()) <= 5:
            actors.append(item["asset_id"])
    rng = np.random.default_rng(SEED)
    rng.shuffle(actors)
    background = rng.permutation(len(bg["dev"]))
    if len(actors) < TOTAL:
        raise ValueError("Insufficient intact training assets")
    rows = []
    for i in range(TOTAL):
        r = np.random.default_rng(SEED + i + 1)
        u = r.uniform
        kind = ("pass", "mixed", "together", "returning", "clear", "mixed", "middle", "absent")[i % 8]
        if kind == "pass":
            poles = [(-246.0, 1.0), (246.0, 1.0)]
        elif kind == "returning":
            poles = [(0.0, 1.0)]
        elif kind == "mixed":
            left, right = u(1.08, 2.22), u(0.16, 0.89)
            if r.random() < 0.5:
                left, right = right, left
            poles = [(-u(45, 118), left), (u(40, 130), right)]
        elif kind == "together":
            z = u(1.12, 2.15)
            poles = [(-u(52, 126), z), (u(47, 114), z)]
        elif kind == "clear":
            poles = [(u(-110, 110), u(1.05, 2.42))]
        elif kind == "middle":
            poles = [(u(-90, 90), u(0.1, 0.94))]
        else:
            poles = [(0.0, 0.35)]
        flip = kind in ("pass", "returning")
        dz = r.choice([-1, 1]) * u(0.16, 0.56) if flip else 0.0
        slope = u(-0.17, 0.17) if flip else u(-0.33, 0.33)
        posts = []
        for x, d in poles:
            width = float(np.exp(u(np.log(4.5), np.log(49))))
            short = r.random() < 0.25
            posts.append(
                dict(
                    x=x,
                    depth=d,
                    width=width,
                    slope=slope + u(-0.026, 0.026),
                    tone=u(0.07, 0.94, 3).tolist(),
                    rings=bool(r.random() < 0.44),
                    interval=u(46, 213),
                    offset=u(-80, 80),
                    shade=u(0.05, 0.43),
                    bend=u(-7, 7) if r.random() < 0.27 else 0.0,
                    period=u(28, 113),
                    opacity=0.0 if kind == "absent" else 1.0,
                    soft=u(0.7, 2.6),
                    cut=u(-116, 116) if short else -600,
                    texture=bg["dev"][background[2 * i + TOTAL + len(posts)]]["path"],
                    mix=u(0.15, 0.95) if r.random() < 0.47 else 0.0,
                )
            )
        row = dict(
            code=f"path-{i:02}",
            kind=kind,
            direction=int(r.choice([-1, 1])),
            seed=SEED + i,
            split="train" if i < TRAIN else "probe",
            fg=actors[i],
            bg=bg["dev"][background[i]]["asset_id"],
            posts=posts,
            pan=u(-3.6, 3.6),
            height=int(u(245, 465)),
            turn=u(-2.75, 2.75),
            dz=dz,
            ro=0.0,
            speed=u(23, 31) if flip else u(6, 24),
            period=u(10, 14),
            fall=u(5, 10),
            exposure=u(0.09, 0.85),
            reverse=bool(r.random() < 0.5),
            drift=u(-42, 42),
        )
        rows.append(row)
    return rows


def surface(item, assets):
    y, x = np.ogrid[: H + 128, : W + 128]
    v = y - (H + 127) * 0.5
    u = x - (W + 127) * 0.5 - item["x"] + item["slope"] * v + item["bend"] * np.sin(v / item["period"])
    r = 0.5 * item["width"]
    alpha = (np.minimum(r - np.abs(u), v - item["cut"]) / item["soft"] + 0.5).clip(0, 1) * item["opacity"]
    shade = 1 - item["shade"] * (1 - np.cos((u / r + 0.19) * 1.45))
    ring = np.floor((y + item["offset"]) / item["interval"]) % 2
    color = np.where((ring == 1) & item["rings"], 0.95, np.array(item["tone"])[:, None, None])
    paint = np.moveaxis(color * shade, 0, -1).astype("f")
    if item["mix"]:
        mix = item["mix"]
        tex = cv2.imread(str(assets / item["texture"]))[:, :, ::-1]
        patch = cv2.resize(tex, (W + 128, H + 128), interpolation=cv2.INTER_LINEAR).astype("f") / 255.0
        paint = paint * (1 - mix) + mix * patch
    a = alpha[..., None].astype("f")
    return np.concatenate([linear(paint) * a, a], -1)


def trajectory(row, t):
    clock = t - row["turn"]
    level = (clock / row["fall"]).clamp(-1, 1)
    depth = 1 + row["dz"] * (1.5 * level - 0.5 * level**3)
    if row["kind"] == "returning":
        x = 264 * torch.cos(clock * math.pi / row["period"]) + 34
    elif row["kind"] == "pass":
        x = 430 * torch.tanh(clock * (row["speed"] / 382))
    else:
        x = 355 * torch.tanh(t * row["speed"] / 355) + row["drift"]
    return row["direction"] * x, depth, (1.2 + depth) / 2.2


def scene(assets, row, lib):
    return Stage(row, assets, lib, trajectory=trajectory, material=lambda item: surface(item, assets))


def folder(root, i):
    return root / "inputs" / f"path-{i:02}"


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    path = args.root / "plan.json"
    if not path.exists():
        dump(path, plan(args.assets))
    rows = read(path)
    lib = source(args.assets)
    with ThreadPoolExecutor(3) as pool:
        for i in range(args.start, args.stop):
            root = folder(args.root, i)
            if (root / "sensor.json").is_file():
                continue
            (root / "input").mkdir(parents=True, exist_ok=True)
            sim = scene(args.assets, rows[i], lib)
            writes = []
            for j in range(COUNT):
                inp = byte(sim.sensor(j, n=16)[0])
                if len(writes) > 4:
                    writes.pop(0).result()
                writes.append(pool.submit(save_sensor, root, j, inp))
            for job in writes:
                job.result()
            dump(
                root / "sensor.json",
                dict(code=rows[i]["code"], frames=COUNT, samples=16, split=rows[i]["split"]),
            )
            print(i, round(time.monotonic() - start, 1), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--assets", required=True, type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=TOTAL)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
