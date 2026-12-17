"""Review of real focus changes. Score the sharpness response, not optical fidelity.

The four clips were chosen before the rack experiments. The same estimated
disparity and lens schedule are used by ATB and the depth-guided render.
A two-plane portrait deliberately discards the observed background relief.
"""

import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from route3_ff_atb import put
from route3_ff_flicker import correspondence, luma

from route3_ff_motion.camera_report import R3
from route3_ff_motion.camera_review import check_mp4
from route3_ff_motion.rack_atb import (
    CONTROL_RADIUS,
    OUT,
    REAL,
    external,
    load,
    path_specs,
    scratch,
)
from route3_ff_motion.rack_video import pixels, predict
from route3_ff_motion.reel import TITLES, badge
from route3_ff_motion.render import restore
from route3_ff_motion.scores import average, full_measure
from route3_ff_motion.validation import check_annotation
from src.ff_alpha import distance
from src.ff_disparity import RADIUS
from src.ff_shutter import ShutterPlate

DEST = OUT / "real"
FILM = DEST / "OPPO-focus-pull.mp4"
SIZE = (1024, 576)
CROPS = {
    "goat": (0, 46, 670, 460),
    "swan": (370, 12, 550, 450),
    "libby": (150, 58, 674, 477),
    "dog": (164, 120, 690, 450),
}


def layout(code, index, n, amount, views, *, layers=False):
    result = np.empty((960, 1536, 3), dtype="uint8")
    result[:] = [18, 35, 41]
    titles = [
        f"{TITLES[code]} · 原片    {index + 1:02} / {n}",
        "ATB · 同深度与焦点",
        "前馈高斯 · 两层" if layers else "前馈高斯 · 保留背景深度起伏",
        "前馈高斯 · 三层，另投影近处遮挡" if layers else "前馈高斯 · 背景视为一个平面",
    ]
    for i, (im, label) in enumerate(zip(views, titles, strict=True)):
        y, x = i // 2 * 480, i % 2 * 768
        result[y + 44 : y + 476, x : x + 768] = cv2.resize(im, (768, 432), interpolation=cv2.INTER_AREA)
        b = badge(label, i == (3 if layers else 2))
        result[y : y + 44, x : x + b.shape[1]] = b
    left, right = badge("主体"), badge("背景")
    result[:44, 398 : 398 + left.shape[1]] = left
    result[:44, 668 : 668 + right.shape[1]] = right
    cv2.line(result, (484, 20), (652, 20), (109, 130, 134), 3, cv2.LINE_AA)
    x = round(484 + 168 * amount)
    cv2.line(result, (484, 20), (x, 20), (101, 222, 194), 3, cv2.LINE_AA)
    cv2.circle(result, (x, 20), 7, (176, 254, 230), -1, cv2.LINE_AA)
    return result


@contextmanager
def film(path, fps=12):
    if path.exists():
        raise FileExistsError(path)
    stream = imageio_ffmpeg.write_frames(
        str(path),
        (1536, 960),
        fps=fps,
        quality=None,
        codec="libx264",
        pix_fmt_out="yuv420p",
        ffmpeg_log_level="error",
        output_params=["-crf", "15", "-preset", "fast", "-threads", "3", "-movflags", "+faststart"],
    )
    stream.send(None)
    try:
        yield stream
    finally:
        stream.close()


def pack(views, code, number):
    # Store the selected lossless native crops for direct inspection.
    x, y, w, h = CROPS[code]
    strips = [v[y : y + h, x : x + w] for v in views]
    tile = np.vstack((np.hstack(strips[:2]), np.hstack(strips[2:])))
    target = DEST / f"{code}-{number:02d}.png"
    if not target.exists() and not cv2.imwrite(str(target), tile[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 4]):
        raise OSError(target)


@torch.inference_mode()
def render(code, folder, net):
    ref, meta = load(folder, code)
    root, q, f, m, targets, t, control = path_specs(code, "profile")
    np.testing.assert_array_equal(targets, meta["focus"])
    n = len(ref)
    clip_path = DEST / f"{code}.mp4"
    frames = []
    prev = None
    last = None
    moment = time.monotonic()
    with film(clip_path) as out:
        for j in range(n):
            image = cv2.imread(str(root / f"input/{j + 1:05d}.png"))
            raw = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
            obs = raw[:, :, ::-1].copy()
            mask = cv2.resize(m[j].astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
            d = cv2.resize(q[j].astype("f") / 255, SIZE, interpolation=cv2.INTER_AREA)
            variants = {"ATB": ref[j]}
            for key, k in [("profile", None), ("planes", 0.8 * CONTROL_RADIUS)]:
                layer = predict(net, raw, mask, d, float(f[j]), 0.8 * RADIUS, flat_radius=k)
                variants[key] = pixels(layer, float(targets[j]), samples=32, scheme="split")
            # Only photography diagnostics use manual labels.
            a, _ = check_annotation(code, j + 1)
            a = cv2.resize(a.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
            lum = luma(obs)
            flow = None if last is None else correspondence(last, lum)
            v, prev = full_measure(obs, distance(a), variants, prev, flow)
            last = lum
            frames.append(v)
            images = [obs, *variants.values()]
            if j in {0, n // 2, n - 1} or (code == "libby" and j == 26):
                pack(images, code, j + 1)
            out.send(layout(code, j, n, t[j], images))
    check_mp4(clip_path, n)
    stages = {}
    for name, subset in [
        ("all", frames),
        ("near", frames[: control["first"]]),
        ("far", frames[control["last"] - 1 :]),
    ]:
        stages[name] = {k: {m: v[m] for m in ("core", "far", "temporal")} for k, v in average(subset).items()}
    stats = {"seconds": time.monotonic() - moment, "optics": meta, "scores": stages, "per_frame": frames}
    put(DEST / f"{code}.json", stats)
    print(code, stats["seconds"], stages, flush=True)


def combine():
    import json

    if FILM.exists():
        raise FileExistsError(FILM)
    count = 0
    paths = []
    for code in REAL:
        count += json.loads((DEST / f"{code}.json").read_text())["optics"]["n"]
        paths.append((DEST / f"{code}.mp4").resolve(strict=True))
    with tempfile.TemporaryDirectory(dir=DEST) as temp:
        listing = Path(temp) / "list.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in paths))
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-nostdin",
                "-n",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(listing),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(FILM),
            ],
            check=True,
        )
    check_mp4(FILM, count)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    DEST.mkdir(exist_ok=True)
    codes = [c for c in REAL if not (DEST / f"{c}.json").exists()]
    if codes:
        with scratch(codes) as directory:
            temp = Path(directory)
            external(codes, temp, "profile")
            net = restore(ShutterPlate(), R3 / "shutter/plates/fit/net.pt")
            for code in codes:
                render(code, temp, net)
    combine()
