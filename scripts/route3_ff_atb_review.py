"""Synchronized review. Pack a common 1024x576 view of all methods into one video clock."""

import argparse
import json
import subprocess
from contextlib import ExitStack

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image
from route3_ff_atb import BASE, EXTRA, OUT
from route3_ff_visuals import text, writer

WEB = OUT / "web"
LABELS = {
    "raw": "输入原片",
    "atb": "ATB · K=16",
    "C": "C · 原强度",
    "vda": "3DGS + VDA",
    "strong": "C · 三倍光圈半径",
    "bridge": "C · 跨窗融合",
    "temporal": "C · 前后帧修正",
}
SIZES = {"goat": 33, "libby": 33, "dog": 60, "swan": 50}
TITLES = {"goat": "长毛山羊", "dog": "跑犬", "libby": "隔栏奔跑", "swan": "黑天鹅", "rail": "栏杆局部"}
# Approximate column locations are for visualization/measurement only, 1-based frames 23-30.
POST_X = [711, 674, 638, 601, 563, 525, 487, 449]


def gs_folder(code):
    return EXTRA / f"{code}-C" if code in ("goat", "libby") else BASE / f"full-guard-{code}"


def frames(code, methods):
    n = SIZES[code]
    root = OUT / code
    paths = {
        "C": gs_folder(code),
        "strong": root / "strong",
        "vda": root / "vda",
        "bridge": EXTRA / "libby-bridge",
        "temporal": root / "temporal",
        "spatial": root / "spatial",
    }
    with ExitStack() as stack:
        streams = {}
        for m in methods:
            if m in paths:
                cap = cv2.VideoCapture(str(paths[m] / "bokeh.mp4"))
                stack.callback(cap.release)
                assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == n
                streams[m] = cap
        for i in range(1, n + 1):
            row = {}
            for m in methods:
                if m in streams:
                    ok, im = streams[m].read()
                    assert ok
                else:
                    im = cv2.imread(str(root / ("atb" if m == "atb" else "input") / f"{i:05d}.png"))
                expected = (576, 1024) if m == "atb" else (720, 1280)
                if im is None or im.shape[:2] != expected:
                    raise ValueError(f"{code} frame {i}, {m}")
                row[m] = im[:, :, ::-1].copy()
            yield i, row


def common(row):
    return {
        m: (v if m == "atb" else cv2.resize(v, (1024, 576), interpolation=cv2.INTER_AREA))
        for m, v in row.items()
    }


def transcode(path):
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-n",
            "-nostdin",
            "-i",
            str(path),
            "-an",
            "-c:v",
            "libvpx-vp9",
            "-row-mt",
            "1",
            "-tile-columns",
            "2",
            "-deadline",
            "good",
            "-threads",
            "4",
            "-cpu-used",
            "5",
            "-b:v",
            "0",
            "-crf",
            "15",
            "-g",
            "12",
            str(path.with_suffix(".webm")),
        ],
        check=True,
    )


def title_strip(width, labels):
    box = Image.new("RGB", (width * len(labels), 40), (15, 23, 33))
    for i, label in enumerate(labels):
        text(box, (i * width + 12, 20), LABELS[label], 20, (126, 231, 208) if i else (236, 243, 245))
    return np.asarray(box)


def packed(items):
    return np.vstack([np.hstack(items[:3]), np.hstack(items[3:])])


def render(code):
    rail = code == "rail"
    methods = ["raw", "atb", "C", "vda", "strong"]
    if code == "libby":
        methods += ["bridge"]
    if rail:
        methods = ["raw", "C", "bridge", "temporal", "vda", "atb"]
    root = WEB / code
    root.mkdir(parents=True)
    w, h = (432, 384) if rail else (1024, 576)
    speed = 6 if rail else 24
    choices = methods if rail else methods[:4]
    columns = 3 if rail else 2
    sw = w if rail else 848
    sh = h if rail else 476
    header = [title_strip(sw, choices[j : j + columns]) for j in range(0, len(choices), columns)]
    with writer(root / "views.mp4", speed) as atlas, writer(root / "compare.mp4", speed) as film:
        for i, original in frames("libby" if rail else code, methods):
            if rail and not 23 <= i <= 30:
                continue
            if rail:
                center = POST_X[i - 23]

                def crop(x, center=center):
                    if x.shape[0] != 720:
                        x = cv2.resize(x, (1280, 720), interpolation=cv2.INTER_CUBIC)
                    return cv2.resize(
                        x[345:537, center - 108 : center + 108], (432, 384), interpolation=cv2.INTER_CUBIC
                    )

                row = {k: crop(v) for k, v in original.items()}
            else:
                row = common(original)
            tiles = list(row.values())
            if len(tiles) == 5:
                tiles.append(np.zeros_like(tiles[0]))
            atlas.append_data(packed(tiles))
            compact = [cv2.resize(row[k], (sw, sh), interpolation=cv2.INTER_AREA) for k in choices]
            sections = []
            for j, band in enumerate(header):
                part = band.copy()
                cv2.putText(
                    part,
                    f"{i:02d}",
                    (part.shape[1] - 53, 29),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    (210, 224, 226),
                    2,
                    cv2.LINE_AA,
                )
                sections.extend([part, np.hstack(compact[columns * j : columns * (j + 1)])])
            film.append_data(np.vstack(sections))
    print(code, "MP4", flush=True)
    transcode(root / "views.mp4")
    print(code, "WebM", flush=True)


def page():
    names = []
    for code, title in TITLES.items():
        rail = code == "rail"
        keys = (
            ["raw", "C", "bridge", "temporal", "vda", "atb"] if rail else ["raw", "atb", "C", "vda", "strong"]
        )
        if code == "libby":
            keys += ["bridge"]
        names.append(
            {
                "code": code,
                "name": title,
                "keys": keys,
                "origin": 23 if rail else 1,
                "count": 8 if rail else SIZES[code],
                "width": 432 if rail else 1024,
                "height": 384 if rail else 576,
                "fps": 6 if rail else 24,
            }
        )
    import pathlib

    html = pathlib.Path(__file__).with_name("route3_ff_atb_review.html").read_text()
    with (WEB / "index.html").open("x") as f:
        f.write(
            html.replace("__CLIPS__", json.dumps(names, ensure_ascii=False)).replace(
                "__LABELS__", json.dumps(LABELS, ensure_ascii=False)
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=[*TITLES, "page"])
    cv2.setNumThreads(1)
    mode = parser.parse_args().mode
    if mode == "page":
        page()
    else:
        render(mode)
