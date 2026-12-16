"""Generate synchronized, codec-independent previews. Load separate high-resolution frames on pause."""

import argparse
import base64
import json
import shutil
from contextlib import ExitStack
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from route3_ff_atb_review import (
    LABELS,
    OUT,
    POST_X,
    SIZES,
    TITLES,
    WEB,
    common,
    frames,
    packed,
    title_strip,
)

ROOT = OUT.with_name("route3-ff-pupil-2026-12-16")
KEYS = ["raw", "atb", "C", "vda", "strong"]
RAIL = ["raw", "C", "bridge", "temporal", "vda", "atb"]


def encode(rgb, suffix, quality):
    key = cv2.IMWRITE_WEBP_QUALITY if suffix == ".webp" else cv2.IMWRITE_JPEG_QUALITY
    ok, image = cv2.imencode(suffix, rgb[:, :, ::-1], [key, quality])
    if not ok:
        raise OSError("Frame encoding failed")
    return image.tobytes()


def crop_post(img, x):
    if img.shape[0] != 720:
        img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_CUBIC)
    return cv2.resize(img[345:537, x - 108 : x + 108], (432, 384), interpolation=cv2.INTER_CUBIC)


def tiles(row, keys, shape):
    seq = [cv2.resize(row[k], shape, interpolation=cv2.INTER_AREA) for k in keys]
    if len(seq) == 5:
        seq.append(np.zeros_like(seq[0]))
    return packed(seq)


def download_video(path, rail):
    return imageio.get_writer(
        str(path),
        fps=6 if rail else 24,
        codec="libx264",
        quality=None,
        macro_block_size=None,
        pixelformat="yuv420p",
        output_params=[
            "-threads",
            "3",
            "-profile:v",
            "main",
            "-level:v",
            "4.0",
            "-crf",
            "16",
            "-movflags",
            "+faststart",
        ],
    )


def generate(code, dest, quality):
    rail = code == "rail"
    original = "libby" if rail else code
    root = dest / code
    root.mkdir(parents=True)
    count = 8 if rail else SIZES[code]
    start = 23 if rail else 1
    keys = RAIL if rail else KEYS + (["bridge"] if code == "libby" else [])
    if quality:
        keys = ["raw", "atb", "bridge", "C", "vda", "hq"] if rail else KEYS + ["hq"]
    dims = (432, 384) if rail else (1024, 576)
    preview = (288, 256) if rail else (512, 288)
    tiny = (144, 128) if rail else (224, 126)
    with ExitStack() as stack:
        if quality:
            cap = cv2.VideoCapture(str(ROOT / original / "bokeh.mp4"))
            stack.callback(cap.release)
            if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != SIZES[original]:
                raise RuntimeError("Rerender incomplete")
            film = stack.enter_context(download_video(root / "compare.mp4", rail))
            shape = dims if rail else (768, 432)
            choices = [["raw", "atb"], ["vda", "hq"]]
            headers = [title_strip(shape[0], pair) for pair in choices]
        for j, item in frames(original, [k for k in keys if k != "hq"]):
            if quality:
                ok, im = cap.read()
                if not ok or im.shape[:2] != (720, 1280):
                    raise ValueError(f"{code} frame {j}")
                item["hq"] = im[:, :, ::-1].copy()
            if not start <= j < start + count:
                continue
            row = {k: crop_post(a, POST_X[j - start]) for k, a in item.items()} if rail else common(item)
            if quality:
                parts = []
                for header, pair in zip(headers, choices):
                    parts.extend(
                        (
                            header,
                            np.hstack([cv2.resize(row[k], shape, interpolation=cv2.INTER_AREA) for k in pair]),
                        )
                    )
                film.append_data(np.vstack(parts))
            if j == (27 if rail else start):
                (root / "first.jpg").write_bytes(encode(tiles(row, keys, tiny), ".jpg", 79))
            low = tiles(row, keys, preview)
            (root / f"{j}.webp").write_bytes(encode(low, ".webp", 85))
            (root / f"{j}.jpg").write_bytes(encode(low, ".jpg", 83))
            for k, v in row.items():
                (root / f"{k}-{j}.webp").write_bytes(encode(v, ".webp", 95))
    if not quality:
        shutil.copyfile(WEB / code / "compare.mp4", root / "compare.mp4")
    config = {
        "code": code,
        "name": TITLES[code],
        "keys": keys,
        "origin": start,
        "count": count,
        "width": dims[0],
        "height": dims[1],
        "poster": "data:image/jpeg;base64," + base64.b64encode((root / "first.jpg").read_bytes()).decode(),
    }
    (root / "clip.json").write_text(json.dumps(config, ensure_ascii=False))
    print(code, "ready", flush=True)


def page(dest):
    meta = [json.loads((dest / k / "clip.json").read_text()) for k in TITLES]
    template = Path(__file__).with_suffix(".html").read_text()
    with (dest / "index.html").open("x") as f:
        f.write(
            template.replace("__CLIPS__", json.dumps(meta, ensure_ascii=False)).replace(
                "__LABELS__", json.dumps(LABELS, ensure_ascii=False)
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=[*TITLES, "page"])
    parser.add_argument(
        "--quality",
        action="store_true",
        help="Compare the original VDA arm with the pupil and backing correction.",
    )
    cv2.setNumThreads(1)
    args = parser.parse_args()
    dest = ROOT / ("publish" if args.quality else "web")
    if args.quality:
        LABELS.update(vda="3DGS + VDA · 旧版", hq="3DGS + VDA · 修正版")
    if args.mode == "page":
        page(dest)
    else:
        generate(args.mode, dest, args.quality)
