"""Lossless pole inspections. The display track never enters prediction."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .edge_review import save_webp
from .motion_variants import PRIORS
from .stats import read

NAME = "dog-agility"


def centers(meta):
    # Associate the first four visible posts from left to right for viewing.
    anchor = meta[0]["lines"][:4]
    trace = []
    for row in meta:
        lines = row["lines"]

        def nearest(last):
            candidates = [v for v in lines if abs(v["center"] - last["center"]) < 55.0]
            return min(candidates, key=lambda v: abs(v["center"] - last["center"])) if candidates else last

        anchor = [nearest(a) for a in anchor]
        trace.append([round(a["center"]) for a in anchor])
    return trace


def load(root, p, j):
    src = f"{NAME}/{p}/{j:05}.npz"
    with np.load(root / "trace" / src) as t:
        raw = t["raw"]
        old = raw + t["base"] + t["delta"]
    result = dict(raw=raw, current=old)
    for folder, names in (
        ("ablate", ["radius", "allowed", "none"]),
        ("line", ["post"]),
        ("series", ["series"]),
    ):
        with np.load(root / folder / src) as z:
            for k in names:
                result[k] = old + z[k]
    return result


def panels(root, out, p, j, trace):
    ims = load(root, p, j)
    h, w = ims["raw"].shape[:2]
    layouts = []
    for pos in trace[j]:
        left = min(max(0, pos - 110), w - 220)
        layouts.append((left, 133, 220, 322))
    for k, im in ims.items():
        prefix = out / f"{p}-{j + 1:02}-{k}"
        small = cv2.resize(im, (512, 288), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".webp", small[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 93])
        if not ok or cv2.imdecode(encoded, 1).shape[:2] != (288, 512):
            raise OSError(prefix)
        with Path(str(prefix) + "-view.webp").open("xb") as dst:
            dst.write(encoded.tobytes())
        for i, (x, y, width, height) in enumerate(layouts):
            save_webp(Path(str(prefix) + f"-{i}.webp"), im[y : y + height, x : x + width, ::-1])
    return layouts


def export_video(root, out, p):
    path = out / f"{NAME}-{p}.mp4"
    if path.exists():
        raise FileExistsError(path)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-s",
        "1024x576",
        "-pixel_format",
        "rgb24",
        "-framerate",
        "24",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for j in range(25):
            proc.stdin.write(load(root, p, j)["series"].tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Encoding failed")
    capture = cv2.VideoCapture(str(path))
    try:
        for _ in range(25):
            ok, pic = capture.read()
            if not ok or pic.shape != (576, 1024, 3):
                raise ValueError(path)
        if capture.read()[0]:
            raise ValueError("Unexpected extra frame")
    finally:
        capture.release()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--web", type=Path, required=True)
    cli.add_argument("--videos-only", action="store_true")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    args.web.mkdir(exist_ok=True, parents=True)
    if args.videos_only:
        for p in PRIORS:
            export_video(args.root, args.web, p)
        raise SystemExit(0)
    metadata = {}
    with ThreadPoolExecutor(5) as pool:
        for p in PRIORS:
            trace = centers(read(args.root / "series" / NAME / p / "summary.json"))
            tasks = [pool.submit(panels, args.root, args.web, p, j, trace) for j in range(len(trace))]
            metadata[p] = [t.result() for t in tasks]
            print(p, len(trace), trace[0], trace[12], trace[-1], flush=True)
    source = Path(__file__).with_suffix(".html").read_text()
    with (args.web / "index.html").open("x") as f:
        f.write(source.replace("__METADATA__", json.dumps(metadata)))
