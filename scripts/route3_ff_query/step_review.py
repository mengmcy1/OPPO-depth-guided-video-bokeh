"""Synchronized lossless local replay for the untracked depth-step trial."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .edge_review import save_webp
from .motion_variants import PRIORS, read_frames
from .stats import read


def render(args, p, j):
    base = args.real / p / "goat"
    src = read_frames(base / f"{j:05}.npz")
    frame = f"{j + 1:02}"
    info = read(args.rays / frame / f"{p}.json")
    h, w = info["top"], info["left"]
    roi = np.s_[h : h + 180, w : w + 260]
    with np.load(args.rays / frame / f"{p}-inputs.npz") as z:
        first = {"raw": z["raw"], "atb": z["atb"]}
        np.testing.assert_array_equal(first["raw"], src["off"][roi])
    with np.load(args.rays / frame / f"{p}-one.npz") as z:
        first.update(original=z["normal"], diagnostic=z["redirect"])
        np.testing.assert_array_equal(first["original"], src["after"][roi])
    views = first.copy()
    for tag, keys in [
        ("real", ("hard", "color", "net", "time", "matte")),
        ("checked", ("checked", "hidden")),
        ("sensor", ("sensor",)),
    ]:
        with np.load(args.root / tag / p / "goat" / f"{j:05}.npz") as z:
            for k in keys:
                views[k] = first["original"] + z[k][roi]
            if tag == "checked":
                area = z["area"][roi] / 255.0
                checked = z["accepted"][roi] / 255.0
                contour = z["edge"][roi] > 0
                overlay = first["raw"].astype("f") * 0.65
                overlay[contour] = [255, 193, 48]
                views["edge"] = np.rint(overlay).astype("uint8")
                views["coverage"] = np.rint(
                    255 * z["alpha"][roi].astype("f") / np.maximum(1, z["area"][roi])
                ).astype("uint8")
                gate = np.stack((area - checked, checked, checked * 0.85), axis=2)
                views["check"] = np.rint((0.28 * first["raw"] + 175 * gate).clip(0, 255)).astype("uint8")
    with np.load(args.root / "lenses" / p / "goat" / f"{j:05}.npz") as z:
        for key in ("large", "pull", "strong"):
            views[key] = z["large"][roi] if key == "large" else src[key][roi]
            for m in ("net", "checked"):
                views[key + "_" + m] = views[key] + z[key + "_" + m][roi]
    for key, value in views.items():
        save_webp(args.web / f"{frame}-{p}-{key}.webp", value[:, :, ::-1] if value.ndim == 3 else value)


def build(args):
    cv2.setNumThreads(1)
    args.web.mkdir(exist_ok=True, parents=True)
    for p in PRIORS:
        with ThreadPoolExecutor(4) as pool:
            tasks = [pool.submit(render, args, p, j) for j in range(25)]
            for t in tasks:
                t.result()
        print(p, "25 verified", flush=True)
    with (args.web / "index.html").open("x") as fp:
        fp.write(Path(__file__).with_suffix(".html").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "real", "rays", "web"):
        parser.add_argument("--" + key, type=Path, required=True)
    build(parser.parse_args())
