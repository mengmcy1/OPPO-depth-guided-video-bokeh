"""Smoke-test the same routes from raw 720p RGB, including models and encoded copies.

Each trial starts a fresh interpreter. The sample includes launching child
processes, so the device peak also reflects the optional VDA worker. This is
a cold-start sanity check and is not part of the warmed efficiency table.
"""

import argparse
import os
import subprocess
import sys
import time

import cv2
import numpy as np
from measure_efficiency import assert_idle_gpu
from route3_ff_optics.data import dump

from .inputs import DEST
from .profile import monitor
from .stats import read

CASES = {
    "clip-L": ("take-00", "dpL", "dpL", "point-dpL-query", "--fallback-vda"),
    "clip-V": ("take-19", "dpL", "vda", "mv", "--fallback-vda"),
    "clip-align": ("take-19", "dpL", "dpStable", "point-dpStable-query", "--align-windows"),
    "raw-25": ("take-00", "dpL", "dpL", None, "semantic"),
    "auto-many": ("take-00", "vda", "vda", "cluster-vda-query", "multiple"),
    "auto-guard": ("take-00", "vda", "vda", "cluster-vda-query", "conservative"),
}


def check(name):
    clip, prior, expected, model, command = CASES[name]
    root = DEST / "more" / clip
    path = DEST / "verify" / name
    dest = path / "wall.json"
    if dest.exists():
        return read(dest)
    if path.exists():
        raise FileExistsError(path)
    args = [
        sys.executable,
        "-m",
        "route3_ff_query.infer",
        str(root / "input"),
        str(path),
        "--engine",
        "motion",
        "--weights",
        str(DEST / "portable"),
        "--prior",
        prior,
        "--no-refine",
        "--no-open-gaps",
        "--lens",
        "sharp",
    ]
    manual = command.startswith("--")
    if manual:
        x, y = read(root / "click.json")
        args.extend(["--point", str(x / 1279), str(y / 719), command])
    else:
        args.extend(["--subject", command])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Check the GPU before selecting the approved device")
    assert_idle_gpu()
    subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv"], check=True
    )
    with monitor() as samples:
        start = time.perf_counter()
        subprocess.run(args, check=True)
        elapsed = time.perf_counter() - start
    meta = read(path / "run.json")
    if meta["prior"] != ("dpL" if expected == "dpStable" else expected):
        raise ValueError((name, meta["prior"]))
    if meta["frames"] != 25 or meta["frame_wh"] != [1024, 576]:
        raise ValueError("Incomplete render")
    with np.load(path / "controls.npz") as z:
        q, m = z["q"], z["masks"]
    if name == "auto-guard" and not read(DEST / "guard-more.json")[clip]["use_expanded"]:
        model = "rgb-vda-query"
    delta = abs(q.astype(np.int16) - np.load(root / (expected + ".npy")))
    data = {
        "case": name,
        "clip": clip,
        "requested": prior,
        "actual": expected,
        "manual": manual,
        "wall_s": elapsed,
        "sampled_device_gib": max(samples) / 1024,
        "prompt": command,
        "reference": model,
        "max_q": int(delta.max()),
        "mae_q": float(delta.mean()),
    }
    if model is not None:
        maskfile = (
            "track.npy"
            if manual
            else ("cluster.npy" if model.startswith("cluster") else "semantic-vda.npy")
        )
        data["changed_mask_pixels"] = int(np.sum(m != np.load(root / maskfile)))
        ref = np.load(root / (model + ".npy"), mmap_mode="r")
        pixels = np.stack(
            [cv2.imread(str(path / "take-00" / f"{i:05}.png"))[:, :, ::-1] for i in range(25)]
        )
        error = abs(pixels.astype(np.int16) - ref)
        data.update(max_byte=int(error.max()), byte_mae=float(error.mean()))
    decoder = cv2.VideoCapture(str(path / "take-00.mp4"))
    count = 0
    try:
        while True:
            ok, frame = decoder.read()
            if not ok:
                break
            if frame.shape != (576, 1024, 3):
                raise ValueError(frame.shape)
            count += 1
    finally:
        decoder.release()
    if count != 25:
        raise ValueError(count)
    data["decoded"] = count
    dump(dest, data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+", choices=list(CASES))
    a = parser.parse_args()
    for job in a.names:
        print(check(job), flush=True)
