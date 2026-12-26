"""Same raw RGB frame directory, automatic multiple points and encoding on both stacks.

This measures complete CLI launches rather than warmed model performance.
The visual output comparisons and MP4 decoding are outside the timer.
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
from .more_inputs import MORE, prompt_stem
from .profile import monitor
from .stats import read
from .tables import write_csv

ROOT = DEST / "paired-start"
CLIPS = ("take-00", "take-19")
SETTINGS = (("vda", "motion"), ("vda", "atb"), ("dpL", "atb"), ("dpL", "motion"))


def measure(code, prior, model):
    source = MORE / code
    dest = ROOT / code / (prior + "-" + model)
    stat = dest / "measured.json"
    if stat.is_file():
        return read(stat)
    if dest.exists():
        raise FileExistsError(dest)
    command = [
        sys.executable,
        "-m",
        "route3_ff_query.infer",
        str(source / "input"),
        str(dest),
        "--engine",
        model,
        "--prior",
        prior,
        "--subject",
        "multiple",
        "--no-refine",
        "--no-open-gaps",
        "--lens",
        "sharp",
    ]
    if model == "motion":
        command.extend(["--weights", str(DEST / "portable"), "--compact-flow"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Select the authorized GPU explicitly")
    subprocess.run(["nvidia-smi", "--query-gpu=memory.free,utilization.gpu", "--format=csv"], check=True)
    assert_idle_gpu()
    with monitor() as samples:
        start = time.monotonic()
        subprocess.run(command, check=True)
        seconds = time.monotonic() - start
    result = {
        "clip": code,
        "prior": prior,
        "engine": model,
        "seconds": seconds,
        "device_gib": max(samples) / 1024,
    }
    dump(stat, result)
    return result


def verify(info):
    name, prior, model = info["clip"], info["prior"], info["engine"]
    src = MORE / name
    dest = ROOT / name / (prior + "-" + model)
    stored = read(dest / "run.json")
    expected = prompt_stem(prior)
    marks = read(src / (expected + ".json"))
    if (
        stored["click"] != marks["points"]
        or stored["prior"] != prior
        or stored["frames"] != 25
        or stored["frame_wh"] != [1024, 576]
        or stored["auto_strategy"] != "multiple"
    ):
        raise ValueError((name, prior, model, stored["click"]))
    with np.load(dest / "controls.npz") as obs:
        np.testing.assert_array_equal(obs["masks"], np.load(src / (expected + ".npy"), mmap_mode="r"))
        np.testing.assert_array_equal(obs["q"], np.load(src / (prior + ".npy"), mmap_mode="r"))
    with np.load(src / f"camera-cluster-{prior}.npz") as controls:
        np.testing.assert_array_equal(controls["focus"], np.array(stored["focus"]))
    tag = f"ATB-cluster-{prior}" if model == "atb" else f"cluster-{prior}-query"
    ref = np.load(src / (tag + ".npy"), mmap_mode="r")
    diffs = []
    decoder = cv2.VideoCapture(str(dest / "take-00.mp4"))
    try:
        for i in range(25):
            ok, frame = decoder.read()
            if not ok or frame.shape != (576, 1024, 3):
                raise ValueError("Incomplete encoded output")
            image = cv2.imread(str(dest / "take-00" / f"{i:05}.png"))
            diffs.append(cv2.absdiff(image[:, :, ::-1], ref[i]))
        if decoder.read()[0]:
            raise ValueError("Unexpected extra frame")
    finally:
        decoder.release()
    error = np.stack(diffs)
    return {
        **info,
        "mae_rgb8": float(error.mean()),
        "max_rgb8": int(error.max()),
        "frames_checked": 25,
        "focus_exact": True,
        "raw_depth_exact": True,
        "track_exact": True,
        "input_s": stored["input_seconds"],
    }


def summarize():
    rows = []
    for code in CLIPS:
        for prior, engine in SETTINGS:
            path = ROOT / code / (prior + "-" + engine) / "measured.json"
            rows.append(verify(read(path)))
    write_csv(
        "paired-cold.csv",
        [
            "视频",
            "深度",
            "渲染",
            "全进程秒数",
            "设备采样峰值GiB",
            "解码帧数",
            "传感器和跟踪复现",
            "PNG 最大绝对差",
            "PNG 平均绝对差",
        ],
        [
            [
                r["clip"],
                r["prior"],
                r["engine"],
                r["seconds"],
                r["device_gib"],
                r["frames_checked"],
                r["track_exact"] and r["raw_depth_exact"] and r["focus_exact"],
                r["max_rgb8"],
                r["mae_rgb8"],
            ]
            for r in rows
        ],
    )
    dump(ROOT / "verified.json", rows)
    for r in rows:
        print("COLD", r, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=["measure", "verify"])
    args = p.parse_args()
    if args.job == "measure":
        for j, clip in enumerate(CLIPS):
            for prior, engine in SETTINGS if j % 2 == 0 else reversed(SETTINGS):
                print("TIMED", measure(clip, prior, engine), flush=True)
    else:
        summarize()
