"""Shared RGB, byte disparity, strength and per-frame focus for the frozen ATB.

Keep lossless external outputs in temporary storage while comparing. No
new experiments read labels while selecting focus. Only score on the
original development split after all controls have been computed.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

from route3_ff_motion.camera_report import R3
from src.ff_disparity import RADIUS
from src.ff_rack import background_plane, pull_curve, reframe

OUT = ROOT / "outputs" / "route3-ff-rack-2026-12-17"
REAL = ["swan", "goat", "dog", "libby"]
FLAT = [f"sequence-{i:02}" for i in range(16) if i % 4 < 2]
DEPTH = [f"tilt-{i:02}" for i in range(11)]
POLE = [f"sequence-{i:02}" for i in range(3, 16, 4)]
PAN = [f"sequence-{i:02}" for i in range(2, 16, 4)]


def source(code):
    if code in REAL:
        return OUT.parent / "route3-ff-reveal-2026-12-17" / "cache" / code
    if code in FLAT + DEPTH + POLE + PAN:
        return R3 / ("tilt" if code in DEPTH else "movies") / code
    raise ValueError("Unsupported foreground experiment")


CONTROLLED = ("profile", "planes")
CONTROL_RADIUS = 8.0


def path_specs(code, control="predicted"):
    src = source(code)
    with np.load(src / "input/controls.npz") as z, np.load(src / "track.npz") as state:
        q = z["q"]
        anchor = z["focus"]
        masks = state["masks"]
        dest, count = background_plane(q, anchor, masks)
    if control in CONTROLLED:
        q, anchor, dest = reframe(q, anchor, masks, dest, CONTROL_RADIUS, RADIUS, planes=control == "planes")
    elif control != "predicted":
        raise ValueError(control)
    n = len(q)
    start = n // 5 if code in REAL else 2
    end = n + 1 - start
    focus, t = pull_curve(anchor, dest, start, end)
    return src, q, anchor, masks, focus, t, dict(target=dest, n_bg=count, first=start, last=end)


@torch.inference_mode()
def worker(codes, folder, control):
    import route3_v2data_baseline_dev3_video as video
    from route3_v2data_bokeh_dev15 import configure_gpu

    rev = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
    assert rev == video.FROZEN["author_commit"]
    configure_gpu(30)
    torch.manual_seed(0)
    pipe = video.get_pipeline()
    for code in codes:
        src, q, _, _, focus, _, meta = path_specs(code, control)
        ids = range(1, len(q) + 1)
        rgb = [src / f"input/{i:05d}.png" for i in ids]
        if not all(p.is_file() for p in rgb):
            raise ValueError("Source frames missing")
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory(dir=folder) as work:
            frames, stats = video.run_clip(pipe, Path(work), rgb, q, focus, [16.0] * len(q), 4, 2, ids)
        with (folder / (code + ".npy")).open("xb") as f:
            np.save(f, np.stack([frames[j] for j in ids]))
        info = dict(
            commit=rev,
            n=len(q),
            inference_s=stats["clip_render_s"],
            peak_reserved=stats["peak_reserved_gib"],
            path=meta,
            focus=focus.tolist(),
        )
        put(folder / (code + ".json"), info)
        print(code, len(q), stats["clip_render_s"], flush=True)


def scratch(codes):
    space = 1024**3 + sum(path_specs(c)[1].shape[0] * 576 * 1024 * 3 for c in codes)
    tmp = Path("/dev/shm")
    if not tmp.is_dir() or shutil.disk_usage(tmp).free < space:
        tmp = OUT
    if shutil.disk_usage(tmp).free < space:
        raise OSError("Insufficient free scratch space")
    return tempfile.TemporaryDirectory(dir=tmp, prefix="ff-rack-")


def external(codes, folder, control="predicted"):
    if not codes:
        raise ValueError("Choose at least one video")
    subprocess.run(
        [
            str(ROOT.parent / "envs/conda-any2bokeh/bin/python"),
            "-u",
            "-m",
            "route3_ff_motion.rack_atb",
            "--worker",
            str(folder),
            "--control",
            control,
            *codes,
        ],
        check=True,
    )


def load(folder, code):
    mm = np.load(folder / (code + ".npy"), mmap_mode="r")
    metadata = json.loads((folder / (code + ".json")).read_text())
    assert mm.shape == (metadata["n"], 576, 1024, 3) and mm.dtype == np.uint8
    return mm, metadata


def reference_file(code, control):
    group = "blocker" if code in POLE or (code in DEPTH and control == "profile") else "study"
    return OUT / group / control / (code + ".json")


@torch.inference_mode()
def score(folder, code, control, destination):
    from collections import defaultdict

    from route3_ff_motion.movies import load_assets
    from route3_ff_motion.rack_probe import (
        ground_truth,
        measure,
        pole_masks,
        stats,
        zones,
    )

    out = OUT / destination
    out.mkdir(exist_ok=True)
    source_dir, _, _, _, focus, t, _ = path_specs(code, control)
    predictions, metadata = load(folder, code)
    np.testing.assert_array_equal(focus, metadata["focus"])
    row = json.loads((source_dir / "scene.json").read_text())
    if control in CONTROLLED:
        row["k"] = CONTROL_RADIUS
    assets = load_assets(row)
    study = json.loads(reference_file(code, control).read_text())
    prev = None
    rows = defaultdict(list)
    samples = []
    for j, frame in enumerate(predictions):
        registered = study["frames"][j]
        assert registered["frame"] == j + 1
        if code not in POLE:
            assert registered["focus"] == focus[j]
        _, truth, a = ground_truth(row, assets, j, float(t[j]), behind=code in POLE)
        region = pole_masks(assets[2], a) if code in POLE else zones(a)
        sample, prev = measure({"ATB": frame}, truth, region, prev)
        for area, values in sample.items():
            np.testing.assert_allclose(values[0], registered["sums"][area][0], rtol=0, atol=1e-6)
        phase = "start" if t[j] == 0 else "end" if t[j] == 1 else "move"
        rows[phase].append(sample)
        rows["full"].append(sample)
        samples.append({"frame": j + 1, "phase": phase, "sums": sample})
    result = {k: stats(items, ["ATB"]) for k, items in rows.items()}
    put(out / f"{code}.json", dict(keys=["ATB"], scores=result, frames=samples, meta=metadata))
    print(
        code,
        "ATB final",
        result["end"]["full"],
        result["end"]["near_edge" if code in POLE else "edge"],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("codes", nargs="*")
    p.add_argument("--worker", type=Path)
    p.add_argument("--control", choices=("predicted", *CONTROLLED), default="predicted")
    args = p.parse_args()
    codes = args.codes or FLAT
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if args.worker:
        worker(codes, args.worker, args.control)
    else:
        destination = "atb" if args.control == "predicted" else "atb-" + args.control
        missing = [code for code in codes if not (OUT / f"{destination}/{code}.json").exists()]
        if not missing:
            return
        for code in missing:
            assert code in FLAT + DEPTH + POLE and reference_file(code, args.control).is_file()
        with scratch(missing) as td:
            folder = Path(td)
            external(missing, folder, args.control)
            for code in missing:
                score(folder, code, args.control, destination)


if __name__ == "__main__":
    main()
