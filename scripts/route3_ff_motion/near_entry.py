"""Native 720p public entry replay, including cached and storage-saving video paths."""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from route3_ff_atb import ROOT, put
from route3_ff_visuals import writer

from route3_ff_motion.camera_report import R3
from route3_ff_motion.near_mixed import DEST as MIXED
from route3_ff_motion.near_mixed import assets, inputs
from route3_ff_motion.rack_atb import OUT, source
from route3_ff_motion.rack_stress import stage

DEST = MIXED.parent / "entry"
CODE = "pair-01-06-L"


def launch(tag, *options, frames=(2, 10), mode="tracked", destination=DEST):
    folder = destination / tag
    if not folder.exists():
        with (destination / (tag + ".log")).open("x") as stream:
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/route3_ff_motion_video.py"),
                    str(folder),
                    "--rack-occluder",
                    mode,
                    "--rack-focus",
                    *map(str, frames),
                    "--rack-radius",
                    "8",
                    *map(str, options),
                ],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
    data = json.loads((folder / "run.json").read_text())
    assert (
        data["rack_focus"]["subject_frame"] == frames[0] and data["rack_focus"]["background_frame"] == frames[1]
    )
    assert data["occluder_request"] == mode and data["version"] == "rack"
    assert sorted(x.name for x in folder.iterdir()) == ["bokeh.mp4", "run.json"]
    v = cv2.VideoCapture(str(folder / "bokeh.mp4"))
    n = 0
    while True:
        ok, img = v.read()
        if not ok:
            break
        assert img.shape == (720, 1280, 3) and img.std() > 1
        n += 1
    v.release()
    assert data["count"] == n
    stats = {
        k: data[k]
        for k in (
            "count",
            "shape",
            "total_s",
            "render_and_encode_s",
            "f_number",
            "occluder_request",
            "occluder",
            "peak_render_reserved_gib",
            "cached",
            "reopened_video",
        )
    }
    stats.update({k: data["rack_focus"].get(k) for k in ("layer_tracks", "association_s")})
    stats["bytes"] = sum(x.stat().st_size for x in folder.iterdir())
    print(tag, stats, flush=True)
    return stats


def equal(a, b):
    return (a / "bokeh.mp4").read_bytes() == (b / "bokeh.mp4").read_bytes()


def main():
    cv2.setNumThreads(1)
    DEST.mkdir(exist_ok=True)
    temp = Path("/dev/shm")
    if not temp.is_dir() or shutil.disk_usage(temp).free < 1024**3:
        temp = DEST
    results = {}
    with tempfile.TemporaryDirectory(dir=temp, prefix="cli-rack-") as tmp:
        folder = stage(CODE, Path(tmp), generator=inputs)
        with np.load(MIXED / (CODE + ".npz")) as z:
            np.savez_compressed(folder / "track.npz", masks=z["masks"])
            np.savez_compressed(folder / "input/controls.npz", focus=z["focus"], q=z["q"])
        put(folder / "clip.json", dict(count=11, roi=[0, 112, 512, 288], geometry="local", fps=24.0))
        row, _, _ = assets(CODE)
        x, y = row["click"]
        point = ("--point", x / 1279, y / 719)
        clip = folder / "input"
        with writer(folder / "source.mp4", 24) as video:
            for f in sorted(clip.glob("*.png")):
                video.append_data(cv2.imread(str(f))[:, :, ::-1].copy())
        results["cached"] = launch("cached", "--reuse", folder)
        results["auto"] = launch("auto", "--reuse", folder, mode="auto")
        results["closed"] = launch("closed", "--reuse", folder, "--f-number", "inf", frames=(10, 2))
        results["direct"] = launch("direct", "--source", clip, *point, "--no-cache")
        results["video"] = launch("video", "--source", folder / "source.mp4", *point, "--no-cache")
        assert results["video"]["reopened_video"]
        assert results["closed"]["f_number"] == "closed"
    for name, root, interval, prev in (
        ("swan", R3 / "e2e/R3", (5, 21), "auto-still"),
        ("libby", source("libby"), (6, 28), "auto-libby"),
    ):
        results[name] = launch(name, "--reuse", root, frames=interval)
        results[name]["matches_auto"] = equal(DEST / name, OUT / prev)
    results["direct_matches_cached"] = equal(DEST / "direct", DEST / "cached")
    results["matched_auto"] = equal(DEST / "auto", DEST / "cached")
    put(DEST / "entry.json", results)
    print(results["direct_matches_cached"], results["matched_auto"], flush=True)


if __name__ == "__main__":
    main()
