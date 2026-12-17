"""Additional first-frame input on one preselected clip.

Run track in the route3 environment, atb with the author's environment,
then primary and whole_local --group and --detail in route3. Both prompts
are chosen from RGB. No labels are read during prompt selection or rendering.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put, render

from route3_ff_motion.camera_report import R3

BASE = ROOT / "outputs/route3-ff-stability-2026-12-17"
OUTPUT = BASE / "group"
PRIMARY = BASE / "primary"
CODE = "bmx-trees"
SOURCE = R3 / "extra" / CODE / "input"
FIRST = (273 / 511, 114 / 287)
BIKE = (713 / 1279, 430 / 719)


def read(path):
    return json.loads(path.read_text())


def track(primary=False):
    output = PRIMARY if primary else OUTPUT
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=BASE) as tm:
        dest = Path(tm) / "test"
        cmd = [
            sys.executable,
            str(ROOT / "scripts/route3_ff_motion_video.py"),
            str(dest),
            "--source",
            str(SOURCE),
            "--point",
            *map(str, FIRST),
            "--whole-subject",
            "--also-point",
            *map(str, BIKE),
            "--preset",
            "local32",
        ]
        if primary:
            cmd.append("--focus-first")
        subprocess.run(cmd, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"}, check=True)
        with np.load(SOURCE / "controls.npz") as a, np.load(dest / "input/controls.npz") as b:
            np.testing.assert_array_equal(a["q"], b["q"])
            focus = b["focus"].tolist()
        if primary:
            with (
                np.load(OUTPUT / "track.npz") as u,
                np.load(dest / "track.npz") as p,
                np.load(R3 / "whole" / CODE / "track.npz") as w,
            ):
                np.testing.assert_array_equal(u["masks"], p["masks"])
                diff = int(np.count_nonzero(p["focus_masks"] != w["masks"]))
                assert not (p["focus_masks"] & ~p["masks"]).any()
                assert p["focus_masks"].any((1, 2)).all()
            with np.load(R3 / "whole" / CODE / "input/controls.npz") as w:
                delta = np.abs(w["focus"] - focus)
                print(
                    "First track vs single-object pixels, focus mean and max", diff, delta.mean(), delta.max()
                )
        output.mkdir()
        for name in ("track.npz", "run.json", "selection.json", "bokeh.mp4"):
            shutil.move(dest / name, output / name)
        put(output / "focus.json", focus)


@torch.inference_mode()
def atb():
    import route3_v2data_baseline_dev3_video as video
    from route3_v2data_bokeh_dev15 import configure_gpu

    rev = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
    assert rev == video.FROZEN["author_commit"]
    assert not (OUTPUT / "atb").exists()
    params = read(OUTPUT / "run.json")
    np.testing.assert_array_equal([params["point"], *params["also_point"]], [FIRST, BIKE])
    assert params["whole_subject"] and params["count"] == 25
    with tempfile.TemporaryDirectory(dir=BASE) as td:
        workspace = Path(td)
        src = workspace / CODE / "input"
        src.mkdir(parents=True)
        focus = np.array(read(OUTPUT / "focus.json"))
        with np.load(SOURCE / "controls.npz") as z, np.load(OUTPUT / "track.npz") as p:
            q, m = z["q"], p["masks"]
            assert q.shape == m.shape and len(m) == 25 and m.any(axis=(1, 2)).all()
            np.testing.assert_allclose(
                focus, [round(float(v[a].mean() / 255), 5) for v, a in zip(q, m, strict=True)], atol=1e-6
            )
            np.savez(src / "controls.npz", q=q, focus=focus)
        for j in range(1, 26):
            p = SOURCE / f"{j:05d}.png"
            (src / p.name).symlink_to(p.resolve(strict=True))
        configure_gpu(30)
        torch.manual_seed(0)
        render(CODE, video.get_pipeline(), video, rev, workspace=workspace)
        (workspace / CODE / "atb").rename(OUTPUT / "atb")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("track", "atb", "primary"))
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    {"track": track, "atb": atb, "primary": lambda: track(True)}[p.parse_args().mode]()
