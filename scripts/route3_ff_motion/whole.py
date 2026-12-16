"""Paired end-to-end comparison on clicks for which the part/whole selection changed.

The frozen VDA clip and all Gaussian inputs are reused. Regenerate the
actual focus for *both* renderers from the new track.
"""

import argparse
import subprocess
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

RUN = ROOT / "outputs/route3-ff-motion-2026-12-17"
DEST = RUN / "whole"


def changed():
    for file in sorted(DEST.glob("*.npz")):
        code = file.stem
        root = (
            RUN
            / ("tilt" if code.startswith("tilt-") else "movies" if code.startswith("sequence-") else "extra")
            / code
        )
        yield code, root


def prepare():
    for code, root in changed():
        base = DEST / code
        local = base / "input"
        if (local / "controls.npz").exists():
            continue
        local.mkdir(parents=True, exist_ok=True)
        source = root / "input"
        with np.load(DEST / (code + ".npz")) as f:
            masks = f["masks"]
        with np.load(source / "controls.npz") as f:
            q, previous = f["q"], f["focus"]
        n = len(masks)
        if q.shape != masks.shape or not masks.any(axis=(1, 2)).all():
            raise ValueError("Incomplete sequence")
        for k in ["gaussians", "inputs", "clip.json"]:
            if not (base / k).exists():
                (base / k).symlink_to((root / k).resolve(strict=True))
        if not (base / "track.npz").exists():
            (base / "track.npz").symlink_to((DEST / (code + ".npz")).resolve(strict=True))
        for j in range(n):
            key = f"{j + 1:05d}.png"
            if not (local / key).exists():
                (local / key).symlink_to((source / key).resolve(strict=True))
        focus = np.array([round(float(row[m].mean() / 255.0), 5) for row, m in zip(q, masks, strict=True)])
        put(base / "focus.json", {"before": previous.tolist(), "after": focus.tolist()})
        np.savez(local / "controls.npz", q=q, focus=focus)
        print(code, np.percentile(previous, [0, 50, 100]), np.percentile(focus, [0, 50, 100]))


@torch.inference_mode()
def rerender(mode):
    if mode == "atb":
        import route3_v2data_baseline_dev3_video as video
        from route3_ff_atb import render
        from route3_v2data_bokeh_dev15 import configure_gpu

        rev = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
        assert rev == video.FROZEN["author_commit"]
        configure_gpu(30)
        torch.manual_seed(0)
        pipe = video.get_pipeline()
    else:
        from route3_ff_motion.arms import ARMS, WEIGHTS, Render
        from route3_ff_motion.arms import render as candidate

        model = Render(
            RUN / "kernel",
            {**WEIGHTS, "shutter": RUN / "shutter/plates/fit/net.pt"},
            ARMS,
            device_controls=True,
        )
    t = time.monotonic()
    results = {}
    for code, _ in changed():
        path = DEST / code
        if mode == "atb":
            if not (path / "atb/run.json").exists():
                render(code, pipe, video, rev, workspace=DEST)
        else:
            results[code] = candidate(model, path, "vda")
        print(code, round(time.monotonic() - t, 2), flush=True)
    put(DEST / (mode + ".json"), {"seconds": time.monotonic() - t, "checks": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "atb", "ours"])
    a = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if a.mode == "prepare":
        prepare()
    else:
        rerender(a.mode)
