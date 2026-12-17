"""Replay the local32 public path on registered real clips with no persistent PNG dump."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from route3_ff_atb import ROOT, put

from route3_ff_motion.camera_report import R3
from route3_ff_motion.near_entry import equal
from route3_ff_motion.post_factors import COORDS, DEST
from route3_ff_motion.rack_atb import source
from route3_ff_motion.stability import HOME as STABLE
from route3_ff_motion.stability import read
from route3_ff_motion.subject import FIXED

CLI = ROOT / "scripts/route3_ff_motion_video.py"
OUTPUT = DEST / "entry"


def reserve(src, dst):
    with src.open("rb") as f, dst.open("xb") as g:
        shutil.copyfileobj(f, g)


def launch(folder, label, *args, check=None):
    target = OUTPUT / label
    cached = target / "public.json"
    if cached.exists():
        return read(cached)
    tmp = folder / label
    with (folder / (label + ".log")).open("x") as log:
        cmd = [sys.executable, str(CLI), str(tmp), *map(str, args)]
        if check:
            cmd.append("--png")
        attempt = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    if attempt.returncode:
        print((folder / (label + ".log")).read_text()[-1500:], flush=True)
        attempt.check_returncode()
    run = read(tmp / "run.json")
    capture = cv2.VideoCapture(str(tmp / "bokeh.mp4"))
    count = 0
    while True:
        ok, img = capture.read()
        if not ok:
            break
        assert img.shape == (720, 1280, 3) and img.std() > 1
        count += 1
    capture.release()
    assert count == run["count"] and run["preset"] == "local32"
    selected = None
    if check:
        selected = []
        for j, x, y, _ in COORDS:
            full = cv2.imread(str(tmp / f"frames/{j:05}.png"))[:, :, ::-1]
            with np.load(DEST / f"local-{j:02}.npz") as z:
                area = full[y - 50 : y + 135, x - 94 : x + 95]
                err = abs(area.astype("i") - z[check])
                selected.append([int(err.max()), int(np.count_nonzero(err))])
        assert not any(r[0] for r in selected), selected
    report = {
        k: run[k]
        for k in (
            "count",
            "shape",
            "samples",
            "f_number",
            "cached",
            "total_s",
            "render_and_encode_s",
            "peak_render_reserved_gib",
            "dense_retries",
            "cuda_fallbacks",
            "cache_saved",
        )
    }
    report.update(
        checked=selected,
        active=run.get("near_response", {}).get("active"),
        bytes=(tmp / "bokeh.mp4").stat().st_size,
    )
    target.mkdir()
    for k in ["run.json", "bokeh.mp4"]:
        reserve(tmp / k, target / k)
    reserve(folder / (label + ".log"), OUTPUT / (label + ".log"))
    put(cached, report)
    print(label, report, flush=True)
    return report


def main():
    cv2.setNumThreads(1)
    OUTPUT.mkdir(exist_ok=True)
    # The public local path loads its CUDA extension from the output directory.
    # The in-memory filesystem is mounted noexec on the evaluation host.
    with tempfile.TemporaryDirectory(dir=OUTPUT, prefix="ff-post-entry-") as work:
        root = Path(work)
        shots = {}
        original = source("libby")
        for variant in ("S32", "angular", "spatial"):
            options = ["--preset", "local32"]
            if variant != "S32":
                options += ["--near-response", variant]
            key = variant if variant == "S32" else "supervised_" + variant
            shots[variant] = launch(root, variant, "--reuse", original, *options, check=key)
        shots["swan"] = launch(root, "swan", "--reuse", R3 / "e2e/R3", "--near-response", "angular")
        shots["swan"]["equal_prior"] = equal(OUTPUT / "swan", STABLE / "preset-32")
        shots["closed"] = launch(
            root, "closed", "--reuse", original, "--near-response", "angular", "--f-number", "inf"
        )
        shots["direct"] = launch(
            root,
            "direct",
            "--source",
            original / "input",
            "--point",
            *FIXED["libby"],
            "--no-cache",
            "--near-response",
            "angular",
        )
        shots["direct"]["equal_cached"] = equal(OUTPUT / "direct", OUTPUT / "angular")
        assert shots["angular"]["active"] and shots["spatial"]["active"]
        assert not shots["swan"]["active"] and not shots["closed"]["active"]
        put(OUTPUT / "entry.json", shots)
        print("identical", shots["swan"]["equal_prior"], shots["direct"]["equal_cached"], flush=True)


if __name__ == "__main__":
    main()
