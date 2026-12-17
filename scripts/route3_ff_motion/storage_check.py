"""Compare the CLI on identical MP4 input with and without retained frame caches."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from route3_ff_motion.camera_report import HOME, R3, ROOT


def input_clip():
    video = HOME / "storage-source.mp4"
    if not video.exists():
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-nostdin",
                "-n",
                "-loglevel",
                "error",
                "-framerate",
                "24",
                "-start_number",
                "1",
                "-i",
                str(R3 / "e2e/R3/input/%05d.png"),
                "-frames:v",
                "25",
                "-c:v",
                "libx264",
                "-crf",
                "13",
                "-preset",
                "fast",
                "-threads",
                "3",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(video),
            ],
            check=True,
        )
    return video


def measure(path):
    total = 0
    frames = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).lstat().st_size
                frames += int(name.endswith(".png"))
            except FileNotFoundError:
                pass
    return total, frames


def run(folder, video, reopen):
    command = [
        sys.executable,
        str(ROOT / "scripts/route3_ff_motion_video.py"),
        str(folder),
        "--source",
        str(video),
        "--point",
        ".4",
        ".66",
        "--preset",
        "local32",
    ]
    if reopen:
        command.append("--no-cache")
    peak = png = samples = 0
    values = None
    with subprocess.Popen(command, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"}) as child:
        while child.poll() is None:
            total, count = measure(folder)
            samples += 1
            peak = max(peak, total)
            png = max(png, count)
            if values is None:
                # Controls are closed before vda.json is created. Read once
                # from the running process's output without copying the cache.
                files = list(folder.glob("work-*/input/vda.json" if reopen else "input/vda.json"))
                if files:
                    control = files[0].parent
                    with (
                        np.load(control.parent / "track.npz") as masks,
                        np.load(control / "controls.npz") as controls,
                    ):
                        values = masks["masks"], controls["q"], controls["focus"]
            time.sleep(0.05)
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)
    run_info = json.loads((folder / "run.json").read_text())
    assert run_info["count"] == 25 and run_info["reopened_video"] == reopen
    assert values is not None and png == (0 if reopen else 25)
    if reopen:
        assert sorted(p.name for p in folder.iterdir()) == ["bokeh.mp4", "run.json"]
    return values, {
        "peak_payload_bytes": max(peak, measure(folder)[0]),
        "final_payload_bytes": measure(folder)[0],
        "png_peak": png,
        "observations": samples,
        "time_s": run_info["total_s"],
        "render_and_encode_s": run_info["render_and_encode_s"],
    }


def main():
    target = HOME / "storage.json"
    if target.exists():
        raise FileExistsError(target)
    video = input_clip()
    result = {
        "source_bytes": video.stat().st_size,
        "n": 25,
        "size": [1280, 720],
        "protocol": "local32 sequential, wall time from CLI. Logical sizes including assigned output tree at ~50 ms, excludes input. Raw inputs checked in decoded RGB.",
    }
    from route3_ff_motion_video import video_images

    with tempfile.TemporaryDirectory(dir=HOME, prefix="storage-") as name:
        root = Path(name)
        a, result["cache"] = run(root / "cache", video, False)
        for i, image in enumerate(video_images(video, 25, (1280, 720)), 1):
            raw = cv2.imread(str(root / "cache/input" / f"{i:05d}.png"))
            np.testing.assert_array_equal(image, raw)
        b, result["direct"] = run(root / "direct", video, True)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
        assert (root / "cache/bokeh.mp4").read_bytes() == (root / "direct/bokeh.mp4").read_bytes()
        result["exact"] = ["rgb", "masks", "q", "focus", "video_bytes"]
    with target.open("x") as f:
        json.dump(result, f, indent=2)
    print(result, flush=True)


if __name__ == "__main__":
    main()
