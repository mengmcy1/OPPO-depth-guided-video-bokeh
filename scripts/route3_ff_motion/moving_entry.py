"""Exercise the 720p entry on a held and a translated association without keeping frame caches."""

import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from route3_ff_atb import put
from route3_ff_visuals import writer

from route3_ff_motion.camera_report import R3
from route3_ff_motion.moving_source import DEST, inputs, planes
from route3_ff_motion.near_entry import equal, launch
from route3_ff_motion.rack_atb import OUT, source
from route3_ff_motion.rack_stress import stage

OUTPUT = DEST / "entry"


def main():
    cv2.setNumThreads(1)
    OUTPUT.mkdir(exist_ok=True)
    base = Path("/dev/shm")
    if not base.is_dir() or shutil.disk_usage(base).free < 1024**3:
        base = OUTPUT
    measurements = {}

    def run(label, *args, mode="moving", **kw):
        measurements[label] = launch(label, *args, mode=mode, destination=OUTPUT, **kw)

    with tempfile.TemporaryDirectory(prefix="ff-moving-cli-", dir=base) as temp:
        for code in ("moving-07", "moving-11", "moving-03"):
            folder = stage(code, Path(temp), generator=inputs)
            with np.load(DEST / (code + ".npz")) as z:
                np.savez_compressed(folder / "track.npz", masks=z["masks"])
                np.savez_compressed(folder / "input/controls.npz", focus=z["focus"], q=z["q"])
            put(folder / "clip.json", dict(count=11, geometry="local", roi=[0, 112, 512, 288], fps=24.0))
            run(code + "-before", "--reuse", folder, mode="tracked")
            run(code, "--reuse", folder)
            measurements[code]["same_mp4"] = equal(OUTPUT / code, OUTPUT / (code + "-before"))
            if code == "moving-07":
                run("closed", "--reuse", folder, "--f-number", "inf", frames=(10, 2))
                row = planes(code)[0]
                x, y = row["click"]
                path = folder / "source.mp4"
                with writer(path, 24) as video:
                    for im in sorted((folder / "input").glob("*.png")):
                        video.append_data(cv2.imread(str(im))[:, :, ::-1].copy())
                run("video", "--source", path, "--point", x / 1279, y / 719, "--no-cache")
                assert measurements["video"]["reopened_video"]
        for name, root, interval, prev in (
            ("swan", R3 / "e2e/R3", (5, 21), "auto-still"),
            ("libby", source("libby"), (6, 28), "auto-libby"),
        ):
            run(name, "--reuse", root, frames=interval)
            measurements[name]["same_mp4"] = equal(OUTPUT / name, OUT / prev)
    put(OUTPUT / "entry.json", measurements)


if __name__ == "__main__":
    main()
