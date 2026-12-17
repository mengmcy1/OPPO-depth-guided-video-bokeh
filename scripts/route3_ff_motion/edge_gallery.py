"""Lossless pixel review for sparse edge artefacts, with separately encoded whole clips."""

import argparse
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from route3_ff_atb import put

from route3_ff_motion.full_movies import FFMPEG, encoder, verify
from route3_ff_motion.full_review import DEST, LENGTH, views
from route3_ff_motion.input_aperture_eval import source
from route3_ff_motion.plate_review import top

HOME = DEST / "edges-b"
BOXES = {
    "jump": (172, 510, 172, 176),
    "left": (0, 444, 376, 276),
    "middle": (348, 464, 424, 256),
    "right": (720, 290, 560, 304),
}
SWAN = (224, 116)
SIDE = 8
# These are from different single-factor experiments. No plate filtering
# in the rock comparison, and no modification of untracked steps on swan.
FIX = {"swan": "filter", "goat": "guarded-aa"}


def sheets(base, name, keys):
    size = 6 if name == "goat" else SIDE
    n = LENGTH[name]
    h = (n + size - 1) // size
    rects = BOXES if name == "goat" else {"swan": (0, 0, *SWAN)}
    masks = source(name)[3] if name == "swan" else None
    for key in keys:
        if (key == "reference" and name != "swan") or (key == "first" and name != "goat"):
            continue
        arrays = {tag: np.zeros((r[3] * h, r[2] * size, 3), "uint8") for tag, r in rects.items()}
        for i in range(n):
            if key == "fix":
                frame = np.load(base / name / f"{i + 1:03}-{FIX[name]}.npy", mmap_mode="r")
            elif key == "first":
                frame = np.load(base / name / f"{i + 1:03}-supported-aa.npy", mmap_mode="r")
            elif key == "reference":
                frame = np.load(base / name / f"{i + 1:03}-reference.npy")
            else:
                frame = views(name, i + 1, base)[key]
            if name == "swan" and key != "reference":
                u, v = top(masks[i])
                frame = frame[v - 68 : v + 48, u - 112 : u + 112]
            ay, ax = divmod(i, size)
            for tag, (x, y, w, l) in rects.items():
                arrays[tag][ay * l : (ay + 1) * l, ax * w : (ax + 1) * w] = frame[y : y + l, x : x + w]
        for tag, canvas in arrays.items():
            path = HOME / f"{tag}-{key}.webp"
            if not path.exists():
                ok, data = cv2.imencode(".webp", canvas[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 101])
                assert ok
                with path.open("xb") as fp:
                    fp.write(data.tobytes())
            np.testing.assert_array_equal(cv2.imread(str(path))[:, :, ::-1], canvas)
            print(tag, key, path.stat().st_size, flush=True)


def clip(base, name):
    video = HOME / f"{name}.mp4"
    if not video.exists():
        with encoder(video, (720, 1280), crf=13) as write:
            for j in range(1, LENGTH[name] + 1):
                write(np.load(base / name / f"{j:03}-{FIX[name]}.npy", mmap_mode="r"))
    info = {"mp4": verify(video, LENGTH[name], (720, 1280))}
    backup = video.with_suffix(".webm")
    if not backup.exists():
        subprocess.run(
            [
                FFMPEG,
                "-loglevel",
                "error",
                "-nostdin",
                "-n",
                "-threads",
                "2",
                "-i",
                str(video),
                "-an",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libvpx-vp9",
                "-crf",
                "17",
                "-b:v",
                "0",
                "-row-mt",
                "1",
                "-g",
                "12",
                "-threads",
                "6",
                "-speed",
                "5",
                "-deadline",
                "good",
                "-lag-in-frames",
                "0",
                str(backup),
            ],
            check=True,
        )
    info["webm"] = verify(backup, LENGTH[name], (720, 1280))
    path = DEST / name / "edge-film-b.json"
    if not path.exists():
        put(path, info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("name", choices=list(FIX))
    parser.add_argument("keys", nargs="+", choices=["single", "raw", "ATB", "fix", "first", "reference"])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    HOME.mkdir(exist_ok=True)
    sheets(args.base, args.name, args.keys)
    if "fix" in args.keys:
        clip(args.base, args.name)
    path = HOME / "index.html"
    page = Path(__file__).with_name("edge_gallery.html")
    if page.exists() and not path.exists():
        shutil.copyfile(page, path)


if __name__ == "__main__":
    main()
