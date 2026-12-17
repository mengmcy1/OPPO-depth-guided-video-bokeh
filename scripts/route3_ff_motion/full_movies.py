"""Produce one synchronized review movie and individual full-view movies without PNG dumps."""

import argparse
import subprocess
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from route3_ff_atb import put
from route3_ff_visuals import FONT

from route3_ff_motion.full_review import DEST, FPS, LABELS, LENGTH, PANEL, views
from route3_ff_motion.input_aperture_strength import SHOTS, key, rect

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
MODES = (*PANEL, "compare")
HOME = DEST / "movies"
LABEL = {"raw": "原片", "ATB": "ATB", "S32": "原固定跟焦", "single": "新版 · 局部调视差"}


def verify(path, count, shape):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - FPS) > 0.01:
            raise ValueError(path)
        n = 0
        ok, image = cap.read()
        while ok:
            assert image.shape[:2] == shape and image.max() > 20
            n += 1
            ok, image = cap.read()
        if n != count:
            raise ValueError((path, count, n))
    finally:
        cap.release()
    if path.suffix == ".mp4":
        stream = path.read_bytes()
        assert 0 < stream.find(b"moov") < stream.find(b"mdat")
    return dict(frames=n, bytes=path.stat().st_size, width=shape[1], height=shape[0], fps=FPS)


@contextmanager
def encoder(path, shape, *, fps=FPS, crf=15):
    h, w = shape
    cmd = [
        FFMPEG,
        "-loglevel",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-filter_threads",
        "1",
        "-vf",
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-threads",
        "2",
        "-g",
        "12",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-level:v",
        "4.1",
        "-preset",
        "fast",
        "-x264-params",
        "scenecut=0",
        "-crf",
        str(crf),
        "-movflags",
        "+faststart",
        str(path),
    ]
    child = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def append(rgb):
        assert rgb.shape == (h, w, 3) and rgb.dtype == np.uint8
        child.stdin.write(memoryview(np.ascontiguousarray(rgb)).cast("B"))

    try:
        with child.stdin:
            yield append
    finally:
        code = child.wait()
    if code:
        raise RuntimeError(f"Encoder failed with {code}")


@lru_cache(maxsize=4)
def font(n=19):
    return ImageFont.truetype(str(FONT), n, index=2)


def quad(frames, name, j, total=None, captions=LABEL):
    # Top and bottom bars are separate from the source, so the whole field of view remains visible.
    canvas = Image.new("RGB", (1600, 976), "#0d161d")
    labels = ImageDraw.Draw(canvas)
    for i, k in enumerate(PANEL):
        a = 4 + (i % 2) * 800
        b = (i // 2) * 488
        img = cv2.resize(frames[k], (792, 446), interpolation=cv2.INTER_AREA)
        canvas.paste(Image.fromarray(img), (a, b + 38))
        labels.text(
            (a + 12, b + 18), captions[k], font=font(), fill="#86e7ce" if i == 3 else "#e6eef3", anchor="lm"
        )
        if i == 0:
            labels.text(
                (a + 777, b + 18),
                f"{LABELS[name]}    {j:02d} / {total or LENGTH[name]}",
                font=font(17),
                fill="#cedde5",
                anchor="rm",
            )
    return np.asarray(canvas)


def generate(name, base):
    assert (base / name / "complete.json").is_file()

    def frames(j):
        ims = views(name, j, base)
        if abs(j - SHOTS[name]) <= 1:
            x, y, w, h = rect(name, j)
            with np.load(key(name, 16, j)) as prev:
                for k in PANEL:
                    np.testing.assert_array_equal(ims[k][y : y + h, x : x + w], prev[k])
        return ims

    encode_set(name, HOME / name, LENGTH[name], frames, LABEL)


def encode_set(name, folder, n, frames, captions):
    folder.mkdir(parents=True, exist_ok=True)
    shapes = {k: ((976, 1600) if k == "compare" else (720, 1280)) for k in MODES}
    with ExitStack() as stack:
        handles = {
            k: stack.enter_context(encoder(folder / (k + ".mp4"), shapes[k], crf=16 if k == "raw" else 15))
            for k in MODES
            if not (folder / (k + ".mp4")).exists()
        }
        for j in range(1, n + 1):
            ims = frames(j)
            ims["compare"] = quad(ims, name, j, n, captions)
            for k, write in handles.items():
                write(ims[k])
            if j == 1:
                for k, im in ims.items():
                    path = folder / (k + ".webp")
                    if not path.exists():
                        assert cv2.imwrite(
                            str(path),
                            cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)[
                                :, :, ::-1
                            ],
                            [cv2.IMWRITE_WEBP_QUALITY, 87],
                        )
    report = {}
    for k in MODES:
        report[k] = verify(folder / (k + ".mp4"), n, shapes[k])
        print(name, k, report[k], flush=True)
    if not (folder / "mp4.json").exists():
        put(folder / "mp4.json", report)


def webm(name, *, folder=None, count=None):
    # A separate bitstream for browsers without a licensed H.264 decoder.
    folder = folder or HOME / name
    report = {}
    for k in MODES:
        src = folder / (k + ".mp4")
        target = folder / (k + ".webm")
        shape = (976, 1600) if k == "compare" else (720, 1280)
        if not target.exists():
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
                    str(src),
                    "-an",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:v",
                    "libvpx-vp9",
                    "-crf",
                    "19",
                    "-b:v",
                    "0",
                    "-row-mt",
                    "1",
                    "-g",
                    "12",
                    "-tile-columns",
                    "2",
                    "-threads",
                    "6",
                    "-speed",
                    "5",
                    "-deadline",
                    "good",
                    "-lag-in-frames",
                    "0",
                    str(target),
                ],
                check=True,
            )
        report[k] = verify(target, count or LENGTH[name], shape)
        print("fallback", name, k, report[k], flush=True)
    if not (folder / "webm.json").exists():
        put(folder / "webm.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("names", nargs="+", choices=list(LABELS))
    parser.add_argument("--webm", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for name in args.names:
        if args.webm:
            webm(name)
        else:
            generate(name, args.base)
