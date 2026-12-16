"""Synchronized full-shot contact sheets. Local review needs no video decoder."""

import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from route3_ff_atb_review import SIZES
from route3_ff_visuals import FONT

from route3_ff_motion.cache import RUN
from route3_ff_motion.new import COUNT, POINTS
from route3_ff_motion.review import LABELS, review_frame

TITLES = {
    "dog": "跑犬",
    "goat": "山羊",
    "swan": "天鹅",
    "libby": "隔栏奔跑",
    "horse": "白马跨栏",
    **dict(zip(POINTS, LABELS, strict=True)),
}
DEST = RUN / "reel"
VIDEO = "OPPO-3DGS-R3-comparison.mp4"


@lru_cache(maxsize=512)
def badge(text, bright=False):
    font = ImageFont.truetype(str(FONT), 24)
    w = 36 + int(font.getlength(text))
    im = Image.new("RGB", (w, 44), "#122329")
    ImageDraw.Draw(im).text((16, 20), text, fill="#aff3db" if bright else "#f4f9fb", font=font, anchor="lm")
    return np.asarray(im)


def full(code, i):
    name = DEST / code / f"{i:03d}.jpg"
    raw, v = review_frame(code, i, "evidence")
    parts = [raw, v["atb"], v["base"], v["adaptive"]]
    big = np.empty((1080, 1920, 3), "uint8")
    for j, (im, label) in enumerate(zip(parts, ("原片", "ATB", "A · 当前默认", "R3 · 候选"), strict=True)):
        y, x = 540 * (j // 2), 960 * (j % 2)
        big[y : y + 540, x : x + 960] = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
        tag = badge(label, j == 3)
        big[y + 8 : y + 52, x + 8 : x + 8 + tag.shape[1]] = tag
    tag = badge(f"{TITLES[code]}   /   {i:02d}")
    big[8:52, 952 - tag.shape[1] : 952] = tag
    small = cv2.resize(big, (1280, 720), interpolation=cv2.INTER_AREA)
    if not name.exists() and not cv2.imwrite(str(name), small[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 84]):
        raise OSError(name)
    return big


def build():
    cv2.setNumThreads(1)
    DEST.mkdir()
    meta = []
    # Show every sequence at the nominal speed and then at half speed.
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        "24",
        "-i",
        "pipe:0",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-threads",
        "5",
        "-preset",
        "veryfast",
        "-movflags",
        "+faststart",
        "-n",
        str(DEST / VIDEO),
    ]
    start = time.monotonic()
    seconds = 0.0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as film:
        for code, title in TITLES.items():
            n = SIZES.get(code, COUNT)
            meta.append({"key": code, "title": title, "n": n, "start": seconds})
            seconds += 3 * n / 24.0
            (DEST / code).mkdir()
            with ThreadPoolExecutor(3) as pool:
                frames = list(pool.map(lambda i, code=code: full(code, i), range(1, n + 1)))
            for repeat, label in [(1, "原速"), (2, "半速")]:
                tag = badge(label)
                for frame in frames:
                    frame[8:52, 1912 - tag.shape[1] : 1912] = tag
                    for _ in range(repeat):
                        film.stdin.write(memoryview(frame))
            del frames
            print(code, n, round(time.monotonic() - start, 2), flush=True)
        film.stdin.close()
        if film.wait():
            raise RuntimeError("Movie encoding failure")
    raw = json.dumps(meta, ensure_ascii=False)
    with (DEST / "clips.json").open("x") as f:
        f.write(raw)
    html = Path(__file__).with_suffix(".html").read_text().replace("__CLIPS__", raw).replace("__VIDEO__", VIDEO)
    with (DEST / "index.html").open("x") as f:
        f.write(html)


if __name__ == "__main__":
    build()
