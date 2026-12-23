"""Review native-aspect predictions from the actual video entry, outside the resized benchmark."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.ff_query_inference import resize
from src.ff_video_io import read_clip

from .motion_variants import PRIORS
from .near_distance_rope import samples
from .stats import read
from .surface_summary import once


def fetch(path):
    f = cv2.imread(str(path))
    if f is None:
        raise FileNotFoundError(path)
    return f[:, :, ::-1]


def emit(home, k, im):
    if im.shape != (424, 1024, 3):
        raise ValueError("Native aspect changed")
    f = home / (k + ".webp")
    if f.exists():
        np.testing.assert_array_equal(fetch(f), im)
        return
    ok, blob = cv2.imencode(".webp", im[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 101])
    if not ok:
        raise OSError(f)
    with f.open("xb") as stream:
        stream.write(blob.tobytes())


def same(src, dst):
    if not dst.exists():
        os.link(src, dst)
    if not dst.samefile(src):
        raise FileExistsError(dst)


def evaluate(args):
    cv2.setNumThreads(1)
    shots = args.out / "public"
    raw = read_clip(args.davis / "JPEGImages/Full-Resolution/shooting", 25)[0]
    video = np.stack([resize(x)[76:500] for x in raw])
    dest = args.site
    dest.mkdir(parents=True, exist_ok=True)
    corrected = args.variant
    models = {"old": "-old", "new": corrected}
    items = {}
    captures = {}
    replay = {}
    for p in PRIORS:
        for tag, suffix in models.items():
            key = p + "-" + tag
            home = shots / ("shooting-" + p + suffix)
            data = read(home / "run.json")
            if data["frame_wh"] != [1024, 424] or data["closed_max"] != 0:
                raise ValueError(key)
            if tag == "new":
                captures[p] = data["steady_near"]
            a = np.stack([fetch(home / f"take-00/{j:05}.png") for j in range(25)])
            np.testing.assert_array_equal(a, video)
            for slot in [1, 2]:
                name = key + str(slot)
                items[name] = home / f"take-{slot:02}"
                movie = home / f"take-{slot:02}.mp4"
                same(movie, dest / (name + ".mp4"))
                cap = cv2.VideoCapture(str(movie))
                try:
                    n = 0
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        assert frame.shape == (424, 1024, 3)
                        n += 1
                    assert n == 25
                finally:
                    cap.release()
            if tag == "new":
                for slot in range(3):
                    shot = fetch(shots / f"replay-{p}{suffix}/aperture-{slot:02}-focus-00.png")[76:500]
                    expected = fetch(home / f"take-{slot:02}/00012.png")
                    replay[p + str(slot)] = int(cv2.absdiff(shot, expected).max())
                    np.testing.assert_array_equal(shot, expected)

    def one(j):
        with Image.open(args.davis / f"Annotations/Full-Resolution/shooting/{j:05}.png") as z:
            ids = cv2.resize(np.asarray(z), (1024, 424), interpolation=cv2.INTER_NEAREST_EXACT)
        mask, measure = samples(video[j], ids)
        result = {"pixels": int(mask.sum())}
        emit(dest, f"raw-{j:02}", video[j])
        for key, path in items.items():
            x = fetch(path / f"{j:05}.png")
            result[key] = measure(x)
            emit(dest, f"{key}-{j:02}", x)
        return result

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(one, range(25)))
    final = {}
    series = {}
    for k in items:
        r = np.array([x[k]["radius"] for x in rows])
        step = abs(np.diff(r))
        series[k] = r.tolist()
        final[k] = dict(
            median=float(np.median(r)),
            change=float(step.mean()),
            above3=int(np.sum(step > 3)),
            ceiling=int(np.sum(r >= 9)),
            fit=float(np.median([x[k]["relative_rms"] for x in rows])),
        )
    summary = dict(scores=final, geometry=captures, repeat=replay)
    data = dict(results=rows, summary=summary)
    path = shots / ("check" + corrected + ".json")
    once(path, json.dumps(data, ensure_ascii=False, indent=1))
    page = Path(__file__).with_suffix(".html").read_text().replace("__RADIUS__", json.dumps(series))
    if corrected == "-brief":
        page = page.replace("近层时序修正", "近层短时检测复核").replace("切换修正", "含短时修正")
        page = page.replace(
            "注意下排第 17、18 帧的残余模糊。", "下排第 17、18 帧现已纳入修正。留意最后几帧的变化。"
        )
        page = page.replace(
            '<a href="../near/index.html">厚度诊断 ↗</a>',
            '<a href="../near-native/index.html">不处理短时检测 ↗</a>',
        )
    once(dest / "index.html", page)
    print("verified", len(rows), len(items), max(replay.values()), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "davis", "site"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--variant", default="")
    evaluate(cli.parse_args())
