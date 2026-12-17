"""Aperture controls on four registered real frames.

ATB uses the complete source clips, with a constant native integer K.
The centre frame shown is the only retained ATB output. All measurements
are made before display compression, on the common evaluation grid.
"""

import argparse
import base64
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import OUT, ROOT, put

HOME = ROOT / "outputs/route3-ff-camera-2026-12-17"
DEST = HOME / "strength"
CACHE = HOME.parent / "route3-ff-reveal-2026-12-17/cache"
# Name, frame, zoom centre and subject-side detail of interest.
PROBE = {
    "goat": ("山羊", 10, 286, 527, "观察左下石头的外缘和远处山坡。"),
    "dog": ("跑犬", 34, 0, 0, "白爪原本就有运动拖影。对照原片看脚趾和左侧白边。"),
    "libby": ("隔栏", 27, 563, 410, "看绿柱与后腿的交界。连续性需回到视频检查。"),
    "swan": ("天鹅", 16, 600, 182, "看绿叶背景有无颗粒，颈部羽毛是否还清晰。"),
}
STEPS = (8, 16, 32)


def store_view(name, im, raw, mask):
    if im.shape == (576, 1024, 3):
        common = im
    else:
        common = cv2.resize(im, (1024, 576), interpolation=cv2.INTER_AREA)

    def high(rgb):
        y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f")
        return abs(y - cv2.blur(y, (3, 3)))

    original = high(cv2.resize(raw, (1024, 576), interpolation=cv2.INTER_AREA))
    current = high(common)
    resized = cv2.resize(mask.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT)
    inside = cv2.distanceTransform(resized, cv2.DIST_L2, 5) > 4
    outside = cv2.distanceTransform(1 - resized, cv2.DIST_L2, 5) > 20
    values = {}
    for tag, roi in (("subject", inside), ("outer", outside)):
        values[tag] = float(current[roi].mean() / original[roi].mean())
    view = cv2.resize(im, (1280, 720), interpolation=cv2.INTER_CUBIC)
    success, v = cv2.imencode(".webp", view[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 96])
    if not success:
        raise OSError
    with (DEST / (name + ".webp")).open("xb") as stream:
        stream.write(v)
    return values


def source(code):
    base = OUT / code / "input"
    j = PROBE[code][1]
    raw = cv2.imread(str(base / f"{j:05d}.png"))[:, :, ::-1].copy()
    mask = np.load(CACHE / code / "track.npz")["masks"]
    with np.load(base / "controls.npz") as z:
        q = z["q"]
        focus = z["focus"]
    assert raw.shape == (720, 1280, 3) and q.shape == mask.shape and len(focus) == len(q)
    return base, raw, mask, q, focus


@torch.inference_mode()
def atb(code):
    import route3_v2data_baseline_dev3_video as video
    from route3_v2data_bokeh_dev15 import configure_gpu

    rev = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
    assert rev == video.FROZEN["author_commit"]
    configure_gpu(30)
    torch.manual_seed(0)
    net = video.get_pipeline()
    folder, raw, m, q, fd = source(code)
    images = [folder / f"{i + 1:05d}.png" for i in range(len(q))]
    j = PROBE[code][1]
    for k in STEPS:
        name = f"{code}-ATB-{k}"
        if (DEST / (name + ".json")).exists():
            continue
        if k == 16:
            frame = cv2.imread(str(OUT / code / f"atb/{j:05d}.png"))[:, :, ::-1]
        else:
            with tempfile.TemporaryDirectory(dir=DEST) as t:
                torch.manual_seed(0)
                frames, _ = video.run_clip(net, Path(t), images, q, fd, [float(k)] * len(q), 4, 2, [j])
                frame = frames[j]
        stats = store_view(name, frame, raw, m[j - 1])
        put(DEST / (name + ".json"), stats)
        print(name, stats, flush=True)


@torch.inference_mode()
def local():
    from route3_ff_controlled import RADIUS

    from route3_ff_motion.camera import NETS, RUN
    from route3_ff_motion.render import Render
    from src.ff_disparity import background_gain
    from src.ff_subject import distance_at, pair

    model = Render(
        RUN / "kernel",
        {**NETS, "weights": HOME / "matched/net.pt"},
        ("adaptive",),
        device_controls=True,
        prune=True,
    )
    for code, (_, j, *_) in PROBE.items():
        path = DEST / (code + ".json")
        if path.exists():
            continue
        _, raw, m, q, fd = source(code)
        i = j - 1
        store_view(code + "-raw", raw, raw, m[i])
        target = background_gain(q, fd, m, RADIUS, 1.0)["native_px"]
        series = {}
        for k in STEPS:
            desired = target * k / 16
            calibration = background_gain(q, fd, m, RADIUS, desired)
            ratio = calibration["gain"]
            np.testing.assert_allclose(ratio, k / 16, rtol=1.0e-7)
            img = model(
                raw[:, :, ::-1].copy(),
                None,
                None,
                m[i],
                q[i].astype("f") / 255.0,
                float(fd[i]),
                strength=RADIUS * ratio,
                adjacent=pair(m, i, distance_at(m)),
                samples=32,
                scheme="split",
            )["adaptive"]
            if k == 16:
                if code == "goat":
                    panel = cv2.imread(str(HOME / "probes-split/goat.png"))[:, :, ::-1]
                    np.testing.assert_array_equal(img[330:720, :525], panel[1170:1560, :525])
                else:
                    with np.load(HOME / f"show/{code}-{j:03d}.npz") as r:
                        y, x, h, w = r["box"]
                        np.testing.assert_array_equal(img[y : y + h, x : x + w], r["S32"])
            stats = store_view(f"{code}-local-{k}", img, raw, m[i])
            series[str(k)] = {"control": calibration, **stats}
        put(path, series)
        print(code, series, flush=True)
    print("fallbacks", model.fast.fallbacks)


def web():
    items = {}
    for code, (title, j, left, top, note) in PROBE.items():
        if not left:
            with np.load(HOME / f"show/dog-{j:03}.npz") as f:
                y, x, h, w = f["box"]
                left, top = int(x + w // 2), int(y + h // 2)

        def embedded(s, code=code):
            data = (DEST / f"{code}-{s}.webp").read_bytes()
            return "data:image/webp;base64," + base64.b64encode(data).decode("ascii")

        rows = json.loads((DEST / (code + ".json")).read_text())
        views = {}
        for k in STEPS:
            views[k] = {
                "ATB": embedded("ATB-" + str(k)),
                "local": embedded("local-" + str(k)),
                "radius": rows[str(k)]["control"]["applied_px"],
            }
        items[code] = {
            "name": title,
            "j": j,
            "x": left,
            "y": top,
            "note": note,
            "raw": embedded("raw"),
            "views": views,
        }
    page = Path(__file__).with_suffix(".html").read_text()
    with (DEST / "index.html").open("x") as f:
        f.write(page.replace("__PAYLOAD__", json.dumps(items, ensure_ascii=False, separators=(",", ":"))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=["web", "local", *PROBE])
    arg = p.parse_args()
    cv2.setNumThreads(1)
    DEST.mkdir(exist_ok=True)
    if arg.job == "web":
        web()
    elif arg.job == "local":
        local()
    else:
        atb(arg.job)
