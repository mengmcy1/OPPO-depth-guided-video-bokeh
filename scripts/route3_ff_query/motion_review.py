"""Build an offline comparison from measured RGB images. No network or video codecs."""

import argparse
import base64
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .motion_variants import TIMES, frame_path, read_frames
from .occlusion_review import encode

REAL = {
    "libby": ("隔栏奔跑", "比较柱子经过脸部和身体时的轮廓。"),
    "goat": ("山羊", "检查羊角、毛发和石头边缘。"),
    "dog": ("跑犬", "注意小腿和地面之间的浅色边缘。"),
    "blackswan": ("天鹅", "注意头顶、颈部和水面的连续性。"),
}
SYNTH = {
    2: ("雪山与细杆", "远焦时雪山应清晰。对比细杆遮挡处的雪山纹理和残余细线。"),
    26: ("树影与栏杆", "注意两根杆在焦点移动时能否保持连续。"),
    18: ("狮群与瀑布", "主体跟踪不完整，观察遮挡与主体选择的影响。"),
    1: ("骆驼与细带", "与主体一起移动的细带容易被当作独立的前挡。"),
    25: ("相机横移", "切到第 3 帧，选择「开关 Query」和「无损局部」，留意右下方的绿色亮斑。"),
}
SIZE = (320, 180)


def clip_window(x, y):
    w, h = SIZE
    return np.s_[int(np.clip(y - h / 2, 0, 576 - h)):int(np.clip(y - h / 2, 0, 576 - h)) + h,
                 int(np.clip(x - w / 2, 0, 1024 - w)):int(np.clip(x - w / 2, 0, 1024 - w)) + w]


def rgb(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return cv2.resize(image, (1024, 576), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]


def preview(a):
    small = cv2.resize(a, (768, 432), interpolation=cv2.INTER_AREA)
    ok, b = cv2.imencode(".webp", small[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 88])
    if not ok:
        raise ValueError("Missing WebP encoder")
    return base64.b64encode(b).decode("ascii")


def collect(args, key, j, prior):
    root = args.root
    if prior:
        code = f"take-{key:02d}"
        folder = args.data / "more" / code
        pictures = read_frames(frame_path(root / args.run, code, prior, j))
        pictures["input"] = cv2.resize(
            cv2.imread(str(folder / f"input/{j + 1:05}.png"))[:, :, ::-1], (1024, 576), interpolation=cv2.INTER_AREA
        )
        pictures["ATB"] = np.load(folder / f"ATB-cluster-{prior}.npy", "r")[j]
        pictures["gt"] = np.load(folder / "target.npy", "r")[j]
        # Same inspection crop for all arms. Include both positive and negative examples.
        x, y = {1: (740, 301), 2: (555, 102), 25: (541, 439), 26: (567, 318)}.get(key, (552, 265))
    else:
        folder = args.source / "eval" / key
        pictures = read_frames(root / ("real-" + args.run) / key / f"{j:05}.npz")
        pictures["input"] = rgb(folder / f"rgb/{j:05}.jpg")
        pictures["ATB"] = rgb(args.data / "davis/renders/autoATB" / key / f"{j:05}.png")
        # Annotations localize *inspection* crops only. Do not use in inference.
        mask = cv2.imread(str(folder / f"mask/{j:05}.png"), cv2.IMREAD_GRAYSCALE)
        yy, xx = np.where(cv2.resize(mask, (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 127)
        if key in ("goat", "blackswan"):
            x, y = np.median(xx[yy < yy.min() + 25]), yy.min() + 58
        elif key == "dog":
            x, y = np.median(xx[yy > yy.max() - 32]), yy.max() - 62
        else:
            x, y = np.median(xx) + 32, np.median(yy) - 22
    section = clip_window(x, y)
    frame = {"index": int(j + 1), "choice": {}, "views": []}
    seen = []
    methods = ["input", "off", "on", "motion_gs", "recovered", "motion_2d", "ATB"]
    if "motion_2d_after" in pictures:
        methods.extend(["motion_2d_after", "push_after"])
    if prior:
        methods += ["gt", "shuffled"]
    for k in methods:
        a = pictures[k]
        if a.shape != (576, 1024, 3) or a.dtype != np.uint8:
            raise ValueError((key, j, k, a.shape, a.dtype))
        idx = next((i for i, value in enumerate(seen) if np.array_equal(value, a)), None)
        if idx is None:
            idx = len(seen)
            seen.append(a)
            frame["views"].append([preview(a), encode(a[section])])
        frame["choice"][k] = idx
    return frame


def run(args):
    cv2.setNumThreads(1)
    content = []
    with ThreadPoolExecutor(5) as pool:
        for task in list(REAL) + list(SYNTH):
            real = task in REAL
            title, tip = (REAL if real else SYNTH)[task]
            prior = None if real else "dpL" if task in (1, 2, 25) else "vda"
            frames = list(range(25)) if real else TIMES
            batch = list(pool.map(lambda j: collect(args, task, j, prior), frames))
            meta = task if real else f"take-{task:02d}"
            text = "VDA" if prior in (None, "vda") else "Depth Pro 2 L"
            identical = sum(f["choice"]["motion_gs"] == f["choice"]["on"] for f in batch)
            content.append(dict(name=title, key=meta, prior=text, real=real, tip=tip, frames=batch, equal=identical))
            print(meta, text, len(batch), identical, flush=True)
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__FRAMES__") == 1
    with args.out.open("x") as f:
        f.write(template.replace("__FRAMES__", json.dumps(content, ensure_ascii=False, separators=(",", ":"))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "source", "root", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--run", default="motion")
    run(p.parse_args())
