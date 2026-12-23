"""Input-registered real-video diagnostics and synchronized image pairs.

All residual masks are shared between methods. DIS is computed from raw
sensor RGB only. The energy of a narrow contour is not a quality target.
The manually selected windows are for inspection and reporting only.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_step_history import previous_map
from src.ff_video_io import dump, read_clip

from .continuity_review import difference, export_frame, publish
from .stats import read

BOXES = {
    "leaves": ("叶尖", 494, 0),
    "fence": ("隔栏", 319, 203),
    "grid": ("左侧铁网", 101, 85),
    "leg": ("腿与草地", 350, 292),
}
CROPS = {"whole": (0, 0, 1024, 576), "top": (497, 0, 410, 200), "rail": (304, 160, 295, 343)}
LABELS = dict(
    raw="原片",
    base="基准",
    net="直接分层",
    review="逐点审核",
    motion="审核＋运动",
    shared="沿边共享",
    effect="共享变化 × 6",
    delta="直接分层变化 × 6",
    support="共享范围",
    general="通用近层",
    none="关闭备用近层",
    union="局部接管",
    events="运动接管范围",
    supplement="保留近处表面",
    fallback="只用通用近层",
    plain="始终不补近层",
    merged="局部合并",
    restore="仅补前景空位",
)


def band(z):
    kernel = np.ones((3, 3), np.uint8)
    m = cv2.dilate(z, kernel) - cv2.erode(z, kernel)

    def region(mask):
        return cv2.dilate(mask.astype("uint8"), np.ones((9, 9), "uint8")) > 0

    return (m > 1.15) & region((m < 1.1) & (z > 2)) & region((m < 1.1) & (z < -2)) & (abs(z) <= 1.0)


def gray(x):
    return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)


def sample(values, m):
    return [int(np.count_nonzero(m)), float(values[m].sum(dtype="d"))]


def support(current, previous):
    image = gray(current["raw"])
    h, w = image.shape
    span = {}
    aperture = band(current["z"])
    wide = cv2.dilate(aperture.astype("uint8"), np.ones((13, 13), "uint8")) > 0
    if previous is not None:
        # Assess output changes over reciprocal input tracks with modest
        # inter-frame input difference. No render informs the flow.
        positions, ok = previous_map(image, gray(previous["raw"]))

        def warp(x):
            return cv2.remap(x.astype("f"), positions, None, cv2.INTER_LINEAR)

        raw_change = image.astype("f") - warp(gray(previous["raw"]))
        ok &= abs(raw_change) <= 12
        active = wide | (warp(previous["band"]) > 0.5)
    for k, (x, y, n, l) in CROPS.items():
        m = np.zeros((h, w), bool)
        m[y : y + l, x : x + n] = True
        span[k] = (m, aperture & m)
        if previous is not None:
            span[k] += (m & ok, m & ok & active)
    rows = {}
    for k, im in current["images"].items():
        signal = gray(im).astype("f")
        lap = abs(cv2.Laplacian(signal, cv2.CV_32F))
        if previous is not None:
            temporal = abs(signal - warp(gray(previous["images"][k])))
            residual = abs(signal - warp(gray(previous["images"][k])) - raw_change)
        item = {}
        for tag, (m, b, *rest) in span.items():
            values = dict(sharp=sample(lap, b), all_sharp=sample(lap, m))
            if previous is not None:
                for name, q in zip(("all", "crossing"), rest, strict=True):
                    values[name] = sample(temporal, q)
                    values[name + "_excess"] = sample(residual, q)
            item[tag] = values
        rows[k] = item
    return rows, wide


def aggregate(rows, indices):
    out = {}
    for k, v in rows[-1]["metrics"].items():
        out[k] = {}
        for tag, metrics in v.items():
            record = {}
            for field in metrics:
                vals = [
                    rows[i]["metrics"][k][tag][field] for i in indices if field in rows[i]["metrics"][k][tag]
                ]
                if not vals:
                    continue
                n, total = np.asarray(vals).sum(0)
                record[field] = None if n == 0 else float(total / n)
                if k == "base":
                    record[field + "_n"] = int(n)
            out[k][tag] = record
    return out


def cross_frame(args, j, raw):
    with np.load(args.root / f"{j + 1:03}.npz") as f:
        base = f["base"]
        im = {"base": base}
        for key in ("net", "review", "motion", "shared"):
            im[key] = base + f[key] if key in f else base
        mask = f["weight_shared"] if "weight_shared" in f else np.zeros_like(base[:, :, 0])
        extra = dict(
            effect=difference(base, im["shared"]),
            delta=difference(base, im["net"]),
            support=np.repeat(mask[:, :, None], 3, 2),
        )
        return dict(images=im, raw=raw, z=f["z"].astype("f") / 512.0), extra


def run(args, read_frame=cross_frame, order=("raw", "base", "net", "shared")):
    begin = time.monotonic()
    video, *_ = read_clip(args.source, None)
    report = read(args.previous / "run.json")
    assert len(video) == report["frames"] == 49
    active = set(report["motion_cover"]["active_zero_based"])
    images = [cv2.resize(x, (1024, 576), interpolation=cv2.INTER_AREA) for x in video]
    args.dest.mkdir(parents=True, exist_ok=True)
    steps = []
    tasks = {k: [] for k in BOXES}
    old = None
    with ThreadPoolExecutor(4) as pool:
        for j, raw in enumerate(images):
            current, extra = read_frame(args, j, raw)
            scores, current["band"] = support(current, old)
            changed = bool(j and ((j - 1 in active) != (j in active)))
            steps.append(dict(index=j + 1, motion=j in active, switch=changed, metrics=scores))
            old = current
            if args.page:
                im = dict(raw=raw, **current["images"], **extra)
                for k, (title, x, y) in BOXES.items():
                    dest = args.page / k
                    dest.mkdir(exist_ok=True, parents=True)
                    tasks[k].append(pool.submit(export_frame, dest, j, im, [x, y, 310, 258]))
            if j % 8 == 0:
                print(j + 1, round(time.monotonic() - begin, 1), flush=True)
        if args.page:
            clips = {}
            for k, (title, x, y) in BOXES.items():
                clips[k] = dict(
                    name=title,
                    series="实拍",
                    start=27,
                    prior="dpL",
                    frames={"dpL": [q.result() for q in tasks[k]]},
                    note="同一段 49 帧实拍。第 29 至 32 帧观察运动分支的退出与恢复，画面本身存在运动模糊。",
                )
            publish(
                args.page,
                args.title,
                clips,
                LABELS,
                order,
                args.intro,
                link="../cross-steps/index.html",
                link_name="静态剖面",
            )
    stats = {
        k: aggregate(steps, idx)
        for k, idx in {
            "all": range(len(steps)),
            "motion": [i for i in range(len(steps)) if i in active],
            "general": [i for i in range(len(steps)) if i not in active],
            "switch": [i for i, r in enumerate(steps) if r["switch"]],
            "stable": [i for i, r in enumerate(steps) if i and not r["switch"]],
        }.items()
    }
    result = dict(frames=len(steps), motion=len(active), switches=sum(t["switch"] for t in steps), bins=stats)
    for f, data in [("summary.json", result), ("detail.json", steps)]:
        path = args.dest / f
        if path.is_file():
            assert read(path) == data
        else:
            dump(path, data)
    print("switches", result["switches"])
    for tag, x in stats["all"].items():
        print(
            tag,
            {k: round(x["top"][k], 4) for k in ("sharp", "all", "crossing", "crossing_excess")},
            round(x["whole"]["all"], 4),
        )


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "root", "previous", "dest"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--page", type=Path)
    cv2.setNumThreads(1)
    return cli


if __name__ == "__main__":
    args = parser().parse_args()
    args.title = "失焦边缘 · 49 帧"
    args.intro = "直接分层接纳所有跨越焦平面的可信台阶。沿边共享将相邻的颜色证据传播到同一条断边。可用下拉框查看逐点审核、运动确认或改动位置。"
    run(args)
