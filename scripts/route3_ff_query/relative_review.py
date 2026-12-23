"""Show all triggered controls, including examples where calibration makes quality worse."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .continuity_review import difference, export_frame, publish
from .motion_variants import frame_path
from .order_measure import truth
from .relative_replay import cameras, raw
from .signed_insert import replayed
from .stats import read
from .surface_summary import once

CASES = {
    "take-19": (
        "黑熊",
        13,
        676,
        34,
        "第 13→14 帧，背景木板和熊身的相对清晰度发生突变。切到视差标尺查看归一化后的饱和区。",
    ),
    "take-14": ("猫与细杆", 14, 332, 153, "反例。标尺变化更平滑，但两种修正的全图 PSNR 都下降。"),
    "take-30": ("猴与双杆", 13, 368, 130, "主体后方大面积均匀背景。观察两根蓝色细杆的清晰程度。"),
    "take-46": ("鹿与双杆", 13, 371, 112, "原素材有直线裁边，右侧细杆穿过头部。"),
    "path-13": ("楼间穿行", 13, 137, 170, "层序随时间改变。直接将同一间距用于全片，拉焦有明显损失。"),
    "path-16": ("墙与竖杆", 13, 388, 103, "跟焦时控制比拉焦时更难，列头可选择跟焦成片。"),
    "path-21": ("岩壁与骆驼", 13, 167, 171, "反例。盲目统一全片间距明显伤害主体清晰度，保守规则没有启用。"),
    "drone": ("货柜前", 13, 44, 138, "实拍拉焦诊断。注意画面左边的人与他身后的陈列柜。"),
    "dogs-scale": ("秤旁的狗", 13, 342, 96, "观察秤和狗的轮廓。原片有多只动物。"),
    "rollerblade": ("轮滑", 13, 283, 132, "运动主体附近还有不同距离的背景墙。"),
    "scooter-board": ("坐姿滑行", 13, 405, 80, "人物外轮廓与附近行人发生交错。"),
    "snowboard": ("雪地", 13, 390, 48, "注意黑色袖子与雪地的边界。"),
}
LABELS = dict(
    raw="原片",
    base="原标尺",
    clip="原间距的中位数",
    relative="相对间距中位数",
    gt="光学参考",
    delta="原间距法改变量 ×6",
    effect="相对间距法改变量 ×6",
    base_hold="跟焦 · 原版",
    relative_hold="跟焦 · 相对间距",
    gt_hold="跟焦 · 参考",
    disparity="输入视差",
    q_base="原标尺视差",
    q_clip="原间距法视差",
    q_relative="相对间距视差",
    atb="ATB · 原标尺",
)


def group_of(config, k):
    folders = list((config.out / "camera").glob("*/" + k))
    if len(folders) != 1:
        raise ValueError(k)
    return folders[0].parent.name


def emit(dest, j, images, box):
    for name, op in (("delta", "clip"), ("effect", "relative")):
        images[name] = difference(images["base"], images[op])
    return export_frame(dest, j, images, box)


def maps(v):
    return cv2.cvtColor(np.rint(v * 255.0).clip(0, 255).astype("uint8"), cv2.COLOR_GRAY2RGB)


def sequence(args, group, k, p, paths):
    controls, _ = cameras(args, group, k, p, read(args.out / f"camera/{group}/{k}/{p}.json"))
    real = group in ("real", "extra")
    args.dynamic = group == "dynamic"
    args.series = "synth" if not real else "real"
    source = raw(args, k, group)
    if group == "synth":
        gt = np.load(args.data / f"more/{k}/target.npy", mmap_mode="r")
        atb = np.load(args.data / f"more/{k}/ATB-cluster-{p}.npy", mmap_mode="r")
    for j in range(25):
        row = dict(raw=source[j], disparity=maps(controls["original"].q[j]))
        for a, c in controls.items():
            row["q_" + ("base" if a == "original" else a)] = maps(c.guide[j])
        path = frame_path(paths, k, p, j)
        patches = {}
        if path.exists():
            with np.load(path) as f:
                patches = {key: f[key] for key in f}
        if real:
            old = {t: patches["base_" + t] for t in ("hold", "pull")}
        else:
            old = replayed(args, k, p, j)
        row["base"] = old["native" if group == "synth" else "pull"]
        for m in ("relative", "clip"):
            key = m if group == "synth" else m + "_pull"
            row[m] = row["base"] + patches[key] if key in patches else row["base"]
        if "hold" in old:
            row["base_hold"] = old["hold"]
            row["relative_hold"] = old["hold"] + patches.get("relative_hold", np.uint8(0))
        if group == "synth":
            row.update(gt=gt[j], atb=atb[j])
        if group == "dynamic":
            _, ref, _ = truth(args.dev / f"dev/{k}/truth/{j + 1:02}.npz")
            row.update(gt=ref["pull"], gt_hold=ref["hold"])
        yield row


def run(args):
    cv2.setNumThreads(1)
    out = {}
    with ThreadPoolExecutor(4) as pool:
        for k, (title, start, x, y, note) in CASES.items():
            group = group_of(args, k)
            sub = group in ("real", "extra")
            if args.only_synthetic and sub:
                continue
            paths = args.out / ("native/lens" if group == "dynamic" else "lens/" + group)
            done = paths / k / ("done.json" if group == "dynamic" else "ready.json")
            if args.available and not done.is_file():
                continue
            meta = read(done)
            tag = "实拍" if sub else "动态" if group == "dynamic" else "合成"
            use = any(z["mode"] == "relative" for z in meta["info"].values())
            entry = dict(
                name=title,
                start=start,
                series=tag,
                prior=meta["active"][0],
                note=note + (" 保守规则使用相对间距。" if use else " 保守规则保留原版。"),
                frames={},
            )
            for p in meta["active"]:
                dest = args.site / (k + "-" + p)
                dest.mkdir(parents=True, exist_ok=True)
                cache = dest / "frames.json"
                box = [x, y, 284, 220]
                if not cache.is_file():
                    queue = []
                    for j, row in enumerate(sequence(args, group, k, p, paths)):
                        queue.append(pool.submit(emit, dest, j, row, box))
                    rows = [t.result() for t in queue]
                    assert len(rows) == 25
                    once(cache, json.dumps(rows, ensure_ascii=False, separators=(",", ":")))
                entry["frames"][p] = read(cache)
            print(k, meta["active"], flush=True)
            out[k] = entry
    if args.available:
        return
    if not args.only_synthetic:
        expected = {
            (r["code"], r["prior"])
            for f in (args.out / "camera").glob("*/*/*.json")
            if (r := read(f)).get("active")
        }
        if expected != {(k, p) for k in out for p in out[k]["frames"]}:
            raise ValueError("Missing triggered case")
    publish(
        args.site,
        "连续拉焦　/　距离标尺失效的片段",
        out,
        LABELS,
        ["raw", "base", "clip", "relative"],
        "原版、全片取原间距中位数、先减主体视差再取中位数。只展示原标尺失效的深度输入，未选入的组合保持原片。灰度越亮表示越近，黑白截断不代表实际距离。实拍无光学真值，本页另设拉焦，和固定强度评分分开。",
        link="../reader/index.html#take-19",
        link_name="视频 Query 对照",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in (
        "out",
        "data",
        "dev",
        "root",
        "source",
        "real",
        "site",
        "visibility",
        "guard",
        "poles",
        "earlier",
        "baseline",
        "archive",
        "previous",
    ):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--only-synthetic", action="store_true")
    cli.add_argument("--available", action="store_true")
    run(cli.parse_args())
