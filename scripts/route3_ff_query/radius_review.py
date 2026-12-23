"""Reference-matched global aperture controls. The original revision stays selectable."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from .angular_video_gallery import CUTS
from .continuity_review import difference, export_frame
from .extra_defocus import earlier, extension
from .motion_variants import PRIORS
from .radius_calibrate import raw_rgb
from .radius_replay import gains
from .radius_score import frame
from .stats import read
from .surface_summary import once

NAMES = (
    "gold-fish",
    "shooting",
    "tuk-tuk",
    "lindy-hop",
    "boxing-fisheye",
    "crossing",
    "snowboard",
    "goat",
    "horn",
    "dog",
    "blackswan",
    "dog-agility",
    "libby",
)
LABELS = dict(
    raw="输入原片",
    atb="ATB",
    base="原 Query · 1 倍",
    paired="paired · 1 倍",
    base_gain="原 Query · 调整光圈",
    paired_gain="paired · 调整光圈",
    delta="改光圈 × 6",
    qdiff="换 Query × 6",
)
MODES = {
    "raw": [
        "原片 · ATB · 调整光圈",
        ["raw", "atb", "paired_gain"],
        "每套先验的倍率在原 50 段上估算后固定。按 Z 查看无损局部。",
    ],
    "power": [
        "paired · 同深度改光圈",
        ["atb", "paired", "paired_gain"],
        "中列和右列来自同一份高斯场景。只修改光圈半径和相应的光学预滤波。",
    ],
    "legacy": [
        "原 Query · 同深度改光圈",
        ["atb", "base", "base_gain"],
        "同一组固定倍率，复核调整对原版的影响。",
    ],
    "head": [
        "调整光圈 · 换 Query",
        ["atb", "base_gain", "paired_gain"],
        "同一行的两个高斯版本使用相同控制。ATB 使用原始强度。",
    ],
    "target": [
        "同标称强度 · 新旧版本",
        ["atb", "base", "paired"],
        "主表使用的同标称强度比较。两种算法的实际模糊程度有差别。",
    ],
    "delta": ["光圈改变量", ["paired", "paired_gain", "delta"], "右列为绝对颜色变化。放大六倍只为帮助定位。"],
    "qdiff": [
        "取色网络改变量",
        ["base_gain", "paired_gain", "qdiff"],
        "保持调整后的光圈不变。右列为不同 Query 的绝对差值，放大六倍。",
    ],
}


def emit(dest, j, images, box):
    for p in PRIORS:
        for output, a in (("delta", "paired"), ("qdiff", "base_gain")):
            images[p + "-" + output] = difference(images[p + "-" + a], images[p + "-paired_gain"])
    return export_frame(dest, j, images, box)["path"]


def build(args):
    cv2.setNumThreads(1)
    gain = gains(args.out)
    old = set(read(args.guard))
    clips = {}
    with ThreadPoolExecutor(4) as pool:
        for name in NAMES:
            k = name if name != "horn" else "goat"
            group = "real" if k in old else "extra"
            marker = args.out / ("examples" if k in old else "render") / k / "ready.json"
            if args.available and not marker.is_file():
                continue
            report = read(marker)
            if report["gain"] != gain or report["pinhole_max"]:
                raise ValueError(name)
            title, f, x, y, caption = CUTS[name]
            if name == "gold-fish":
                caption = "留意远处的水草和未选中的鱼鳍。不同列保持同一主体与同一焦点。"
            elif name == "dog-agility":
                caption = "前杆与跑犬交叉处。原版和 paired 共用成排栏杆处理。"
            box = [x, y, 310, 258]
            folder = args.site / name
            folder.mkdir(exist_ok=True, parents=True)
            cache = folder / "frames.json"
            if cache.is_file():
                paths = read(cache)
            else:
                load = earlier if k in old else extension
                video = {p: load(args, k, p)[3] for p in PRIORS}
                jobs = []
                for j in range(25):
                    media = {"raw": raw_rgb(args.source if k in old else args.root / "source", k, j)}
                    for p, fn in video.items():
                        for method, image in frame(args, k, p, j, fn, group=group).items():
                            media[p + "-" + method] = image
                    jobs.append(pool.submit(emit, folder, j, media, box))
                paths = [w.result() for w in jobs]
                assert len(paths) == 25 and all(set(z) == set(paths[0]) for z in paths)
                once(cache, json.dumps(paths, separators=(",", ":")))
            message = f"　光圈倍率 VDA {gain['vda']:.3f}　DP2 L {gain['dpL']:.3f}　"
            clips[name] = dict(
                title=title,
                frame=f,
                group="校准组示例" if k in old else "新增组",
                box=box,
                note=message + caption,
                rows=paths,
            )
            print(name, flush=True)
    if args.available:
        return
    data = dict(
        title="背景虚化强度　/　统一倍率前后",
        clips=clips,
        labels=LABELS,
        modes=MODES,
        start="gold-fish",
        links=[
            ["固定强度", "../reader/index.html#gold-fish"],
            ["实拍总表", "../review90/index.html#gold-fish"],
        ],
    )
    html = Path(__file__).with_name("extra_review.html").read_text()
    html = html.replace("每套先验内的焦点和强度对齐。", "同一行的焦点相同，光圈条件按表头标明。")
    once(
        args.site / "index.html",
        html.replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":"))),
    )


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    for k in (
        "out",
        "root",
        "data",
        "readers",
        "source",
        "site",
        "guard",
        "real",
        "visibility",
        "poles",
        "earlier",
        "baseline",
    ):
        c.add_argument("--" + k, type=Path, required=True)
    c.add_argument("--available", action="store_true")
    build(c.parse_args())
