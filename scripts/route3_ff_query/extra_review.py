"""Synchronized display of fixed-camera results and frozen diagnostic arms.

One paired set of raw RGB, mask and focal controls is shared across the
two reads of each prior. Post-hoc retries use their own focus and are
visually and numerically separated. Nothing selected here enters fitting.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from .continuity_review import difference, export_frame
from .motion_variants import PRIORS, frame_path
from .overall_real import version_frames
from .stats import read
from .subject_review import mark, support
from .surface_summary import once

# The displayed region is identical for all methods and both priors.
SCENES = {
    "swing": ("秋千", 19, 177, 165, "看鞋尖和裤脚。切换到主体选择，可观察保留座板与绳子后的结果。"),
    "stroller": ("婴儿车", 13, 276, 241, "车篷内的小孩与推车的人都需要保持清晰。"),
    "kite-surf": ("风筝冲浪", 13, 208, 108, "旧选择跟到了海面。相机焦点改变后，ATB 也重新渲染。"),
    "boxing-fisheye": (
        "拳击",
        13,
        317,
        209,
        "拳台围绳、后排观众和两名选手同时出现。检查不同距离上的清晰程度。",
    ),
    "crossing": ("过街", 13, 224, 235, "画面中有两名行人。可显示自动选择范围，确认实际跟踪了谁。"),
    "gold-fish": ("金鱼", 13, 513, 140, "多条鱼分布在不同距离。检查鱼鳍和水草，留意只选中部分鱼的情况。"),
    "tuk-tuk": ("多人乘车", 13, 462, 136, "近处的手臂横过衣服。比较两套深度输入和自动保护范围。"),
    "upside-down": ("游乐设施", 13, 99, 256, "看眼镜边缘与旁边的支架。标注中还有另一位乘客。"),
    "bike-packing": ("自行车", 13, 302, 117, "手臂与车轮重叠。可切换到局部增层观察微小变化。"),
    "dogs-jump": ("草地奔跑", 13, 267, 225, "多只狗与人物互相遮挡。重点看毛发边界和未被选中的对象。"),
    "stunt": ("滑板车", 13, 210, 78, "在二维前投与高斯之间切换，查看车把、手臂和轮廓。"),
    "snowboard": ("雪地", 13, 497, 15, "自动掩码只覆盖很小的部分。此段也是二维前投表现更好的反例。"),
    "drone": ("货架", 13, 15, 208, "检查人与前方货物附近的颜色变化。取色差异图放大六倍。"),
    "dog-gooses": ("草地与动物", 13, 142, 232, "失败例。原掩码误选草地。可切到重新选点查看独立的事后实验。"),
    "miami-surf": (
        "海浪",
        13,
        494,
        154,
        "失败例。匹配比较使用统一的 VDA 主体。原生 DP2 L 的自动提案另行展示。",
    ),
}
OLD = {"swing", "stroller", "kite-surf"}


def frame(file):
    bgr = cv2.imread(str(file))
    if bgr is None:
        raise OSError(file)
    return cv2.resize(bgr, (1024, 576), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]


def historical(args, k):
    root = args.earlier
    tags = read(root / "links/first.json")
    sub = "linked" if tags[k]["co_motion"] else "tracking"
    folders = args.data / "davis/controls" / k
    original = np.load(folders / "semantic.npy", mmap_mode="r")
    expanded = np.load(folders / "cluster.npy", mmap_mode="r")
    chosen = original | expanded if sub == "linked" else expanded
    frozen = SimpleNamespace(real=args.real, poles=args.poles, visibility=args.visibility, out=args.baseline)
    for j in range(25):
        rgb = frame(args.source / f"eval/{k}/rgb/{j:05}.jpg")
        gt = cv2.imread(str(args.source / f"eval/{k}/mask/{j:05}.png"), 0) > 127
        items = dict(
            raw=rgb,
            track=mark(rgb, support(chosen[j])),
            label=mark(rgb, support(gt)),
            initial=mark(rgb, support(original[j])),
        )
        for p in PRIORS:
            d = {}
            b = version_frames(frozen, k, p, j)["latest"]
            d["old"] = b
            with np.load(frame_path(root / "atb-control/real", k, p, j)) as f:
                d["atb"] = b + f["matched"]
            with np.load(frame_path(root / sub / "real", k, p, j)) as f:
                d["gs"] = b + f["both"]
                d["local"] = b + f["live"]
            with np.load(frame_path(root / "tracking/real", k, p, j)) as f:
                d["before_parts"] = b + f["both"]
            items.update({p + "-" + a: t for a, t in d.items()})
        yield items


def extension(args, k):
    from .extra_metrics import signals

    root = args.root
    tracks = {p: signals(root, k, p)[0] for p in PRIORS}
    raw_masks = tracks["vda"]
    retry = k in ("dog-gooses", "miami-surf")
    if retry:
        with np.load(root / f"rescue/{k}/vda/tracks.npz") as f:
            retry_masks = {name: np.unpackbits(f[name], axis=2) > 0 for name in ("islands", "retry")}
    for j in range(25):
        rgb = frame(root / f"source/eval/{k}/rgb/{j:05}.jpg")
        lab = cv2.imread(str(root / f"source/eval/{k}/mask/{j:05}.png"), 0) > 127
        d = dict(
            raw=rgb,
            label=mark(rgb, support(lab)),
            track=mark(rgb, support(raw_masks["linked"][j])),
            initial=mark(rgb, support(raw_masks["previous"][j])),
            dpchoice=mark(rgb, support(tracks["dpL"]["linked"][j])),
        )
        for p in PRIORS:

            def key(tag):
                return p + "-" + tag

            d[key("atb")] = frame(root / f"atb/{p}/{k}/{j:05}.png")
            with np.load(root / f"render/{p}/{k}/{j:05}.npz") as z:
                d[key("gs")] = b = z["base"]
                for tag, source in (
                    ("old", "conservative"),
                    ("local", "live"),
                    ("no", "without_recovery"),
                    ("tent", "tent"),
                    ("outer", "exterior"),
                    ("color", "color"),
                ):
                    d[key(tag)] = b + z[source] if source in z else b
            if retry:
                for name, tr in retry_masks.items():
                    d[key(name)] = frame(root / f"rescue/{k}/{p}/{name}/{j:05}.png")
                    d[name + "_mask"] = mark(rgb, support(tr[j]))
        yield d


def emit(dest, j, d, box):
    for p in PRIORS:
        b = d[p + "-gs"]
        for method in ("tent", "no", "local"):
            if p + "-" + method in d:
                d[p + "-" + method + "_diff"] = difference(b, d[p + "-" + method])
    return export_frame(dest, j, d, box)["path"]


def run(args):
    cv2.setNumThreads(1)
    content = {}
    with ThreadPoolExecutor(4) as pool:
        for k in args.clips or SCENES:
            title, first, x, y, caption = SCENES[k]
            box = [x, y, 310, 258]
            home = args.site / k
            home.mkdir(exist_ok=True, parents=True)
            meta = dict(title=title, frame=first, box=box, note=caption, previous=k in OLD)
            cache = home / "frames.json"
            if cache.is_file():
                rows = read(cache)
                if rows["box"] != box:
                    raise ValueError("Stale visual ROI")
                meta["rows"] = rows["rows"]
            else:
                queue = []
                method = historical if k in OLD else extension
                for j, values in enumerate(method(args, k)):
                    queue.append(pool.submit(emit, home, j, values, box))
                meta["rows"] = [v.result() for v in queue]
                assert len(meta["rows"]) == 25 and all(
                    set(row) == set(meta["rows"][0]) for row in meta["rows"]
                )
                once(cache, json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
            content[k] = meta
            print(k, len(meta["rows"]), flush=True)
    if args.clips:
        return
    text = Path(__file__).with_suffix(".html").read_text()
    once(
        args.site / "index.html",
        text.replace("__DATA__", json.dumps(content, ensure_ascii=False, separators=(",", ":"))),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "earlier", "source", "data", "baseline", "real", "visibility", "poles", "site"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--clips", nargs="+")
    run(cli.parse_args())
