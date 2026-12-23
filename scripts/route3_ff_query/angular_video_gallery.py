"""Replay the same clip and focal track before and after fine tuning ExposureQuery.

The controls and scores use RGB8 at 1024x576. The browser can either show
all six previews or a synchronized lossless region. No fitting on these
examples. ATB is reused only where the frozen control track is available.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from .continuity_review import difference, export_frame
from .extra_defocus import earlier, extension
from .extra_review import frame
from .local_occlusion_score import outputs
from .motion_variants import PRIORS, frame_path
from .stats import read
from .surface_summary import once

CUTS = {
    "libby": ("隔栏跑犬", 14, 469, 152, "留意立柱和犬背靠在一起的几帧，以及后方网格是否稳定。"),
    "swing": ("秋千", 19, 214, 271, "观察鞋尖、两根绳子与地面在运动中的边界。"),
    "shooting": (
        "绳索",
        13,
        242,
        196,
        "本段按统一协议从宽画幅缩放。比较绳索和手臂，不启用单独的近层稳定开关。",
    ),
    "dog-agility": ("绕杆", 7, 409, 228, "看前杆与跑犬交叉处。原版与两组候选共用成排栏杆处理。"),
    "dog": ("跑犬", 15, 330, 318, "看小腿和地面之间的白边。原片已有运动拖影。"),
    "goat": ("岩石", 13, 510, 313, "看第 12、13 帧，留意岩石边缘亮点和半透明光晕。"),
    "horn": ("羊角", 13, 541, 46, "这和岩石是同一段视频，两处放大位置都不重复计分。"),
    "blackswan": ("黑天鹅", 13, 432, 47, "检查头顶、颈部及其旁边的水纹。"),
    "kite-surf": ("风筝冲浪", 13, 208, 108, "跟踪范围包含人物和相关物体。对照飞溅的浪花。"),
    "stroller": ("婴儿车", 13, 269, 202, "注意车篷、轮子、手臂和孩子的头部。"),
    "gold-fish": ("金鱼", 13, 513, 140, "一段中有多条鱼。只改 Query，不改变自动对焦对象。"),
    "lindy-hop": ("舞蹈", 13, 391, 60, "观察交错的手臂、多人的轮廓和背景物品。"),
    "boxing-fisheye": ("拳击", 13, 317, 209, "看左右交叉的围绳与近处选手。"),
    "crossing": ("过街", 13, 224, 235, "比较两名行人的动作和远处栏杆。"),
    "tuk-tuk": ("多人乘车", 13, 454, 128, "检查前方手臂横过衣服时的边界。"),
    "snowboard": ("雪地", 13, 497, 15, "留意原来较小的跟踪范围限制了哪些变化。"),
    "path-02": ("前后双杆", 19, 358, 159, "动态合成。两杆的物理前后顺序不同，可切换连续拉焦和固定跟焦参考。"),
    "take-18": ("瀑布双杆", 18, 484, 190, "合成拉焦。第 17 至 19 帧注意右侧竖杆和背后的明亮瀑布。"),
    "take-19": (
        "黑熊与木板",
        13,
        687,
        46,
        "DP2 L 第 13 至 14 帧的光流误差异常。观察木板、立柱与黑熊的相对清晰度。两版均保留原始深度窗口。",
    ),
}
PRIMARY = tuple(CUTS)
CUTS.update(
    {
        "bmx-bumps": (
            "越野自行车",
            18,
            374,
            201,
            "观察第 17 至 18 帧的轮辐、轮胎与骑手小腿。两种先验的边界时序残差均变大。",
        ),
        "rallye": (
            "拉力赛车",
            14,
            135,
            205,
            "画面里的车很小。看车头与后方的烟尘，避免把少数强边缘的变化当成整幅画面在跳。",
        ),
        "motorbike": ("摩托车", 18, 268, 219, "看车轮与后座轮廓。边缘保留和时序在这段上方向不同。"),
        "drift-turn": ("漂移转弯", 7, 45, 212, "比较车头下沿与左侧烟雾。最下方细边的残差较明显。"),
        "rope-detail": ("人物与绳索", 4, 348, 171, "同一段 shooting 另一个位置，注意人物耳侧和肩线。"),
    }
)
LABELS = dict(
    raw="输入原片",
    base="原 Query",
    atb="ATB",
    mixed="混合成片",
    paired="加逐光线监督",
    gt="参考拉焦",
    base_hold="原版跟焦",
    paired_hold="候选跟焦",
    gt_hold="参考跟焦",
    delta="相对原版 × 6",
    extra="相对混合成片 × 6",
    err="原版误差 × 6",
    err_new="候选误差 × 6",
)
MODES = {
    "primary": [
        "原片与新旧版本",
        ["raw", "base", "paired"],
        "只更新视频 Query 的 79,191 个参数，其他模型和相机控制相同。原版按关联主体配对，两种先验内分别固定焦点。",
    ],
    "dose": [
        "分离训练因素",
        ["base", "mixed", "paired"],
        "中列加入静态成片，右列再加逐光线颜色和相对可见性。两组训练步数相同。",
    ],
    "atb": [
        "同输入 ATB 对比",
        ["raw", "atb", "paired"],
        "ATB 与候选使用同一深度、焦点和标称强度。各方法的实际模糊半径可能不同。",
    ],
    "prev": ["原版与 ATB", ["raw", "atb", "base"], "两条深度路线使用相同的主体选择，焦点从对应的深度取值。"],
    "delta": [
        "局部改变量",
        ["base", "paired", "delta"],
        "绝对颜色差放大六倍。实拍没有光学参考，改变颜色不等于误差减小。",
    ],
    "extra": [
        "逐光线监督的净变化",
        ["mixed", "paired", "extra"],
        "两列都加了静态成片。右侧放大两列之差，黑色表示像素相同。",
    ],
    "gt": ["合成拉焦参考", ["gt", "base", "paired"], "参考画面只用于评价。在相同镜头命令下比较新旧结果。"],
    "hold": ["动态跟焦参考", ["gt_hold", "base_hold", "paired_hold"], "前后关系不变，焦点固定在运动主体。"],
    "err": [
        "合成误差",
        ["gt", "err", "err_new"],
        "右两列是原版、候选分别相对参考拉焦的绝对颜色差，放大六倍。",
    ],
}


def reconstruct(root, k, p, j, base):
    path = frame_path(root, k, p, j)
    if not path.exists():
        return dict.fromkeys(("mixed", "paired"), base)
    with np.load(path) as f:
        if set(f) != {"mixed", "paired"}:
            raise ValueError(path)
        return {t: base + f[t] for t in f}


def real(args, k, group, folder):
    get = earlier if group == "real" else extension
    source = args.source if group == "real" else args.root / "source"
    loaders = {p: get(args, k, p)[3] for p in PRIORS}
    for j in range(25):
        row = {"raw": frame(source / f"eval/{k}/rgb/{j:05}.jpg")}
        for p, load in loaders.items():
            base, atb = load(j)
            row[p + "-atb"] = atb
            row[p + "-base"] = base
            for method, x in reconstruct(folder, k, p, j, base).items():
                row[p + "-" + method] = x
        yield row


def synthetic(args, k, group, folder):
    from .continuity_render import reference
    from .motion_replay import images
    from .order_measure import truth

    source = args.dev / "dev" / k if group == "dynamic" else args.data / "more" / k
    raw = images(source, range(25))
    if group == "synth":
        context = SimpleNamespace(
            series="synth", archive=args.archive, previous=args.previous, visibility=args.visibility
        )
        targets = np.load(source / "target.npy", mmap_mode="r")
        baselines = {p: np.load(source / ("ATB-cluster-" + p + ".npy"), mmap_mode="r") for p in PRIORS}
    for j in range(25):
        row = {"raw": raw[j]}
        if group == "dynamic":
            _, targets, _ = truth(source / f"truth/{j + 1:02}.npz")
            row.update(gt=targets["pull"], gt_hold=targets["hold"])
        else:
            row["gt"] = targets[j]
        for p in PRIORS:
            a = p + "-"
            if group == "dynamic":
                old, options = outputs(args.dev, folder, k, p, j, ("mixed", "paired"))
                row[a + "base"] = old["pull"]
                row[a + "base_hold"] = old["hold"]
                row[a + "paired_hold"] = options["paired"]["hold"]
                for m in ("mixed", "paired"):
                    row[a + m] = options[m]["pull"]
            else:
                base = reference(context, k, p, j)
                row[a + "base"] = base
                row[a + "atb"] = baselines[p][j]
                for method, x in reconstruct(folder, k, p, j, base).items():
                    row[a + method] = x
            row[a + "err"] = difference(row["gt"], row[a + "base"])
            row[a + "err_new"] = difference(row["gt"], row[a + "paired"])
        yield row


def emit(dest, j, row, box):
    for p in PRIORS:
        a = p + "-"
        row[a + "delta"] = difference(row[a + "paired"], row[a + "base"])
        row[a + "extra"] = difference(row[a + "paired"], row[a + "mixed"])
    return export_frame(dest, j, row, box)["path"]


def encode(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def publish(args, clips):
    title = "视频 Query　/　逐光线监督前后"
    links = [
        ["实拍总表", "../review90/index.html"],
        ["训练对照", "../angular/index.html#091"],
        ["光圈位置", "../lens-rays/index.html#091"],
    ]
    data = dict(title=title, clips=clips, labels=LABELS, modes=MODES, start=next(iter(clips)), links=links)
    page = Path(__file__).with_name("extra_review.html").read_text().replace("__DATA__", encode(data))
    path = args.site / args.page
    if path.is_file():
        if path.read_text() != page:
            raise FileExistsError(path)
    else:
        once(path, page)


def run(args):
    cv2.setNumThreads(1)
    known = set(read(args.guard))
    extra = {q["code"] for q in read(args.root / "controls/plan.json")}
    clips = {}
    with ThreadPoolExecutor(4) as pool:
        for name in args.clips or PRIMARY:
            k = {"horn": "goat", "rope-detail": "shooting"}.get(name, name)
            title, start, x, y, note = CUTS[name]
            group = (
                "real"
                if k in known
                else "extra"
                if k in extra
                else "dynamic"
                if k.startswith("path-")
                else "synth"
            )
            label = dict(real="原 50 段", extra="新增 40 段", dynamic="动态遮挡", synth="合成拉焦")[group]
            root = args.out / ("native/" + args.name if group == "dynamic" else args.name + "/" + group)
            ok = root / k / ("done.json" if group == "dynamic" else "ready.json")
            if not ok.is_file() and args.available:
                continue
            done = read(ok)
            if done["frames"] != 25 or done["pin_max"] or done["arms"] != ["mixed", "paired"]:
                raise ValueError(ok)
            dest = args.site / name
            dest.mkdir(parents=True, exist_ok=True)
            cache = dest / "frames.json"
            box = [x, y, 310, 258]
            assert x >= 0 and y >= 0 and x + 310 <= 1024 and y + 258 <= 576
            if cache.is_file():
                meta = read(cache)
                if meta["box"] != box or meta["clip"] != k:
                    raise ValueError(name)
            else:
                getter = synthetic if group in ("dynamic", "synth") else real
                jobs = []
                for j, row in enumerate(getter(args, k, group, root)):
                    jobs.append(pool.submit(emit, dest, j, row, box))
                rows = [q.result() for q in jobs]
                assert len(rows) == 25 and all(set(v) == set(rows[0]) for v in rows)
                meta = dict(clip=k, box=box, frame=start, rows=rows, group=label)
                once(cache, encode(meta))
            clips[name] = dict(meta, note=note, title=title)
            print(name, group, len(meta["rows"]), flush=True)
    if args.page and clips:
        publish(args, clips)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in (
        "data",
        "guard",
        "source",
        "real",
        "visibility",
        "poles",
        "out",
        "earlier",
        "baseline",
        "root",
        "site",
        "dev",
        "archive",
        "previous",
    ):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--available", action="store_true")
    cli.add_argument("--name", default="reader")
    cli.add_argument("--clips", nargs="+", choices=tuple(CUTS))
    cli.add_argument("--page", choices=("index.html", "first.html", "cases.html"))
    run(cli.parse_args())
