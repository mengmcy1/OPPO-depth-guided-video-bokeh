"""Synchronized inspection of success cases, unchanged clips and regressions.

Crop positions and frame numbers are used only to display already-computed
outputs. A scene may keep the exact old image, independent of the other prior.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from .continuity_inputs import parser
from .continuity_render import reference
from .continuity_review import difference, export_frame, publish
from .continuity_select import sequence
from .motion_variants import PRIORS, frame_path
from .order_measure import prediction, truth
from .order_replay import inputs
from .overall_real import comparison_frame
from .signed_measure import load
from .stats import read

REAL = {
    "dog-agility": ("绕杆", 6, "dpL", 367, 255, "看狗腿、鼻尖与红白杆接触的位置。原版已经包含整杆处理。"),
    "libby": (
        "隔栏跑犬",
        21,
        "vda",
        239,
        200,
        "同一横截面检查灰色杆、铁网和狗的边缘。此处使用标准 25 帧测试口径。",
    ),
    "goat": ("山羊", 13, "dpL", 506, 302, "部分岩石和主体处在同一深度附近。固定平面远景会模糊蹄下的纹理。"),
    "blackswan": ("天鹅", 13, "dpL", 619, 73, "看颈部和水面。这里保留原版是有意的对照。"),
    "dog": ("跑犬", 15, "vda", 325, 304, "对照运动模糊中的小腿，避免把原片中的白色毛发判成改动。"),
    "lucia": ("背包", 23, "dpL", 213, 94, "黄色背包是主体的一部分。初版增层误改了编织纹理。"),
    "soccerball": ("粗柱", 17, "dpL", 169, 101, "初版可能只修改柱子边缘，造成两侧和中间的清晰度不一致。"),
    "swing": ("秋千", 19, "dpL", 122, 139, "保留的失败例。注意白鞋前沿，模型仍可能把鞋子识别成单独的物体。"),
}
SYNTH = {
    "take-30": ("斜杆", 19, "vda", 387, 9, "原有近层较可靠，初版增层把蓝杆的一部分放到了主体后面。"),
    "take-26": ("双杆", 21, "dpL", 420, 97, "对比旧版结构与额外表面覆盖，观察杆本身的纹理是否仍然过于清晰。"),
    "take-12": ("无前杆", 17, "vda", 335, 142, "没有前杆的负对照。此处仍有误触发的可能。"),
}
DYNAMIC = {
    "path-02": (
        "前后双杆",
        13,
        "dpL",
        355,
        151,
        "同一画面中两根杆分别在主体前后。按列头切换到全图替换版本。",
    ),
    "path-01": (
        "折返换序",
        19,
        "dpL",
        351,
        158,
        "比较两次经过中央杆的位置。前后次序在两次经过之间发生变化。",
    ),
    "path-07": (
        "后杆反例",
        18,
        "dpL",
        353,
        149,
        "失败例。两根杆一直在后，新增层依然可能带来错误的虚化宽度。",
    ),
}
TAGS = dict(
    raw="原片",
    base="原版",
    native="独立四层网络",
    open="初版增层",
    depth="双侧深度检查",
    vacant="保护已有表面",
    final="保护与颜色修正",
    atb="ATB",
    gt="光学参考",
    delta="初版变化 × 6",
    effect="保护版变化 × 6",
    support="增层位置",
)
LABELS = {"vda": "VDA", "dpL": "DP2 L"}
DEPLOY_LABELS = dict(
    raw="原片",
    base="原版",
    color="原版＋颜色修正",
    geom="原版＋局部增层",
    live="颜色修正＋局部增层",
    front="颜色修正＋前挡限定",
    atb="ATB",
    gt="光学参考",
    delta="颜色修正变化 × 6",
    effect="再增层的变化 × 6",
    support="局部增层位置",
    accepted="前挡限定位置",
    open="初版增层",
    protected="保护已有表面",
)
DEPLOY_NOTES = {
    "path-02": "前后两根杆同时出现。可在拉焦和固定跟焦之间切换。",
    "take-30": "这根蓝杆原来已有近层。关注颜色修正能否避免重复添加它。",
    "libby": "25 帧的给定输入评价。另见隔栏全片，第 27 帧可直接检查蓝绿色立柱。",
    "swing": "白鞋边缘会被当作新的遮挡物。比较两个先验下的前挡限定。",
    "take-18": "比较两根杆的边缘。切换到只增加表面，检查颜色修正的贡献。",
}


def deployed(args, kind, code, p, raw):
    """Load only evaluated buffers, with no inference or target-dependent selection."""
    args.series = kind
    root = args.out / "deploy" / kind
    row = read(root / code / "ready.json")
    change = row["changes"][p]["live"]
    if kind == "real":
        source = SimpleNamespace(real=args.real, out=args.prior_run)
    else:
        gt = np.load(args.data / f"more/{code}/target.npy", mmap_mode="r")
        alt = np.load(args.data / f"more/{code}/ATB-cluster-{p}.npy", mmap_mode="r")
    for j, x in enumerate(raw):
        ref = reference(args, code, p, j)
        d = dict(raw=x, base=ref, atb=comparison_frame(source, code, p, j) if kind == "real" else alt[j])
        if kind == "synth":
            d["gt"] = gt[j]
        d.update({k: ref for k in row["arms"]})
        path = frame_path(root, code, p, j)
        if path.exists():
            with np.load(path) as z:
                d.update({k: ref + z[k] for k in row["arms"]})
                marks(z, d)
        yield change, d


def marks(z, d):
    for tag, key in (("selection", "support"), ("accepted", "accepted")):
        if tag in z:
            d[key] = np.repeat(z[tag][:, :, None], 3, 2)


def split_images(args, code, p, raw):
    root = args.out / "native/deploy"
    for j, x in enumerate(raw):
        path = frame_path(root, code, p, j)
        base = prediction(frame_path(args.dev / "replay", code, p, j))[0]["base"]
        _, gt, _ = truth(args.dev / f"dev/{code}/truth/{j + 1:02}.npz")
        _, f = load(path)
        entries = {}
        with np.load(path) as z:
            for k in ("hold", "pull"):
                d = dict(raw=x, base=base[k], gt=gt[k])
                d.update({m: row[k] for m, row in f.items()})
                marks(z, d)
                entries[k] = d
        yield entries


def extended(args, pool):
    from src.ff_query_inference import resize
    from src.ff_video_io import read_clip

    images, *_ = read_clip(args.long_source, None)
    root = args.out / "public"
    modes = dict(base="libby-old", open="libby-follow", protected="libby-protected", live="libby-ordered")
    dest = args.page / "long"
    dest.mkdir(parents=True, exist_ok=True)
    tasks = []
    if len(images) != 49:
        raise ValueError("Expected the full fence clip")
    for j, rgb in enumerate(images):
        item = dict(raw=resize(rgb))
        for k, folder in modes.items():
            file = root / folder / "take-00" / f"{j:05}.png"
            item[k] = cv2.imread(str(file))[:, :, ::-1]
        tasks.append(pool.submit(export_frame, dest, j, item, [319, 203, 310, 258]))
    return dict(
        name="隔栏全片",
        series="实拍",
        start=27,
        prior="dpL",
        order=["raw", "base", "open", "live"],
        note="49 帧原始实拍与 DP2 L 固定跟焦。第 27 帧注意栏杆和后腿。全片独立估计控制量，与 25 帧评分的虚化强度不同。",
        frames={"dpL": [t.result() for t in tasks]},
    )


def previous(args, kind, code, p, raw):
    args.series = kind
    root = args.out / "vacant" / kind / code
    vals = read(root / "ready.json")
    change = vals["changes"][p]["clear"]
    if kind == "real":
        source = SimpleNamespace(real=args.real, out=args.prior_run)
    else:
        gt = np.load(args.data / f"more/{code}/target.npy", mmap_mode="r")
        alt = np.load(args.data / f"more/{code}/ATB-cluster-{p}.npy", mmap_mode="r")
    for j, x in enumerate(raw):
        base = reference(args, code, p, j)
        items = dict(raw=x, base=base, atb=comparison_frame(source, code, p, j) if kind == "real" else alt[j])
        if kind == "synth":
            items["gt"] = gt[j]
        for dest, key, tag in [
            ("transfer", "native", "native"),
            ("insert", "open", "insert"),
            ("paired", "depth", "insert"),
            ("vacant", "vacant", "insert"),
            ("vacant", "final", "clear"),
        ]:
            path = frame_path(args.out / dest / kind, code, p, j)
            items[key] = base
            if path.exists():
                with np.load(path) as z:
                    items[key] = base + z[tag]
                    if key == "vacant" and "selection" in z:
                        items["support"] = np.repeat(z["selection"][:, :, None], 3, 2)
        yield change, items


def variants(args, code, p, raw):
    for j, x in enumerate(raw):
        base = prediction(frame_path(args.dev / "replay", code, p, j))[0]["base"]
        _, gt, _ = truth(args.dev / f"dev/{code}/truth/{j + 1:02}.npz")
        entries = {k: dict(base=base[k], raw=x, gt=gt[k]) for k in ("pull", "hold")}
        for variant, key in (
            ("joint", "native"),
            ("insert", "open"),
            ("paired", "depth"),
            ("vacant", "vacant"),
        ):
            path = frame_path(args.out / "native" / variant, code, p, j)
            _, frames = load(path)
            for lens, v in entries.items():
                v[key] = frames["adaptive"][lens]
                if key == "vacant":
                    v["final"] = frames["clear"][lens]
            if key == "vacant":
                with np.load(path) as z:
                    if "selection" in z:
                        loc = np.repeat(z["selection"][:, :, None], 3, 2)
                        for v in entries.values():
                            v["support"] = loc
        yield entries


def write(dest, j, items, box):
    items.setdefault("support", np.zeros_like(items["base"]))
    if "live" in items:
        items.setdefault("accepted", np.zeros_like(items["base"]))
        items.update(
            effect=difference(items["color"], items["live"]), delta=difference(items["base"], items["color"])
        )
    else:
        items.update(
            effect=difference(items["base"], items["final"]), delta=difference(items["base"], items["open"])
        )
    return export_frame(dest, j, items, box)


def clip(args, code, pool):
    if args.deployed and code == "long":
        return extended(args, pool)
    if code in REAL:
        kind, scenes = "real", REAL
    elif code in SYNTH:
        kind, scenes = "synth", SYNTH
    else:
        kind, scenes = "dynamic", DYNAMIC
    name, first, initial, x, y, note = scenes[code]
    if args.deployed:
        note = DEPLOY_NOTES.get(code, note)
    label = "实拍" if kind == "real" else "换序" if kind == "dynamic" else "合成"
    entry = dict(
        name=name,
        series=label,
        start=first,
        prior=(LABELS[initial] + " · 拉焦") if kind == "dynamic" else initial,
        frames={},
        note=note,
    )
    args.series = "real" if kind == "real" else "synth"
    raw = inputs(args.dev / "dev" / code) if kind == "dynamic" else sequence(args, code)
    box = [x, y, 310, 258]
    assert x + box[2] <= 1024 and y + box[3] <= 576
    observed = []
    for p in PRIORS:
        dest = args.page / (code + "-" + p)
        dest.mkdir(exist_ok=True, parents=True)
        if kind != "dynamic":
            jobs = []
            read_arm = deployed if args.deployed else previous
            for j, (change, items) in enumerate(read_arm(args, kind, code, p, raw)):
                jobs.append(pool.submit(write, dest, j, items, box))
            entry["frames"][p] = [job.result() for job in jobs]
            observed.append(str(change))
        else:
            jobs = {"hold": [], "pull": []}
            read_arm = split_images if args.deployed else variants
            for j, frames in enumerate(read_arm(args, code, p, raw)):
                for lens, d in frames.items():
                    jobs[lens].append(pool.submit(write, dest, j + 25 * int(lens == "hold"), d, box))
            for lens, kind_label in (("pull", "拉焦"), ("hold", "跟焦")):
                entry["frames"][LABELS[p] + " · " + kind_label] = [job.result() for job in jobs[lens]]
        print(code, p, flush=True)
    if observed:
        entry["note"] += (
            (" 颜色与增层合用时，" if args.deployed else " ")
            + "VDA / DP2 L 各改变了 "
            + " / ".join(observed)
            + " 帧。"
        )
    return entry


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--deployed", action="store_true")
    cli.add_argument("--long-source", type=Path)
    for k in ("poles", "dev", "page"):
        cli.add_argument("--" + k, type=Path, required=True)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    if args.deployed:
        SYNTH["take-18"] = ("双杆与瀑布", 18, "dpL", 484, 190, DEPLOY_NOTES["take-18"])
    with ThreadPoolExecutor(4) as pool:
        entries = {name: clip(args, name, pool) for name in args.clips}
    if args.deployed:
        publish(
            args.page,
            "局部表面 · 颜色与几何",
            entries,
            DEPLOY_LABELS,
            ["raw", "base", "color", "live"],
            "用列头切换到“颜色修正＋前挡限定”，查看更保守的判断。变化位置放大 6 倍。隔栏全片只展示单独渲染的几个版本。",
            link="../protect/index.html",
            link_name="查看初版",
        )
    else:
        publish(
            args.page,
            "局部增层 · 连续帧对比",
            entries,
            TAGS,
            ["raw", "base", "open", "final"],
            "上方预览和下方无损局部同步。保护版沿用已识别的主体与近层，只在有光学依据的位置增加表面，既有近层的颜色仅在远离主体处调整。可切换列头查看各步。",
            link="../surface/index.html",
            link_name="点选对焦",
        )
