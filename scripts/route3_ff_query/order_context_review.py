"""Show local and spatiotemporal layer predictions, including negative controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from .continuity_review import difference, export_frame, publish
from .motion_variants import PRIORS, frame_path
from .order_measure import truth
from .order_replay import inputs
from .order_review import label, mark
from .signed_measure import load

EXAMPLES = {
    2: (
        "鹿与前后杆",
        "vda",
        13,
        "看右侧白绿杆在鹿腿下方的颜色。橙色代表预测在主体前面，青色代表在主体后面。",
    ),
    1: ("折返", "dpL", 16, "主体离开杆后再次靠近。第 13 帧之后，杆应该在主体后面。注意预测是否延迟。"),
    3: ("后杆误判", "vda", 9, "两根杆始终在后方。时间信息也可能把错误判断延伸到整根杆。"),
    10: ("双杆", "dpL", 15, "比较后杆对焦状态。按列头可切换光学参考、成片和层序图。"),
    14: ("间隔误差", "dpL", 13, "比较只改层序和同时重估深度间隔。用同一处裁块核对杆的虚化宽度。"),
}
TAGS = dict(
    raw="输入原片",
    gt="光学参考",
    base="原四层网络",
    role="只改层序",
    both="层序与间隔",
    correct="参考层序",
    original="原预测层序",
    current="视频预测层序",
    effect="新预测误差 × 6",
    delta="原预测误差 × 6",
)


def frame(args, code, raw, p, j, box):
    folder = args.page / (code + "-" + p)
    folder.mkdir(exist_ok=True, parents=True)
    pin, gt, _ = truth(args.dev / f"dev/{code}/truth/{j + 1:02}.npz")

    def get(key):
        f, pics = load(frame_path(args.root / "native" / key, code, p, j))
        n, s, m = f[:3]
        return pics["adaptive"], mark(raw, n, (1 - n) * (1 - s) * m)

    old, o = get("joint")
    candidate, c = get("order_temporal_role")
    whole, _ = get("order_temporal")
    entry = {}
    for lens in ("pull", "hold"):
        images = dict(
            gt=gt[lens],
            base=old[lens],
            role=candidate[lens],
            both=whole[lens],
            delta=difference(old[lens], gt[lens]),
            effect=difference(candidate[lens], gt[lens]),
        )
        if lens == "pull":
            images.update(raw=raw, correct=mark(raw, pin[..., 1], pin[..., 2]), original=o, current=c)
        record = export_frame(folder, j + 25 * int(lens == "hold"), images, box)
        if lens == "hold":
            for key in ("raw", "correct", "original", "current"):
                record["path"][key] = entry["pull"]["path"][key]
        entry[lens] = record
    return entry


def run(args):
    cv2.setNumThreads(1)
    clips = {}
    with ThreadPoolExecutor(4) as pool:
        for i, (name, prior, start, note) in EXAMPLES.items():
            code = f"path-{i:02}"
            raw = inputs(args.dev / "dev" / code)
            entry = dict(
                name=name, start=start, prior=label(prior, "pull"), series="合成", frames={}, note=note
            )
            for p in PRIORS:
                files = list(
                    pool.map(lambda j: frame(args, code, raw[j], p, j, [356, 126, 312, 326]), range(25))
                )
                entry["frames"].update({label(p, k): [f[k] for f in files] for k in ("pull", "hold")})
                print(code, p, flush=True)
            clips[code] = entry
    publish(
        args.page,
        "视频中的前后判断",
        clips,
        TAGS,
        ["correct", "original", "current", "role"],
        "三张层序图使用同一颜色定义。右侧为只改层序的成片。选择列头可直接比较原四层网络、只改层序和重估间隔三个结果。",
        link="../layers-real/index.html",
        link_name="实拍对照",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "dev", "page"):
        cli.add_argument("--" + arg, type=Path, required=True)
    run(cli.parse_args())
