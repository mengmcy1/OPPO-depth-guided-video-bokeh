"""Review the same geometry under both lens programs and compare post ownership."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .continuity_review import difference, export_frame, publish
from .motion_variants import PRIORS, frame_path
from .order_measure import prediction, truth
from .order_replay import inputs
from .stats import read

TAGS = {
    "raw": "输入原片",
    "gt": "光学参考",
    "base": "上一版",
    "cross": "遮挡确认后延续",
    "order": "参考层序",
    "old": "上一版近层",
    "now": "延续后近层",
    "delta": "上一版误差 × 6",
    "effect": "延续后误差 × 6",
}
NAMES = {
    "weave": ("穿行", "看第 5、13、21 帧。主体穿过两根杆之间，前后关系会改变。"),
    "return": ("绕回同杆", "比较两次经过中央细杆的画面。参考层序交换后，观察近层何时退出。"),
    "stagger": ("前后双杆", "两根杆一直处在主体两侧的不同深度。切换拉焦与跟焦，参考层序保持一致。"),
    "behind": ("双杆在后", "两根杆始终在主体后方。若近层在杆上显示出橙色，这处发生了误判。"),
}
PREVIEW = {0: (19, "vda"), 1: (14, "dpL"), 2: (23, "vda"), 3: (12, "dpL"), 10: (19, "dpL")}


def label(p, lens):
    return ("VDA" if p == "vda" else "DP2 L") + " · " + ("拉焦" if lens == "pull" else "跟焦")


def mark(raw, near, far=0.0):
    gray = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY)[:, :, None]
    backdrop = 0.19 * gray + 9
    n = near[:, :, None]
    f = far[:, :, None] if isinstance(far, np.ndarray) else far
    return (
        ((1.0 - n - f) * backdrop + n * np.array([255, 151, 60]) + f * np.array([69, 199, 241]))
        .clip(0, 255)
        .round()
        .astype("uint8")
    )


def show(args, row, raw, p, j):
    code = row["code"]
    pin, gt, _ = truth(args.out / "dev" / code / f"truth/{j + 1:02}.npz")
    images, alpha, _, _ = prediction(frame_path(args.out / "replay", code, p, j))
    dest = args.page / (code + "-" + p)
    dest.mkdir(parents=True, exist_ok=True)
    # Reuse one physical crop for all methods, even at the depth reversal.
    shift = 0.0
    if row["kind"] == "weave":
        shift = row["direction"] * 235 * (1 if j >= 12 else -1)
    span = [round(512 + 0.8 * (shift + (j - 12) * row["pan"]) - 152), 148, 304, 280]
    paths = {}
    for lens in ("pull", "hold"):
        data = {k: t[lens] for k, t in images.items()}
        if lens == "pull":
            data.update(
                raw=raw,
                order=mark(raw, pin[..., 1], pin[..., 2]),
                old=mark(raw, alpha["base"]),
                now=mark(raw, alpha["cross"]),
            )
        data.update(
            gt=gt[lens], delta=difference(data["base"], gt[lens]), effect=difference(data["cross"], gt[lens])
        )
        out = export_frame(dest, j + (25 if lens == "hold" else 0), data, span)
        if lens == "hold":
            for k in ("raw", "order", "old", "now"):
                out["path"][k] = paths["pull"]["path"][k]
        paths[lens] = out
    return paths


def run(args):
    cv2.setNumThreads(1)
    plan = read(args.out / "plan.json")
    clips = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i in args.index:
            row = plan[i]
            name, note = NAMES[row["kind"]]
            code = row["code"]
            j, p0 = PREVIEW.get(i, (13, "vda"))
            order = (
                "第 13 帧前杆在前，随后主体在前。"
                if row["dz"] > 0
                else "第 13 帧前主体在前，随后杆在前。"
                if row["dz"] < 0
                else ""
            )
            entry = dict(
                name=name + " " + code[-2:],
                note=note + order,
                prior=label(p0, "pull"),
                start=j,
                series="合成",
                frames={},
            )
            raw = inputs(args.out / "dev" / code)
            for p in PRIORS:
                assert read(args.out / "replay" / code / (p + ".json"))["frames"] == 25
                records = list(pool.map(lambda k: show(args, row, raw[k], p, k), range(25)))
                for lens in ("pull", "hold"):
                    entry["frames"][label(p, lens)] = [rec[lens] for rec in records]
            clips[code] = entry
            print(code, flush=True)
    publish(
        args.page,
        "动态遮挡与连续拉焦",
        clips,
        TAGS,
        ["order", "gt", "base", "cross"],
        "橙色代表杆在主体前，青色代表杆在主体后。参考层序由光线积分得到。两种预测的近层图只标橙色。请用左上角切换对焦程序和深度，列头可切换原片与近层。场景是分层合成，主体无关节运动。",
        link="../continuity/index.html",
        link_name="上一阶段实拍",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--page", type=Path, required=True)
    cli.add_argument("--index", type=int, nargs="+", default=[0, 1, 2, 3, 10])
    run(cli.parse_args())
