"""Color and role visualization for the native end-to-end branch."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from .continuity_review import difference, export_frame, publish
from .motion_variants import PRIORS, frame_path
from .order_measure import prediction, truth
from .order_replay import inputs
from .order_review import NAMES, label, mark
from .signed_measure import load
from .stats import read


def frame(args, row, p, raw, j):
    code = row["code"]
    pin, gt, _ = truth(args.dev / f"dev/{code}/truth/{j + 1:02}.npz")
    base, alpha, _, _ = prediction(frame_path(args.dev / "replay", code, p, j))
    field, out = load(frame_path(args.root / "native" / args.name, code, p, j))
    n, s, m = field[:3]
    active = out["adaptive"]
    folder = args.page / (code + "-" + p)
    folder.mkdir(parents=True, exist_ok=True)
    center = 0.0
    if row["kind"] == "weave":
        center = row["direction"] * 235 * (1 if j >= 12 else -1)
    if row["kind"] == "stagger":
        center = -10.0
    roi = [round(512 + 0.8 * (center + (j - 12) * row["pan"]) - 160), 153, 320, 264]
    values = {}
    for lens in ("pull", "hold"):
        old = base["base"][lens]
        new = active[lens]
        images = dict(
            raw=raw,
            gt=gt[lens],
            base=old,
            joint=new,
            delta=difference(old, gt[lens]),
            effect=difference(new, gt[lens]),
        )
        if lens == "pull":
            images.update(
                correct=mark(raw, pin[..., 1], pin[..., 2]),
                current=mark(raw, n, (1 - n) * (1 - s) * m),
                original=mark(raw, alpha["base"]),
            )
        entry = export_frame(folder, j + 25 * int(lens == "hold"), images, roi)
        if lens == "hold":
            for key in ("correct", "current", "original"):
                entry["path"][key] = values["pull"]["path"][key]
        values[lens] = entry
    return values


def run(args):
    cv2.setNumThreads(1)
    plan = read(args.dev / "plan.json")
    entries = {}
    with ThreadPoolExecutor(4) as pool:
        for i in args.index:
            row = plan[i]
            code = row["code"]
            assert read(args.root / f"native/{args.name}/{code}/done.json")["n"] == 25
            title, explain = NAMES[row["kind"]]
            entry = dict(
                name=title + " " + code[-2:],
                series="合成",
                note=explain,
                frames={},
                start=19 if row["dz"] else 13,
                prior=label("dpL", "pull"),
            )
            rgb = inputs(args.dev / "dev" / code)
            for p in PRIORS:
                video = list(pool.map(lambda j: frame(args, row, p, rgb[j], j), range(25)))
                for lens in ("pull", "hold"):
                    entry["frames"][label(p, lens)] = [x[lens] for x in video]
            entries[code] = entry
            print(code, flush=True)
    labels = dict(
        raw="输入原片",
        gt="光学参考",
        base="原版",
        joint="四层高斯网络",
        delta="原版误差 × 6",
        effect="四层误差 × 6",
        correct="真值前后关系",
        current="网络预测层序",
        original="原版近层",
    )
    publish(
        args.page,
        "学习前后关系与光圈成片",
        entries,
        labels,
        ["raw", "gt", "base", "joint"],
        "同一份网络输出分别生成跟焦与拉焦。列头可切换到层序图，橙色为主体前方，蓝色为主体后方，原版近层只显示前方。合成开发片段，用来核对方法的能力与限制。",
        link="../order/index.html",
        link_name="换序诊断",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dev", "page"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--name", required=True)
    cli.add_argument("--index", type=int, nargs="+", default=[0, 1, 2, 3])
    run(cli.parse_args())
