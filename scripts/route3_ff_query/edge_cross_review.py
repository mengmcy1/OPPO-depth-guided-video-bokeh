"""Publish a small, native-pixel inspector for the signed-depth control experiment."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from .edge_review import save_webp
from .stats import read

LABELS = dict(
    raw="输入",
    base="基准成片",
    net="两侧分层",
    review="仅审核通过",
    motion="附加运动确认",
    depth="带符号离焦",
    net_mask="几何支持区",
    review_mask="审核支持区",
    motion_mask="运动支持区",
    target="光学参考",
    snap="只吸附深度",
    binary="硬分层",
    nominal="旧断边头范围",
    tent="同层二维核",
    cover="二维累积",
)
SAMPLES = (0, 5, 14, 23, 66)
KINDS = dict(clean="清楚断边", shift="深度错位", soft="软边缘", rail="细杆", false="错误台阶")


def put(folder, name, pixels):
    folder.mkdir(parents=True, exist_ok=True)
    save_webp(folder / (name + ".webp"), pixels)
    return folder.name + "/" + name + ".webp"


def prepare(args):
    folder = args.out / "pilot"
    pages = []
    for name, title in (
        ("hold", "跟焦 · 1 倍"),
        ("wide", "跟焦 · 1.5 倍"),
        ("far", "远焦 · 1 倍"),
        ("closed", "零光圈"),
    ):
        shots = {}
        for k in (
            "raw",
            "base",
            "net",
            "review",
            "motion",
            "depth",
            "net_mask",
            "review_mask",
            "motion_mask",
        ):
            source = (
                "raw"
                if k == "raw"
                else "height"
                if k == "depth"
                else k.replace("_mask", "-weight")
                if k.endswith("_mask")
                else name + "-" + k
            )
            image = cv2.imread(str(folder / (source + ".png")))
            shots[k] = put(args.page / "leaf", source, image)
        pages.append(dict(title=title, images=shots))
    items = []
    sub = args.out / "shared"
    if not (sub / "summary.json").exists():
        sub = args.out / "matched"
    for i in SAMPLES:
        code = f"{i:02}"
        row = read(sub / (code + ".json"))
        with np.load(args.out / "cards" / (code + ".npz")) as spec, np.load(sub / (code + ".npz")) as renders:
            variants = []
            for j in range(3):
                tiles = dict(raw=spec["rgb"], target=spec["target"][j])
                tiles.update(
                    {
                        k: renders[a][j]
                        for a, k in [
                            ("base", "base"),
                            ("nominal", "nominal"),
                            ("snap", "snap"),
                            ("binary", "binary"),
                            ("split", "net"),
                            ("review", "review"),
                            ("tent", "tent"),
                            ("cover", "cover"),
                        ]
                    }
                )
                variants.append(
                    {
                        k: put(args.page / "cards", code + f"-{j}-" + k, v[:, :, ::-1])
                        for k, v in tiles.items()
                    }
                )
            items.append(dict(code=code, kind=KINDS[row["kind"]], variants=variants))
    table = read(sub / "summary.json")
    stats = {
        k: dict(
            total=r["cards"],
            detected=r["proposed"],
            verified=r["accepted"],
            values={a: round(v["edge"]["db"], 2) for a, v in r["scores"].items()},
        )
        for k, r in table.items()
        if k in ("steps", *KINDS.keys())
    }
    return dict(shots=pages, items=items, labels=LABELS, stats=stats, pilot=read(folder / "summary.json"))


if __name__ == "__main__":
    import json

    from .surface_summary import once

    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "page"):
        cli.add_argument("--" + name, required=True, type=Path)
    opts = cli.parse_args()
    info = prepare(opts)
    template = Path(__file__).with_suffix(".html").read_text()
    page = template.replace("__DATA__", json.dumps(info, ensure_ascii=False, allow_nan=False))
    once(opts.page / "index.html", page)
