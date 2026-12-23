"""Paired diagnostics for forecasts, reversal cases and lens changes."""

import argparse
import json
from pathlib import Path

import numpy as np

from .motion_variants import PRIORS, frame_path
from .order_measure import collect, summary
from .order_scene import COUNT, KINDS, LENSES, SEED
from .stats import read


def audit(folder, rows, p):
    items = []
    for row in rows:
        code = row["code"]
        source = read(folder / "scores" / code / (p + ".json"))
        samples = source["frames"]
        for j, s in enumerate(samples):
            if not s["changed"]:
                continue
            path = frame_path(folder / "replay", code, p, j)
            with np.load(path) as f:
                delta = float(f["appeared"][0].sum()) - float(f["base"][0].sum())
            # When a first strict detection appears the legacy fallback
            # may turn off. An extra detection need not increase top alpha.
            old = read(folder / "replay" / code / (p + ".json"))
            mode = bool(
                old["legacy"]
                and s["role"]["base"]["front"][1]
                + s["role"]["base"]["rear"][1]
                + s["role"]["base"]["other"][1]
                < 1.0e-5
            )
            items.append((s, mode, delta))
    result = {}
    for k, mask in (
        ("all", lambda _: True),
        ("legacy_exit", lambda v: v[1]),
        ("regular", lambda v: not v[1]),
    ):
        subset = [v for v in items if mask(v)]
        rec = {"changed": len(subset), "net_less_opacity": sum(v[2] < -255 for v in subset)}
        for lens in LENSES:
            rec[lens] = {
                key: round(sum(v[0][lens]["cross"][key][1] - v[0][lens]["base"][key][1] for v in subset), 6)
                for key in ("full", "front", "rear", "intersection", "band")
            }
        result[k] = rec
    return result


def build(root):
    full = collect(root)
    plan = read(root / "plan.json")
    for r in plan:
        code = r["code"]
        assert read(root / "dev" / code / "labels.json")["samples"] == 256
        for p in PRIORS:
            meta = read(root / "replay" / code / (p + ".json"))
            assert meta["pin_max"] == 0 and meta["frames"] == COUNT
    report = dict(
        config=dict(
            source="A dev",
            seed=SEED,
            n=24,
            frames=COUNT,
            kind=list(KINDS),
            resolution=[1024, 576],
            sensor=[1280, 720],
            priors=list(PRIORS),
            pupil=32,
            truth=256,
            shutter=24,
            radius=6.4,
            program=list(LENSES),
            model="b0ab1e0",
            baseline="motion_gs + repair + step",
            variant="cross",
            train=False,
        ),
        viewer="http://127.0.0.1:8765/order/index.html#path-01",
        stability=read(root / "stability.json")["summary"],
        artifacts=dict(
            root=root.name,
            clips="dev/path-*/truth",
            scores="scores/summary.json",
            predictions="replay",
            manifest="plan.json",
            readme="汇总.md",
        ),
    )
    for p, d in full.items():
        group = {k: v for k, v in d.items() if k != "clips"}
        group["audit"] = audit(root, plan, p)
        group["swap_audit"] = audit(root, [r for r in plan if r["kind"] in KINDS[:2]], p)
        group["clips"] = {}
        for code, q in d["clips"].items():
            item = {"iou": q["iou"], "changed": q["changed"]}
            for lens in LENSES:
                item[lens] = {
                    a: [q[lens][a][k] for k in ("clip_db", "pole", "exchange")] for a in ("base", "cross")
                }
            group["clips"][code] = item
        high = [
            read(root / "scores" / code / (p + ".json")) for code, q in d["clips"].items() if q["iou"] >= 0.8
        ]
        group["tracked_08_diagnostic"] = summary(high)
        report[p] = group
    report["notes"] = [
        "Each clip entry gives full, post, and ray-ownership exchange PSNR. Exchange includes all opacity shifts, irrespective of source availability.",
        "Order continuation is worse on 12 depth reversals under both hold and pull. Remain offline. Diagnose post identity and signed order separately.",
        "Repeated dev asset identities are possible. Program pairs are measurements of the same sequences. No articulated deformation or independent test set.",
    ]
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--dest", type=Path, required=True)
    args = cli.parse_args()
    buf = json.dumps(build(args.root), ensure_ascii=False, allow_nan=False, indent=1) + "\n"
    assert len(buf.encode()) <= 300000
    if args.dest.exists():
        assert args.dest.read_text() == buf
    else:
        with args.dest.open("x") as f:
            f.write(buf)
