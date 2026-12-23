"""Assemble a compact, paired report for the two eligibility tests."""

import argparse
import json
from pathlib import Path

import numpy as np

from .stats import read


def build(root):
    config = dict(
        version="c2e158d",
        frozen="8890bcc plus archived dog-agility overlay",
        count=25,
        resolution=[1024, 576],
        rays=32,
        hold_control=16,
        rack_radius=6.4,
        reference_samples=256,
        confirm=2,
        age=12,
        overlap=0.45,
        min_area=64,
        dis="half-size FAST",
        flow_threshold=1.5,
        rgb_threshold=45,
        gap_px=40,
        erosion=5,
        core_width_fraction=0.58,
        weak_below=0.25,
        train=False,
        parameter_delta=0,
        paired_release="route3-overall-2026-12-22",
        selection="Both directions use a frozen multi-frame detector. Neither is a streaming method.",
    )
    data = dict(config=config, replay={}, priors={}, viewer="http://127.0.0.1:8765/continuity/index.html")
    for p in ("vda", "dpL"):
        per = data["priors"][p] = {}
        for render, selector in (("render", "select"), ("guarded", "cross")):
            if render not in data["replay"]:
                report = data["replay"][render] = {}
                for series, n in (("synth", 48), ("real", 50)):
                    rows = [read(f) for f in (root / render / series).glob("*/ready.json")]
                    assert len(rows) == n and all(r["pin_max"] in (0, None) for r in rows)
                    report[series] = {
                        "clips": len(rows),
                        "base_checks": sum(r["archived_checks"] for r in rows),
                        "extra_checks": sum(r["checks"] for r in rows),
                        "max_base_error": max(r["max_archive_error"] for r in rows),
                    }
            masks = read(root / ("masks-" + selector) / "summary.json")[p]
            folder = root / (render + "-scores")
            table = read(folder / "synth/summary.json")
            clips = {f.stem: read(f) for f in sorted((folder / "synth").glob("take-*.json"))}
            real = {f.stem: read(f)[p] for f in sorted((folder / "real").glob("*.json"))}
            assert len(real) == 50 and len(clips) == 48
            meta = {k: read(root / render / "real" / k / "ready.json")["changes"][p] for k in real}

            def agg(k):
                return {m: float(np.mean([r[k][m] for r in real.values()])) for m in real["libby"][k]}

            for k, t in table.items():
                overall = t[p]["all"]
                base = dict(masks=masks["base"], synth=overall["before"], real=agg("base"))
                if "base" in per:
                    assert per["base"] == base
                per["base"] = base

                def change(c):
                    r = clips[c][k][p]
                    return [r["changed_frames"], r["after"]["mean"]["PSNR"] - r["before"]["mean"]["PSNR"]]

                per[k] = dict(
                    masks=masks[k],
                    synth=overall["after"],
                    real=agg(k),
                    pair=overall["after_minus_before"]["PSNR"],
                    front={s: t[p]["front"][s] for s in ("before", "after")},
                    changed_synth={c: change(c) for c in clips if change(c)[0]},
                    changed_real={c: r[k] for c, r in meta.items() if r[k]},
                )
    data["conclusions"] = [
        "Crossing-gated continuation recovers 30 of 93 low-opacity observations, large opacity jumps 29 to 22. Unchanged false coverage on 1800 frames without a front post.",
        "Paired median PSNR difference zero for both priors. Gains are concentrated, residual fine lines and late weak proposals remain.",
        "No new weights. Positive evidence for extending an already observed identity, no evidence of reliable order reversal from the fixed-order benchmark.",
    ]
    data["artifacts"] = {
        "root": root.name,
        "experiments": [
            "observations",
            "select",
            "cross",
            "masks-select",
            "masks-cross",
            "render",
            "guarded",
            "render-scores",
            "guarded-scores",
        ],
        "report": "汇总.md",
    }
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--dest", type=Path, required=True)
    args = cli.parse_args()
    content = json.dumps(build(args.root), ensure_ascii=False, allow_nan=False, indent=1) + "\n"
    assert len(content.encode()) < 300_000
    if args.dest.exists():
        assert args.dest.read_text() == content
    else:
        with args.dest.open("x") as f:
            f.write(content)
