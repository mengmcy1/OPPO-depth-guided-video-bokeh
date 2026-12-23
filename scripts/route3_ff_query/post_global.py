"""Paired video effects of the optional local color separation at unchanged triggers."""

import argparse
import json
from pathlib import Path

import numpy as np

from .motion_variants import PRIORS
from .post_report import build
from .stats import read


def report(root):
    record = build(root)
    record["control"] = {
        "base": "c2e158d frozen measurements",
        "enabled": "line detector only, no extension",
        "analysis": "Separate sampled diagnostic uses b0ab1e0 cross, unlike the full video run.",
        "activation": "only original motion head, no fallback or subject changes",
        "near": "continuous local linear mixture and opacity bound",
        "views": 32,
        "frames": 25,
        "variables": "two RGB-derived priors, fixed K16 real and 6.4 px pull",
        "parameters_added": 0,
    }
    record["pages"] = {
        "diagnostic": "http://127.0.0.1:8765/matte/index.html",
        "clips": "http://127.0.0.1:8765/color-layer/index.html",
    }
    aggregate = {}
    src = root / "observed-scores"
    summary = read(src / "synth/summary.json")["local"]
    synth = {f.stem: read(f)["local"] for f in sorted((src / "synth").glob("take-*.json"))}
    real = {f.stem: read(f) for f in sorted((src / "real").glob("*.json"))}
    assert len(real) == 50 and len(synth) == 48
    for series, clips in (("real", real), ("synth", synth)):
        metas = {code: read(root / "observed" / series / code / "ready.json") for code in clips}
        assert all(
            r["arms"] == ["local"] and r["frames"] == 25 and r["pin_max"] in (0, None) for r in metas.values()
        )
        aggregate[series] = {
            "n": len(clips),
            "pin_checks": sum(r["checks"] + r["archived_checks"] for r in metas.values()),
            "reference_max_delta": max(r["max_archive_error"] for r in metas.values()),
        }
        for p in PRIORS:
            if series == "synth":
                t = summary[p]
                items = {
                    k: {
                        "before": v["before"],
                        "after": v["after"],
                        "psnr_pair": v["after_minus_before"]["PSNR"],
                    }
                    for k, v in t.items()
                    if k in ("all", "front", "other")
                }

                def entry(z):
                    old, new = z[p]["before"]["mean"], z[p]["after"]["mean"]
                    return [
                        z[p]["changed_frames"],
                        *[new[n] - old[n] for n in ("PSNR", "SSIM", "LPIPS", "RM", "FD")],
                    ]

                items["columns"] = ["frames", "PSNR", "SSIM", "LPIPS", "RM", "FD"]
                items["clips"] = {k: entry(z) for k, z in synth.items() if z[p]["changed_frames"]}
            else:
                names = list(real["libby"][p]["base"])
                base = np.array([[z[p]["base"][key] for key in names] for z in real.values()])
                new = np.array([[z[p]["local"][key] for key in names] for z in real.values()])
                diff = new - base
                frames = {k: x["changes"][p]["local"] for k, x in metas.items()}
                items = dict(
                    before=dict(zip(names, base.mean(0), strict=True)),
                    after=dict(zip(names, new.mean(0), strict=True)),
                    mean_delta=dict(zip(names, diff.mean(0), strict=True)),
                    median_delta=dict(zip(names, np.median(diff, axis=0), strict=True)),
                    columns=["frames", *names],
                    clips={k: [frames[k], *diff[i]] for i, k in enumerate(real) if frames[k]},
                )
            items["changed"] = sum(x[0] for x in items["clips"].values())
            aggregate[series][p] = items
    record["video"] = aggregate
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--dest", type=Path, required=True)
    args = cli.parse_args()
    content = json.dumps(report(args.root), ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    assert len(content.encode()) < 300000
    if args.dest.is_file():
        assert args.dest.read_text() == content
    else:
        with args.dest.open("x") as f:
            f.write(content)
