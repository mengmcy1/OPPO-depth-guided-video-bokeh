"""Per-clip and aggregate backing diagnostics on the preregistered sample frames."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .stats import read


def group(rows):
    summary = dict(n=len(rows), head=sum(r["selected"] for r in rows))
    area = sum(r["measured"] for r in rows)
    summary.update(
        pixels=area,
        too_low=sum(r["too_low"] for r in rows) / max(area, 1),
        matched_too_low=sum(r["matched_too_low"] for r in rows) / max(area, 1),
    )
    results = {}
    for name in rows[0]["metrics"]:
        z = {}
        for key in rows[0]["metrics"][name]:
            count, err, diff = np.sum([r["metrics"][name][key] for r in rows], axis=0)
            z[key] = dict(
                psnr=10 * math.log10(count / err) if err and count else None, edge=255 * diff / max(count, 1)
            )
        z["back_mae"] = sum(r["residual"][name] for r in rows) / max(1, area)
        results[name] = z
    summary["render"] = results
    return summary


def build(root):
    clips = {f.parent.name: read(f) for f in sorted(root.glob("take-*/metrics.json"))}
    assert len(clips) == 12
    rows = [{**r, "code": code} for code, block in clips.items() for r in block]
    assert len(rows) == 74
    good = [r for r in rows if r["blocker"]]
    result = dict(
        root=root.name,
        total=len(rows),
        unavailable=len(rows) - len(good),
        overall=group(good),
        example=group([r for r in good if r["code"] == "take-18" and r["p"] == "dpL" and r["j"] == 18]),
    )
    result["conditions"] = {
        "resolution": [1024, 576],
        "pupil": 32,
        "frozen": "b0ab1e0-cross before optional edge patch",
        "indices": [3, 13, 23],
        "extra": "take-18 frame 18, both priors",
        "oracle": ["back", "alpha", "both", "feasible"],
        "measured": ["base", "local"],
        "metric": "band = +/-3 px of ground truth rod. edge = absolute horizontal second difference of RGB error, units 0..255. Residual in linear RGB on detected band.",
    }
    base = [r for r in good if r["j"] != 18]
    for k in ("vda", "dpL"):
        s = [r for r in base if r["p"] == k]
        result[k] = group(s)
    result["clips"] = {}
    for code in clips:
        s = [r for r in base if r["code"] == code]
        if not s:
            continue
        result["clips"][code] = group(s)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--dest", type=Path, required=True)
    args = cli.parse_args()
    content = json.dumps(build(args.root), ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    assert len(content.encode()) < 300_000
    if args.dest.is_file():
        assert args.dest.read_text() == content
    else:
        with args.dest.open("x") as f:
            f.write(content)
