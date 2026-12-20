"""Verify the same RGB-derived controls for fixed-focus DAVIS measurement.

The original ATB benchmark used supplied disparity and subject focus.
The arms below share only RGB-derived controls and the original K=16.
"""

from collections import defaultdict

import numpy as np
from route3_ff_optics.data import dump

from .davis import EXAMPLES, RUN, shared_input
from .inputs import DEST
from .stats import paired, read
from .tables import numeric, write_csv

ARMS = ("autoATB", "autoRack", "autoQuery", "autoPush")
CHOICES = ("fixed", *ARMS)
PARTS = ("core", "boundary", "exterior")
MEASURE = [
    "VEPI_public_mp4",
    "VEPI_png",
    *(f"{label}_{k}" for label in PARTS for k in ("texture", "change")),
]


def detail(name):
    track, _, _, f = shared_input(name)
    anchor = "cluster" if track == "cluster" else "automatic"
    root = RUN / "metrics"
    region = read(root / "regional" / "-".join(ARMS) / (name + ".json"))
    original = read(root / "regional" / anchor / (name + ".json"))
    if region["track"] != track or region["iou"] != original["iou"]:
        raise ValueError((name, track))
    for area in PARTS:
        # The same old ATB outputs are present for reference in both runs.
        # The input texture, mask sizes and optical flow must be reproducible.
        a, b = [q["areas"][area]["ATB"]["sums"] for q in (region, original)]
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)
    result = {"motion_iou": float(np.mean(region["iou"])), "track": track, "methods": {}}
    for method in CHOICES:
        tag = anchor if method == "fixed" else method
        stat = read(RUN / "renders" / tag / name / "complete.json")
        np.testing.assert_array_equal(f, stat["focus"])
        if stat["frames"] != 25 or stat["track"] != track:
            raise ValueError((name, tag))
        if method == "autoATB" and [stat[k] for k in ("k", "w", "overlap", "decode", "seed")] != [
            16,
            4,
            2,
            2,
            0,
        ]:
            raise ValueError((name, tag, "ATB settings"))
        if method not in ("fixed", "autoATB") and stat["closed_first"] != 0:
            raise ValueError((name, tag, "pinhole"))
        report = read(root / "vepi" / tag / (name + ".json"))
        if len(report["frame_mp4"]) != 25 or len(report["frame_png"]) != 25:
            raise ValueError((name, tag, "frame count"))
        values = {k: report[k] for k in ("VEPI_public_mp4", "VEPI_png")}
        region_data = original if method == "fixed" else region
        for section in PARTS:
            for key in ("texture", "change"):
                values[section + "_" + key] = region_data["areas"][section][tag][key]
        result["methods"][method] = values
    return result


def main():
    info = {name: detail(name) for name in EXAMPLES}
    data = defaultdict(list)
    report = []
    for name, row in info.items():
        for tag, group in row["methods"].items():
            vector = [group[k] for k in MEASURE]
            data[tag].append(vector)
            report.append([name, row["track"], numeric(row["motion_iou"]), tag, *map(numeric, vector)])
    write_csv("davis-matched.csv", ["视频", "实际提示", "跟踪交并比", "方法", *MEASURE], report)
    means = {}
    for key, group in data.items():
        x = np.asarray(group)
        assert x.shape == (len(EXAMPLES), len(MEASURE)) and np.isfinite(x).all()
        means[key] = dict(zip(MEASURE, x.mean(0), strict=True))
        print(key, means[key], flush=True)
    comparisons = {}
    for m, c in [
        ("autoQuery", "autoATB"),
        ("autoQuery", "autoRack"),
        ("autoQuery", "autoPush"),
        ("fixed", "autoATB"),
        ("autoQuery", "fixed"),
    ]:
        a, b = np.array(data[m]), np.array(data[c])
        comparisons[m + " minus " + c] = {
            k: paired(a[:, i], b[:, i], tol=1e-8, bootstrap=True) for i, k in enumerate(MEASURE)
        }
    results = {
        "multi_count": sum(v["track"] == "cluster" for v in info.values()),
        "mean_iou": np.mean([v["motion_iou"] for v in info.values()]),
        "mean": means,
        "pairs": comparisons,
        "clips": info,
    }
    target = DEST / "statistics/davis-matched.json"
    if target.exists():
        assert results == read(target)
    else:
        dump(target, results)


if __name__ == "__main__":
    main()
