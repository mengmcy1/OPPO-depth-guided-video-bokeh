"""Frozen historical crops for the candidate review, including the previously selected B arm."""

import cv2
import numpy as np
from route3_ff_atb import put
from route3_ff_edge_report import SCENES, WINDOWS, measure

from route3_ff_motion.cache import RUN
from route3_ff_motion.probe import extra, lum, region

CANDIDATES = {
    "R1": ("guard", "low"),
    "R2": ("plate", "shutter"),
    "R2J": ("joint", "joint"),
    "open": ("joint", "offset"),
    "R3": ("evidence", "adaptive"),
    "revert": ("conflict", "conflict"),
    "ridge": ("ridge", "ridge"),
}


def measurements(candidates=None):
    candidates = CANDIDATES if candidates is None else candidates
    areas = {}
    example = {}
    for code, number, center, label, _ in SCENES:
        begin, end, _ = WINDOWS[code][number]
        series = []
        prev = None
        for j in range(begin, end + 1):
            d = region(code, j)
            y, x, h, w = d["box"]
            for name, (source, key) in candidates.items():
                with np.load(RUN / source / code / f"{j:03d}.npz") as item:
                    d[name] = item[key][y : y + h, x : x + w]
            scores, prev = measure(d, code, j, prev, extra_methods=["previous", *candidates])
            for name in scores:
                scores[name].update(extra(d[name], d["raw"], d["distance"]))
                if code == "dog" and j == 34:
                    luma = lum(d[name])
                    example[name] = luma[375 - y, 532 - x : 534 - x].tolist()
            series.append(scores)
        areas[code + str(center)] = {
            "label": label,
            "n": len(series),
            "mean": {
                name: {
                    metric: float(np.mean([s[name][metric] for s in series if metric in s[name]]))
                    for metric in series[-1][name]
                }
                for name in series[-1]
            },
        }
    return {"areas": areas, "dog_pair_375_532_533": example}


if __name__ == "__main__":
    cv2.setNumThreads(1)
    data = measurements()
    for name, part in data["areas"].items():
        print(
            name,
            {
                key: np.round([part["mean"][key][m] for m in ("jump", "excess", "temporal")], 3).tolist()
                for key in ("hq", "previous", "atb", "R1", "R2J", "R3")
            },
        )
    print(data["dog_pair_375_532_533"])
    put(RUN / "window-scores.json", data)
