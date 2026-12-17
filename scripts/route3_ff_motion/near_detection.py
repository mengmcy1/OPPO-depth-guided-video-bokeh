"""Diagnose the clip-level activation. No rendering or tuning using labels."""

import math

import cv2
import numpy as np
from route3_ff_atb import put

from route3_ff_motion.near_mixed import DEST, IDS, assets
from route3_ff_motion.rack_stress import specs
from route3_ff_motion.scene import shift
from src.ff_disparity import RADIUS
from src.ff_rack_near import supported_cells, use_blocker


def count(values, frame, anchor, locations):
    v = cv2.resize(values.astype("f"), (320, 180), interpolation=cv2.INTER_AREA)
    d = cv2.resize(frame.astype("f"), (320, 180), interpolation=cv2.INTER_AREA) * (RADIUS / 255)
    y = supported_cells(v, d, anchor * RADIUS)
    num, _, stats, _ = cv2.connectedComponentsWithStats((y & locations).astype("uint8"), connectivity=8)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if num > 1 else 0


def check(code):
    q, m, f, _, _, plan = specs(code, folder=DEST)
    row, (fg, _, top), rear = assets(code)
    front = top[..., 3]
    rear = rear[..., 3]
    targets = np.empty_like(m)
    bounds = np.empty_like(q)
    overlap = np.zeros_like(m)
    velocity = np.asarray(row["velocity"])
    rate = velocity * row["fraction"]
    n = max(9, 2 * math.ceil(0.7 * np.linalg.norm(rate)) + 1)
    for j in range(len(q)):
        a = shift(fg[..., 3], velocity, j - 5)
        mean = sum(shift(a, rate, (u + 0.5) / n - 0.5) for u in range(n)) / n
        targets[j] = mean * (1 - front) > 0.5
        overlap[j] = (front > 0.75) & (mean > 0.5)
        disparity = np.where(
            front > 0.5, row["ro"], np.where(mean > 0.5, 0, np.where(rear > 0.5, -row["k"] / 2, -row["k"]))
        )
        z = f[j] + disparity / RADIUS
        assert 0 <= z.min() and z.max() <= 1
        bounds[j] = np.rint(z * 255).astype("uint8")
    actual = cv2.resize(front, (320, 180), interpolation=cv2.INTER_AREA) > 0
    table = {}
    for name, mask, field in (
        ("pred", m, q),
        ("correct_mask", targets, q),
        ("correct_depth", m, bounds),
        ("both", targets, bounds),
    ):
        active, counts = use_blocker(field, mask, f)
        inside = [count(v, fr, anchor, actual) for v, fr, anchor in zip(mask, field, f, strict=True)]
        assert all(x <= y for x, y in zip(inside, counts, strict=True))
        peak = max(min(inside[j : j + 3]) for j in range(len(inside) - 2))
        table[name] = dict(
            active=active, counts=counts, on_bar=inside, peak_on_bar=peak, bar_trigger=peak >= math.pi * 4
        )
    assert table["pred"]["active"] == plan["auto"] and table["pred"]["counts"] == plan["crossing"]
    votes = (q.astype("f") / 255 - f[:, None, None]) * RADIUS
    return dict(
        table=table,
        overlap=int(overlap.sum()),
        iou=float((m & targets).sum() / (m | targets).sum()),
        swallowed=float(m[overlap].mean()) if overlap.any() else None,
        ahead=float((votes[overlap] > 1).mean()) if overlap.any() else None,
    )


if __name__ == "__main__":
    cv2.setNumThreads(2)
    for code in IDS:
        file = DEST / (code + "-gate.json")
        if file.exists():
            continue
        a = check(code)
        put(file, a)
        print(
            code,
            [r["peak_on_bar"] for r in a["table"].values()],
            a["iou"],
            a["swallowed"],
            a["ahead"],
            flush=True,
        )
