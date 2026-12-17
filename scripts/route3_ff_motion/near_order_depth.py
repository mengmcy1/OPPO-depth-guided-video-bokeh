"""Compare true and input-derived defocus offsets at matched unoccluded strip locations."""

import math

import cv2
import numpy as np
from route3_ff_atb import put

from route3_ff_motion.near_mixed import DEST, IDS, assets
from route3_ff_motion.rack_stress import specs
from route3_ff_motion.scene import shift
from src.ff_disparity import RADIUS


def case(name):
    a = specs(name, folder=DEST)
    b = specs(name[:-1] + "R", folder=DEST)
    layers = []
    for data in a, b:
        layers.append((data[0].astype("f") / 255 - data[2].astype("f")[:, None, None]) * RADIUS)
    left, right = layers
    row, (fg, _, top), rear = assets(name)
    velocity = np.array(row["velocity"])
    rate = velocity * row["fraction"]
    n = max(9, 2 * math.ceil(0.7 * np.linalg.norm(rate)) + 1)
    records = []
    for j in range(len(left)):
        obj = shift(fg[..., 3], velocity, j - 5)
        subject = sum(shift(obj, rate, (i + 0.5) / n - 0.5) for i in range(n)) / n
        for front, back, bar in ((left, right, top), (right, left, rear)):
            visible = (bar[..., 3] > 0.75) & (subject == 0)
            records.append(np.stack([front[j][visible], back[j][visible]], axis=0))
    return np.hstack(records)


def facts(x):
    front, back = x
    d = front - back
    return dict(
        n=len(d),
        p50_front=float(np.median(front)),
        p50_rear=float(np.median(back)),
        p50_gap=float(np.median(d)),
        correct_order=float((d > 0).mean()),
        both_correct_side=float(((front > 0) & (back < 0)).mean()),
        rear_not_behind=float((back >= 0).mean()),
        gap_error_p50=float(np.median(abs(d - 12.0))),
    )


if __name__ == "__main__":
    cv2.setNumThreads(2)
    pairs = {k[:-2]: case(k) for k in IDS if k.endswith("L")}
    results = dict(
        offset_truth=[8.0, -4.0],
        unit="relative CoC px at 720p and subject focus; VDA inputs after remapping and before networks",
        selection="same strip, alpha>0.75, no observed subject coverage at any exposure time, both layer orders",
        by_pair={k: facts(v) for k, v in pairs.items()},
        all=facts(np.hstack(list(pairs.values()))),
    )
    put(DEST / "order-check.json", results)
    print(results)
