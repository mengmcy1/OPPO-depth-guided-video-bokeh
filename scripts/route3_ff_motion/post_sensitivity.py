"""Evaluate the localized pulse and the sensitivity to adjacent *input colour*.

The strip and the subregion were chosen after inspecting original results.
All swaps are counterfactuals with controls fixed at the central frame.
"""

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.camera import Clip
from route3_ff_motion.camera_report import tidy
from route3_ff_motion.post_eval import infer, trained
from route3_ff_motion.post_factors import (
    COORDS,
    DEST,
    controls,
    crop,
    luma,
    simulator,
    translated,
)


def measure(v, upper=True):
    y = luma(v)
    return float(y[:25, 13:18].mean() if upper else y[:, 13:28].mean())


def pulses():
    items = []
    c = Clip("libby")
    for point in COORDS[3:6]:
        j = point[0]
        row = controls(c, point)
        with np.load(DEST / f"local-{j:02}.npz") as z:
            for name in z.files:
                v = z[name][50:135, 74:115]
                if name in row:
                    np.testing.assert_array_equal(v, row[name])
                row[name] = v
        items.append(row)
    out = {}
    for key in items[0]:
        readings = [measure(z[key]) for z in items]
        out[key] = dict(values=readings, pulse=readings[1] - 0.5 * (readings[0] + readings[2]))
    return out


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    events = pulses()
    clip = Clip("libby")
    point = COORDS[4]
    assert point[0] == 27
    _, x, y, _ = point
    frame = clip.frame(26)
    heads = trained()
    model = simulator(("adaptive",))
    outputs = {}
    for donor in COORDS[3:6]:
        aligned = translated(clip.frame(donor[0] - 1), donor, point)
        for side, a, b in [("left", -64, -7), ("right", 8, 65)]:
            if donor == point and side == "right":
                continue
            image = frame[0].copy()
            loc = np.s_[y - 48 : y + 133, x + a : x + b]
            image[loc] = aligned[0][loc]
            np.testing.assert_array_equal(image[y : y + 85, x - 7 : x + 8], frame[0][y : y + 85, x - 7 : x + 8])
            views, _ = infer(model, heads, image, *frame[1:], clip.strength)
            outputs[side + str(donor[0])] = {k: measure(crop(v, point)) for k, v in views.items()}
    current = outputs["left27"]
    for tag, value in current.items():
        assert value == events[tag]["values"][1]
    delta = {
        s: {k: float(0.5 * (outputs[s + "26"][k] + outputs[s + "28"][k]) - v) for k, v in current.items()}
        for s in ("left", "right")
    }
    report = dict(pulses=events, swaps=outputs, mean_response=delta)
    print(tidy(report), flush=True)
    put(DEST / "sensitivity.json", tidy(report))


if __name__ == "__main__":
    main()
