"""Compare alpha replacement and nonlearned controls on the preregistered rim crops."""

import argparse

import cv2
import numpy as np
import torch
from route3_ff_alpha_score import RUN, model
from route3_ff_atb import OUT
from route3_ff_edge_review import EDGE, WINDOWS
from route3_ff_pupil import encode, inputs, render_frame

from src.ff_alpha import covered_layer, predict, supplement


def change(rgb, fields, focus, mask, old, coverage, *, guard=False):
    lens = fields["K"][0, 0] * 0.025 / 1.4
    r = (1 / fields["z"] - 1 / focus) * lens
    return (supplement if guard else covered_layer)(rgb, mask, coverage, old, r)


@torch.inference_mode()
def run(code, guard=False, binary=False):
    net = model()
    dest = RUN / ("binary" if binary else "supplement" if guard else "crops") / code
    dest.mkdir(parents=True)
    ids = [j for first, last, _ in WINDOWS[code] for j in range(first, last + 1)]
    for i, rgb, f, focus, m, old in inputs(code, set(ids)):
        j = i + 1
        ref = np.load(EDGE / code / f"{j:02d}.npz")
        y, x, h, w = ref["box"]
        sl = np.s_[y : y + h, x : x + w]
        crop = (y - 32, x - 32, h + 64, w + 64)
        raw = cv2.imread(str(OUT / code / f"input/{j:05}.png"))[:, :, ::-1]
        assert np.array_equal(ref["raw"], raw[sl])
        a = predict(net, raw, m)
        result = {"alpha": a[sl]}
        arms = (
            [("guard", a)]
            if guard
            else [("blur", cv2.GaussianBlur(m.astype("f"), (0, 0), 2.0)), ("learned", a)]
        )
        if binary:
            arms = [("binary", m.astype("f"))]
        for key, coverage in arms:
            mat = change(rgb, f, focus, m, old, coverage, guard=guard)
            image, _ = render_frame(rgb, f, focus, m, mat, crop=crop)
            result[key] = encode(image[32:-32, 32:-32])
        if j == ids[0]:
            base, _ = render_frame(rgb, f, focus, m, old, crop=crop)
            check = abs(encode(base[32:-32, 32:-32]).astype("f") - ref["hq"])
            assert check.mean() < 0.001
            zero, _ = render_frame(rgb, f, focus, m, mat, crop=crop, samples=1, stop=float("inf"))
            result.update(
                zero_mae=np.mean(abs(encode(zero[32:-32, 32:-32]).astype("f") - raw[sl])),
                base_check=check.mean(),
            )
        np.savez(dest / f"{j:02d}.npz", **result)
        print(code, j, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", choices=WINDOWS)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--guard", action="store_true")
    variant.add_argument("--binary", action="store_true")
    args = parser.parse_args()
    run(args.code, args.guard, args.binary)
