"""Inspect the most regressive transitions in the fixed real set.

Rank by change in the original annotation-based score, before reading
the actual images. These selections are deliberately pessimistic and
never used by the inference code or to fit the checkpoints.
"""

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from route3_ff_visuals import grid

from route3_ff_motion.camera import HOME, NETS, RUN, Clip, read
from route3_ff_motion.camera_review import external
from route3_ff_motion.new import NEW, POINTS
from route3_ff_motion.probe import lum
from route3_ff_motion.render import Render
from route3_ff_motion.validation import check_annotation
from src.ff_alpha import distance


def rank():
    rows = []
    for f in sorted((HOME / "show").glob("*-detail.json")):
        code = f.stem.removesuffix("-detail")
        if code == "horse":
            continue
        old = read(HOME / "films" / f.name)
        new = read(f)
        for j, (a, b) in enumerate(zip(old, new, strict=True), 1):
            if j == 1:
                continue
            d = [b["S32"][q] - a["old"][q] for q in ("temporal", "vepi", "p95")]
            rows.append((code, j, *d))
    assert len(rows) == 364
    delta = np.array([r[2:] for r in rows])
    return [max(rows, key=lambda v: v[2]), min(rows, key=lambda v: v[3])], {
        "n": len(rows),
        "median": np.median(delta, 0).tolist(),
        "temporal_nonincrease": int((delta[:, 0] <= 0).sum()),
        "p95_nonincrease": int((delta[:, 2] <= 0).sum()),
        "largest_jump": float(delta[:, 0].max()),
        "largest_vepi_drop": float(delta[:, 1].min()),
        "columns": ["temporal", "vepi", "p95"],
    }


@torch.inference_mode()
def check():
    cases, results = rank()
    dest = HOME / "audit"
    dest.mkdir(exist_ok=True)
    method = Render(
        RUN / "kernel",
        {**NETS, "weights": HOME / "matched/net.pt"},
        ("adaptive",),
        device_controls=True,
        prune=True,
    )
    cv2.setNumThreads(1)
    for code, j, increase, drop, _ in cases:
        root = dest / f"{code}-{j}"
        if root.with_suffix(".json").exists():
            continue
        clip = Clip(code)
        seq = []
        gt = []
        for k in (j - 1, j, j + 1):
            x, m, q, fd, adj = clip.frame(k - 1)
            out = method(x, None, None, m, q, fd, adjacent=adj, samples=32, scheme="split")["adaptive"]
            prev = clip.reference(k - 1)
            seq.append([x[:, :, ::-1], external(clip.source, k), prev, out])
            gt.append(check_annotation(code, k)[0])
        with np.load((NEW if code in POINTS else clip.root.parent) / f"flow-{code}/{j - 1:02}.npz") as z:
            warp, valid = z["p"], z["valid"]
        valid = valid & (abs(distance(gt[0])) <= 2)
        changes = []
        for index in (2, 3):
            a, b = [lum(row[index]) - lum(row[0]) for row in seq[:2]]
            changes.append(abs(a - cv2.remap(b, warp, None, cv2.INTER_LINEAR)) * valid)
        delta = changes[1] - changes[0]
        np.testing.assert_allclose(delta[valid].mean(), increase, atol=5.0e-5)
        size = 200
        weight = cv2.boxFilter(delta.clip(0), -1, (size, size), normalize=False, borderType=cv2.BORDER_CONSTANT)
        y, x = map(int, np.unravel_index(weight[100:-99, 100:-99].argmax(), (521, 1081)))
        crop = np.s_[y : y + size, x : x + size]
        locations = [[v[crop] for v in row] for row in seq]
        fp = f"第 {j - 1}、{j}、{j + 1} 帧。局部按原 R3 与轻量版的时序误差增量选取。"
        grid(f"{code}   /   退步较大的局部", ["原片", "ATB", "原 R3", "轻量 32 点"], locations, 300, fp).save(
            root.with_suffix(".png")
        )
        moving = abs((seq[1][-1].astype("f") - seq[1][-2]))[crop]
        details = {
            "name": code,
            "end": j,
            "box": [x, y, size, size],
            "delta_temporal": increase,
            "delta_vepi": drop,
            "crop_mean_rgb_difference": float(moving.mean()),
            "crop_max_rgb_difference": float(moving.max()),
        }
        put(root.with_suffix(".json"), details)
        print(details, flush=True)
    put(dest / "stats.json", results)


if __name__ == "__main__":
    check()
