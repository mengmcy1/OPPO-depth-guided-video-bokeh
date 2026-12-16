"""Stratify the remaining error by the maximum relative front/back displacement.

K bounds the disparity-induced shift between two supplied surfaces, because
both disparities are in [0,1]. It does not bound the prior's hidden depth.
"""

import cv2
import numpy as np
from route3_ff_expand import ARCHIVE, MIDDLE, RUN, schedule, write
from route3_ff_visuals import grid

LABELS = ("step", "within_k", "beyond_k")


def frame(task, folder):
    name = task["name"]
    src = ARCHIVE / name
    q = cv2.imread(str(next((src / "disparity").glob(f"{MIDDLE:05d}_zf_*.png"))), 0)
    step = cv2.morphologyEx(q, cv2.MORPH_GRADIENT, np.ones((5, 5), "uint8")) > 0
    adjacent = (
        cv2.distanceTransform((~step).astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= task["strength"]
    )
    supports = [step, ~step & adjacent, ~adjacent]
    key = f"{MIDDLE:05d}.png"
    images = [
        cv2.imread(str(path))[:, :, ::-1]
        for path in (
            src / "gt_mpib_public_srgb" / key,
            src / "pred_any2bokeh" / key,
            RUN / name / "srgb" / key,
            RUN / "edges/all" / name / f"{MIDDLE:05d}-split.png",
        )
    ]
    err = np.square((np.array(images[1:]).astype("f") - images[0]) / 255.0).sum(-1)
    if name == "repro_197":
        score = cv2.boxFilter(err[2] - err[0], -1, (216, 144))
        y, x = np.unravel_index(score[72:-71, 108:-107].argmax(), (q.shape[0] - 143, q.shape[1] - 215))
        im = cv2.imread(str(src / "rgb" / key))[:, :, ::-1]
        exact = [im, *images[1:], images[0]]
        grid(
            "K = 32    /    repro_197   ·   与 ATB 差距最大的第 13 帧",
            ["输入", "ATB", "高斯 · sRGB", "高斯 · sRGB + 双层", "合成参考"],
            [[v[y : y + 144, x : x + 216] for v in exact]],
            340,
            f"定位额外误差最大的 216 × 144 区域    ·    左上角 ({x}, {y})     ·    同位置像素对比",
        ).save(folder / "failure.png")
    return np.array([[mask.sum(), *err[:, mask].sum(1, dtype="float64")] for mask in supports])


def main():
    cv2.setNumThreads(1)
    folder = RUN / "panels"
    folder.mkdir(exist_ok=True)
    plan = schedule()
    all_rows = np.stack([frame(t, folder) for t in plan])
    result = {}
    for k in ("all", 4, 8, 16, 32, "repro_197"):
        rows = all_rows[[k in ("all", t["strength"], t["name"]) for t in plan]].sum(0)
        result[str(k)] = {
            lab: {
                "pixels": int(r[0]),
                "sse": r[1:].tolist(),
                "psnr": (-10 * np.log10(r[1:] / (3 * r[0]))).tolist(),
            }
            for lab, r in zip(LABELS, rows, strict=True)
        }
        print(k, rows.round(3), flush=True)
    write(RUN / "reach.json", result)


if __name__ == "__main__":
    main()
