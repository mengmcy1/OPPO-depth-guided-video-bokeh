"""Post-hoc pole diagnostic. Registration and crops are used for evaluation only."""

import cv2
import numpy as np
from route3_ff_atb import EXTRA, OUT, put
from route3_ff_atb_review import POST_X, frames
from route3_ff_flicker import luma, score
from route3_ff_transfer import annotations

ROOT = OUT / "libby"


def assess():
    methods = ["raw", "C", "bridge", "spatial", "temporal", "strong", "vda", "atb"]
    imgs = {i: r for i, r in frames("libby", methods) if 23 <= i <= 30}
    reference = imgs[27]["raw"][420:505, 556:571]
    centres = []
    rows = []
    clips = {name: {label: [] for label in methods} for name in ["centre", "left", "band"]}
    for i, guess in enumerate(POST_X, 23):
        roi = imgs[i]["raw"][345:580, guess - 12 : guess + 13]
        match = cv2.matchTemplate(roi, reference, cv2.TM_CCOEFF_NORMED)
        _, corr, _, (u, v) = cv2.minMaxLoc(match)
        cx, cy = guess + u - 5, v + 345
        centres.append([i, cx, cy, corr])
        for method, image in imgs[i].items():
            if method == "atb":
                image = cv2.resize(image, (1280, 720), interpolation=cv2.INTER_CUBIC)
            gray = luma(image).astype("f")
            for name, a, b in [("centre", -7, 8), ("left", -20, -7), ("band", -20, 21)]:
                clips[name][method].append(gray[cy : cy + 85, cx + a : cx + b])
        sl = np.s_[420:505, guess - 7 : guess + 8]
        with np.load(ROOT / f"temporal/{i:02d}.npz") as z, np.load(ROOT / f"spatial/{i:02d}.npz") as other:
            np.testing.assert_array_equal(z["before"], other["before"])
            rows.append(
                {
                    "frame": i,
                    "C": float(np.median(z["before"][sl])),
                    "spatial": float(np.median(other["after"][sl])),
                    "temporal": float(np.median(z["after"][sl])),
                    "subject_n": int(z["mask"][sl].sum()),
                    "active_n": int((z["confidence"][sl] > 0).sum()),
                    "changed": int((z["before"][sl] != z["after"][sl]).sum()),
                }
            )
    result = {}

    def describe(stack):
        return {"avg": float(np.mean(stack)), "p95": float(np.percentile(stack, 95))}

    for area, group in clips.items():
        raw_steps = np.diff(group["raw"], axis=0)
        raw_second = np.diff(group["raw"], n=2, axis=0)[3]
        record = {}
        for key, items in group.items():
            steps = np.diff(items, axis=0)
            second = np.diff(items, n=2, axis=0)[3]
            record[key] = {
                "all": describe(abs(steps)),
                "near27": describe(abs(steps[3:5])),
                "excess27": describe(abs(steps[3:5] - raw_steps[3:5])),
                "acceleration": describe(abs(second)),
                "excess_acceleration": describe(abs(second - raw_second)),
            }
        result[area] = record
    put(OUT / "post-align.json", {"frames": centres, "radius": rows, "summaries": result})
    for area, values in result.items():
        print(area, "near27 MAE / excess / acceleration / acc residual")
        for method, v in values.items():
            print(
                method,
                *[round(v[k]["avg"], 3) for k in ["near27", "excess27", "acceleration", "excess_acceleration"]],
            )


if __name__ == "__main__":
    cv2.setNumThreads(2)
    assess()
    truth = annotations("libby", 33)
    for method in ("temporal", "spatial"):
        score("libby", ROOT / method, OUT / f"libby-{method}-motion.json", root=EXTRA, count=33, manual=truth)
