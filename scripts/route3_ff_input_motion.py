"""Estimate shared background displacement on original frames, separately from changes in luma."""

import json

import cv2
import numpy as np
from route3_ff_flicker import OUT, ROOT, zones
from route3_ff_track_review import WEB


def estimate(code):
    with np.load(OUT / f"full-B-{code}/track.npz") as f:
        masks = f["masks"]
    rows = []
    y, x = np.indices(masks.shape[1:], dtype="f")
    left = zones(masks[0], code)["distant"]
    for i in range(1, len(masks)):
        with np.load(OUT / f"flow-{code}" / f"{i:02d}.npz") as f:
            p, ok = f["p"], f["valid"]
        right = zones(masks[i], code)["distant"]
        selected = left & ok & (cv2.remap(right.astype("f"), p, None, cv2.INTER_LINEAR) > 0.5)
        if not selected.any():
            raise ValueError(f"No shared background for pair {i}")
        dx = float(np.median((p[..., 0] - x)[selected]))
        dy = float(np.median((p[..., 1] - y)[selected]))
        rows.append(
            {
                "from": i,
                "to": i + 1,
                "background_pixels": int(selected.sum()),
                "dx": dx,
                "dy": dy,
                "length": float(np.hypot(dx, dy)),
            }
        )
        left = right
    with (WEB.parent / f"input-motion-{code}.json").open("x") as f:
        json.dump(rows, f, indent=2)

    def percentiles(a):
        return {str(v): float(np.percentile(a, v)) for v in (50, 90, 95)}

    displacement = [r["length"] for r in rows]
    change = np.linalg.norm(np.diff(np.array([[r["dx"], r["dy"]] for r in rows]), axis=0), axis=1)
    scores = {}
    for name in ["B", "guard"]:
        data = json.loads((OUT / f"full-{name}-{code}.json").read_text())["merged"]
        scores[name] = {
            k: {label: data[k][label]["p95"] for label in ["temporal", "source", "delta"]}
            for k in ["edge", "distant"]
        }
    assert scores["B"]["edge"]["source"] == scores["guard"]["edge"]["source"]
    return {
        "pairs": len(rows),
        "length_px": percentiles(displacement),
        "step_change_px": percentiles(change),
        "min_support": min(v["background_pixels"] for v in rows),
        "luma_p95": scores,
    }


if __name__ == "__main__":
    cv2.setNumThreads(1)
    WEB.parent.mkdir(parents=True, exist_ok=True)
    metrics = {name: estimate(name) for name in ["dog", "swan"]}
    record = {
        "base": "0e9f652",
        "date": "2026-12-16",
        "input": "DAVIS RGB at 1280x720, review playback at 24 fps, no stabilization. Precomputed DIS forward/backward flow on unprocessed images, cycle error <=1 px. Use only correspondences >24 px outside the tracked subject at both endpoints.",
        "method": "For each adjacent pair, take componentwise median background displacement. Report magnitude and norm of vector change between consecutive pairs. Camera tracking, parallax, moving backgrounds and estimation errors can all contribute.",
        "luma": "Reused previous complete clips. Same raw correspondences. Delta is absolute difference of signed output vs input changes. Edge is within 2 px. Distant means distant from tracked mask in the image.",
        "metrics": metrics,
        "tracking": "C default for protected autofocus. B --no-soft-silhouette, A --natural-subject. Explicit --smooth takes priority. Manual, untracked and alternative compositors unchanged.",
        "review": WEB.relative_to(ROOT).as_posix() + "/index.html",
        "detail": "input-motion-{dog,swan}.json",
    }
    target = ROOT / "03_实验记录/records" / f"{WEB.parent.name}.json"
    with target.open("x") as f:
        json.dump(record, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(metrics))
