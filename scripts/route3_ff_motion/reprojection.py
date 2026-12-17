"""How well does rigid reprojection describe the same foreground/background points?

Use only in-window, forward-adjacent pairs. The synthetic references are
the original independently animated layers, not ground-truth 6-DoF cameras.
For real videos the archived DIS field is a proxy, not physical ground truth.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
from route3_ff_atb import origin, put

from route3_ff_motion.camera import (
    CATEGORIES,
    HOME,
    KEYS,
    REVEAL,
    TILTED,
    files,
    project_rel,
    read,
)
from route3_ff_motion.new import NEW, POINTS
from route3_ff_motion.validation import check_annotation
from src.ff_alpha import distance
from src.ff_detail import window_intrinsics


def evaluate(code):
    root = files(code)[0]
    syn = code in KEYS or code in TILTED
    if syn:
        plan = read(root / "scene.json")
    fieldroot = NEW if code in POINTS else origin(code).parent
    metadata = read(REVEAL / f"inputs/{code}/meta.json")
    n = metadata["n"]

    @lru_cache(2)
    def support(j):
        if syn:
            with np.load(root / f"frames/{j:03}.npz") as data:
                v = data["subject"].astype("f")
                ids = data["ids"]
            return (v > 0.98) & (ids == 1), (v < 0.02) & (ids == 0)
        mask, _ = check_annotation(code, j + 1)
        d = distance(mask)
        return d > 4, d < -4

    errors = {"subject": [], "background": []}
    coverage = []
    pairs = 0
    focal = []
    y, x = np.mgrid[6:720:12, 6:1280:12]
    px = np.stack([x.ravel(), y.ravel()], 1)
    u = (px + 0.5) / 2.5 + [0, 112]
    pix = np.column_stack([u, np.ones(len(px))])
    for row in read(root / "prior.json"):
        begin = row["start"]
        with np.load(root / f"inputs/prior-{begin:06}.npz") as f:
            da = dict(f)
        pose = da["pose"].astype("d")
        old = np.median(da["predicted_K"], 0).astype("d")
        calibrated = window_intrinsics(da["predicted_K"], row["native_shape"], da["depth"].shape[1:])[0].astype(
            "d"
        )
        focal.append(float(calibrated[0, 0]))
        for i in range(len(pose) - 1):
            j = begin + i
            warps = metadata["observations"][j]["warps"]
            if len(warps) != 1 + int(j > 0):
                continue
            affine = np.asarray(warps[-1]["transform"])
            pairs += 1
            c = u[:, 0].astype(int)
            r = u[:, 1].astype(int)
            ok = da["confidence"][i, r, c] > 0
            z = da["depth"][i, r, c].astype("d")

            def delta(k, z=z, pose=pose, i=i):
                return (project_rel(pix, z, pose[i], pose[i + 1], k) - u) * 2.5

            offsets = {
                "fixed": delta(calibrated),
                "old": delta(old),
                "affine": px @ affine[:, :2].T + affine[:, 2] - px,
                "none": np.zeros_like(px),
            }
            if not syn:
                with np.load(fieldroot / f"flow-{code}/{j + 1:02d}.npz") as f:
                    flow = f["p"][y, x].reshape(-1, 2) - px
                    ok &= f["valid"][y, x].ravel()
            for t, key in enumerate(errors):
                tgt = support(j)[t][y, x].ravel()
                if syn:
                    flow = np.asarray(plan["velocity"] if not t else plan.get("bg_velocity", [0.0, 0.0]))
                target = np.round(px + flow).astype(int)
                a, b = target.T
                valid = (
                    tgt
                    & (a >= 0)
                    & (a < 1280)
                    & (b >= 0)
                    & (b < 720)
                    & support(j + 1)[t][b.clip(0, 719), a.clip(0, 1279)]
                )
                match = valid & ok
                coverage.append([t, int(valid.sum()), int(match.sum())])
                errors[key].append(
                    np.column_stack([np.linalg.norm((v - flow)[match], axis=1) for v in offsets.values()])
                )
    result = {"frames": n, "pairs": pairs, "fx512": focal, "group": plan["kind"] if syn else "real"}
    for t, key in enumerate(errors):
        vals = np.concatenate(errors[key])
        if not len(vals):
            continue
        total = sum(z[1] for z in coverage if z[0] == t)
        result[key] = {
            "n": len(vals),
            "valid": total,
            **{
                arm: np.percentile(values, [50, 90]).tolist()
                for arm, values in zip(offsets, vals.T, strict=True)
            },
        }
    return result


if __name__ == "__main__":
    cv2.setNumThreads(1)
    codes = [c for group in CATEGORIES.values() for c in group if c != "horse"]
    with ThreadPoolExecutor(3) as threads:
        detail = dict(zip(codes, threads.map(evaluate, codes), strict=True))
    put(HOME / "alignment.json", detail)
    for k in ("still", "motion", "pan", "occluder", "tilt", "real"):
        for region in ("subject", "background"):
            group = [v[region] for v in detail.values() if v["group"] == k and region in v]
            print(
                k,
                region,
                len(group),
                [round(np.median([r[arm][0] for r in group]), 3) for arm in ["fixed", "old", "affine", "none"]],
            )
