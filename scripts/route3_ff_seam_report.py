"""Separate the actual cut from the surrounding pairs. Per-surface GT is scoring only."""

from collections import defaultdict

import numpy as np
from route3_ff_optical_cache import OUT
from route3_ff_temporal import FILM, FRAMES, PREVIOUS, array, plan, quantiles, save_json


def evaluate():
    dest = OUT / "seam"
    errors = defaultdict(list)
    totals = defaultdict(int)
    for name in plan()["scenes"]:
        previous = {}
        prior_masks = None
        for f in FRAMES:
            old = array(FILM / "films" / name / f"f{f:03d}.npz")
            both = array(dest / name / f"f{f:03d}.npz")
            e = {
                k: img - old["GT_fixed" if k.startswith("fixed") else "GT_tracking"] for k, img in both.items()
            }
            if previous:
                pair = array(PREVIOUS / "truth" / name / f"pair-{f - 1:03d}-{f:03d}.npz")
                src, tar, weights = pair["source"], pair["target"], pair["weights"]
                group = "cut" if f == 31 else "other"
                for k, r in e.items():
                    region = "fixed" if k.startswith("fixed") else "tracking"
                    matches = (r.reshape(-1, 3)[tar] * weights[..., None]).sum(1)
                    residual = abs(matches - previous[k].reshape(-1, 3)[src]).mean(-1)
                    for label in ["full", "far", "rod_edge"]:
                        support = prior_masks[region if label == "far" else label].ravel()
                        selected = residual[support[src]]
                        for scene in ("all", name.split("-")[1]):
                            key = (scene, k, label, group)
                            errors[key].append(selected)
                            totals[key] += int(support.sum())
            previous = e
            prior_masks = array(FILM / "supports" / name / f"f{f:03d}.npz")
    summary = {"/".join(k): quantiles(np.concatenate(v), totals[k]) for k, v in errors.items()}
    save_json(dest / "by-cut.json", summary)
    for scene in ("all", "004", "005", "010"):
        print(
            scene,
            [
                (k, label, group, round(summary[f"{scene}/{k}/{label}/{group}"]["p95"], 5))
                for label in ("far", "full")
                for group in ("cut", "other")
                for k in ("P-hard", "P-bridge")
            ],
        )


if __name__ == "__main__":
    evaluate()
