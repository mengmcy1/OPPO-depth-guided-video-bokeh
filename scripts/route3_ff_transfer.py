"""Check fixed B/C tracking on new clips. DAVIS annotations are used for evaluation only."""

import argparse
import json

import cv2
import numpy as np
from PIL import Image
from route3_ff_flicker import ROOT, motion, score, zones
from route3_ff_track_review import NEW_CLIPS, directory
from route3_ff_track_review import TRANSFER as RUN


def annotations(code, n):
    folder = ROOT / "data/raw/DAVIS-2017/DAVIS/Annotations/Full-Resolution" / code
    result = []
    for i in range(n):
        with Image.open(folder / f"{i:05}.png") as im:
            label = np.array(im)
        if not np.isin(label, [0, 1]).all():
            raise ValueError("Expected a single annotated subject")
        result.append(cv2.resize(label, (1280, 720), interpolation=cv2.INTER_NEAREST_EXACT) == 1)
    return np.stack(result)


def metadata(code):
    root = directory(code, "guard")
    b, c = [json.loads((directory(code, key) / "render.json").read_text()) for key in ["B", "guard"]]
    with np.load(root / "track.npz") as f:
        masks = f["masks"]
    with np.load(directory(code, "B") / "track.npz") as f:
        np.testing.assert_array_equal(masks, f["masks"])
    assert len(masks) == 33 and c["soft_silhouette"] and not b["soft_silhouette"]
    assert c["smooth"] == 1 and b["smooth"] == 3
    assert all(
        b[k] == c[k]
        for k in [
            "subject_coc",
            "extend_background",
            "render_size",
            "fps",
            "samples",
            "aperture",
            "physical_focal_length_mm",
            "focus_xy",
        ]
    )
    manual = annotations(code, len(masks))
    records = []
    # Sample the original 512 grid outside the annotated subject. This proxy
    # describes predicted front-surface defocus before boundary extension.
    for i, (mask, truth, u, v) in enumerate(zip(masks, manual, b["frames"], c["frames"], strict=True)):
        assert u["raw_focus"] == v["raw_focus"] and u["fx"] == v["fx"]
        with np.load(root / "gaussians" / f"{i:06d}.npz") as f:
            z = f["z"][112:400]
        far = (
            cv2.resize(
                zones(truth, code)["distant"].astype("uint8"), (512, 288), interpolation=cv2.INTER_NEAREST_EXACT
            )
            > 0
        )
        factor = v["fx"] * 0.025 / 1.4
        predicted = factor * np.abs(1.0 / z[far] - 1.0 / v["focus"])
        records.append(
            {
                "frame": i + 1,
                "iou": float((mask & truth).sum() / (mask | truth).sum()),
                "affected": v["partial_coverage_pixels"],
                "background_radius_px": float(np.median(predicted)),
                "subject_shift_px": factor * abs(1.0 / u["focus"] - 1.0 / v["focus"]),
            }
        )
    return manual, records, c["focus_xy"]


def evaluate(code):
    truth, records, point = metadata(code)
    if not (RUN / ("flow-" + code)).is_dir():
        motion(code, root=RUN, count=len(truth))
    for mode in ("B", "guard"):
        dest = RUN / f"{code}-{mode}-score.json"
        if not dest.exists():
            score(code, directory(code, mode), dest, root=RUN, count=len(truth), manual=truth)
    b, c = [json.loads((RUN / f"{code}-{mode}-score.json").read_text()) for mode in ("B", "guard")]
    assert len(b["pairs"]) == len(c["pairs"]) == 4 * 32
    summary = {}
    for name, one in b["merged"].items():
        two = c["merged"][name]
        assert one["source"] == two["source"]
        d = np.array(
            [
                y["delta"]["mean"] - x["delta"]["mean"]
                for x, y in zip(b["pairs"], c["pairs"], strict=True)
                if x["zone"] == name
            ]
        )
        summary[name] = {
            "B": one,
            "C": two,
            "mean_wins": int((d < 0).sum()),
            "pairs": len(d),
            "median_change": float(np.median(d)),
        }
    details = RUN / f"{code}-checks.json"
    with details.open("x") as f:
        json.dump(records, f, indent=2)

    def values(name):
        return np.array([q[name] for q in records])

    return {
        "point": point,
        "frames": len(records),
        "min_iou": float(values("iou").min()),
        "median_iou": float(np.median(values("iou"))),
        "median_radius": float(np.median(values("background_radius_px"))),
        "max_focus_shift": float(values("subject_shift_px").max()),
        "zero_activation": int((values("affected") == 0).sum()),
        "median_active": float(np.median(values("affected"))),
        "regions": summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", choices=[*NEW_CLIPS, "summary"])
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.code != "summary":
        result = evaluate(args.code)
        with (RUN / f"{args.code}-summary.json").open("x") as f:
            json.dump(result, f, indent=2)
    else:
        record = {
            "base": "79ef96e",
            "setup": "DAVIS Full-Resolution RGB, frames 1..33, DA3 392, window 11, 512 geometry, 720p, K32 f/1.4, 50 mm, 24 fps, no bridge. v3 step-2400, SAM2.1 Large from one tap. C default. B --no-soft-silhouette shares track and Gaussian fields.",
            "protocol": "Motion from RGB via DIS medium, <=1px forward-backward cycle. Masks for scores only from DAVIS object 1 (nearest exact). Edge <=2 px both sides. Delta: absolute difference of signed 8-bit luma changes between output and input on same trajectory. Lower can also follow from weaker blur. No bokeh ground truth. No training.",
            "geometry": "Radius is per-frame median predicted visible-layer blur radius outside a 24px band around the annotated mask, before background extension. Report median across frames. Activation counts pixels with positive soft-boundary confidence.",
            "sequences": {code: json.loads((RUN / f"{code}-summary.json").read_text()) for code in NEW_CLIPS},
            "artifacts": {
                "root": RUN.relative_to(ROOT).as_posix(),
                "review": "web/index.html",
                "details": "{code}-{B,guard}-score.json, {code}-checks.json",
            },
        }
        with (ROOT / "03_实验记录/records" / f"{RUN.name}.json").open("x") as f:
            json.dump(record, f, ensure_ascii=False, allow_nan=False, indent=2)
