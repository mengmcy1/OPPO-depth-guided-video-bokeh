"""Audit mask coverage, surface depth errors and the optical extent of truth bands."""

from concurrent.futures import ProcessPoolExecutor
from time import monotonic

import cv2
import numpy as np
from route3_v2data_h2_inputs import OUT, hg, jobs, sam_file, save_json, source, tag
from route3_v2data_h2_optics import (
    boundary,
    depth_truth,
    h,
    layer_path,
    optical_data,
    reference,
)
from route3_v2data_prior_metrics import regions
from scipy.ndimage import distance_transform_edt

SCALE = h.read(h.ROOT / "03_实验记录/records/route3-v2data-e1-scale-2026-12-14.json")["scales"]


def match(mask, candidates):
    count = int(mask.sum())
    best = 0.0
    prediction = None
    for m in candidates:
        intersection = int((m & mask).sum())
        iou = intersection / (count + int(m.sum()) - intersection)
        if iou > best:
            prediction = m
            best = iou
    if prediction is None:
        return {"iou": 0.0, "f2px": 0.0, "recall": 0.0}
    a, b = boundary(mask), boundary(prediction)

    def fraction(a, b):
        return float(((distance_transform_edt(~a) <= 2) & b).sum() / b.sum()) if a.any() and b.any() else 0.0

    precision, recall = fraction(a, b), fraction(b, a)
    return {
        "iou": best,
        "f2px": 2 * precision * recall / max(1e-10, precision + recall),
        "recall": float((mask & prediction).sum() / count),
    }


def components(labels, accepted):
    result = []
    for key in np.unique(labels):
        if key <= 0:
            continue
        n, regions, stats, _ = cv2.connectedComponentsWithStats((labels == key).astype("uint8"), connectivity=8)
        for i in range(1, n):
            if stats[i, -1] >= 30 and (accepted is None or (int(key), i) in accepted):
                result.append(regions == i)
    return result


def fraction(a, b):
    return float(a[b].mean()) if b.any() else None


def audit(job):
    cv2.setNumThreads(1)
    _, name, f, unit, *_ = job
    path = OUT / "diagnostic" / name / f"f{f:03d}.json"
    if path.exists():
        return path
    z, ids, ok = depth_truth(unit, f)
    with np.load(unit / "labels/scene-geometry.npz") as g:
        targets = g["foreground_object_ids"].tolist()
    sam = hg.array(sam_file(name, f))
    raw = np.unpackbits(sam["raw"], axis=-1).astype(bool)
    cleaned = components(sam["labels"], None)
    gt_masks = []
    for oid in targets:
        m = (ids == oid) & ok
        if m.any():
            width = float(np.median(distance_transform_edt(m)[m]) * 2)
            gt_masks.append(
                {
                    "id": oid,
                    "pixels": int(m.sum()),
                    "median_diameter_px": width,
                    "raw": match(m, raw),
                    "clean": match(m, cleaned),
                }
            )
    k = hg.array(source(name, f, "E1"))["K"]
    ref = reference(unit, name, f, k)
    ok &= ref["valid"]
    foreground = np.isin(ids, targets) & ok
    areas = regions(name, unit, ref, ok)
    bands = {}
    dist = distance_transform_edt(~boundary(ids, z))
    for c, _, _, masks in optical_data(job, k):
        region = list(masks.values())[-1]
        r = float((abs(1 / z[ok] - 1 / c["focus_m"]) * k[0, 0] * 0.025 / c["fstop"]).max())
        bands[c["id"]] = {
            key: {
                "radius": float(v),
                "foreground": fraction(dist <= v, foreground),
                "rods": fraction(dist <= v, areas["rod"]),
                "area": fraction(dist <= v, region),
                "full": fraction(dist <= v, ok),
            }
            for key, v in (("band2", 2), ("bandR", r))
        }
    rim = (cv2.dilate(boundary(ids).astype("uint8"), np.ones((5, 5), "uint8")) > 0) & ok
    stats = {}
    for arm in ("E0", "E1"):
        d0 = hg.array(source(name, f, arm))["depth"]
        path0 = layer_path(name, f, arm, "L0-SAM")
        accepted = {(r["id"], r["component"]) for r in h.read(path0.with_suffix(".json")) if r["selected"]}
        active = components(sam["labels"], accepted)
        fg = hg.array(path0)["fg"]
        for row in gt_masks:
            m = (ids == row["id"]) & ok
            row[arm] = dict(**match(m, active), union_recall=fraction(fg, m))
        status = h.read(layer_path(name, f, arm, "L0-GT").with_suffix(".json"))
        selected = [r for r in status if r["id"] in targets]
        row = {
            "total": len(selected),
            "pixels": sum(r["area"] for r in selected),
            "dropped": sum(not r["selected"] for r in selected),
            "dropped_pixels": sum(r["area"] for r in selected if not r["selected"]),
        }
        report = {}
        scale = 1.0 if arm == "E0" else SCALE[tag(name)]["s_gt"]["scale"]
        variants = [
            "A",
            "L0-GT",
            "L0-SAM",
            "L0-GT-b2",
            "L0-GT-b5",
            "L0-SAM-b2",
            "L0-SAM-b5",
            "L0-ID",
            "L0-GTlvl",
            "L0-BGlvl",
        ]
        if arm == "E0":
            variants += ["GT", "GTband2"]
        for variant in variants:
            if variant == "A":
                depth = d0
            elif variant == "GT":
                depth = z
            elif variant == "GTband2":
                depth = np.where((dist <= 2) & ok, z, d0)
            else:
                lp = layer_path(name, f, arm, variant)
                if not lp.is_file():
                    continue
                depth = hg.array(lp)["depth"]
            scales = {"raw": 1.0}
            if arm == "E1":
                scales["clip"] = scale
                scales["frame"] = float(np.median(1 / depth[ok]) / np.median(1 / z[ok]))
            report[variant] = {}
            for gauge, factor in scales.items():
                err = (1 / depth) / factor - 1 / z
                values = {k: float(np.median(abs(err[m]))) if m.any() else None for k, m in areas.items()}
                values.update(
                    scale=factor,
                    rim_rmse=float(np.sqrt((err[rim] ** 2).mean())) if rim.any() else None,
                    changed=int(np.count_nonzero(depth != d0)),
                )
                for key, m in (("front", foreground), ("background", ok & ~foreground)):
                    values[key + "_bias"] = float(np.median(err[m])) if m.any() else None
                report[variant][gauge] = values
        stats[arm] = {"selection": row, "depth": report}
    save_json(path, dict(name=name, frame=f, objects=gt_masks, bands=bands, **stats))
    return path


if __name__ == "__main__":
    start = monotonic()
    with ProcessPoolExecutor(5) as pool:
        for path in pool.map(audit, jobs()):
            print(path, round(monotonic() - start, 1), flush=True)
