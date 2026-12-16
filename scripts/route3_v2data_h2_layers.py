"""L0 development sweep. The SAM path has no access to labels in refine()."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import monotonic

import cv2
import numpy as np
from route3_v2data_h2_inputs import (
    HARD,
    hg,
    sam_file,
    save_json,
    save_npz,
    source,
    tag,
    views,
)
from route3_v2data_h2_optics import depth_truth, layer_path

from src.mask_layers import refine


def shift_medians(depth, ids, valid, domain, truth):
    rho = 1 / depth
    shifted = rho.copy()
    log = []
    for oid in np.unique(ids[domain]):
        mask = domain & (ids == oid) & valid
        if not mask.any() or oid <= 0:
            continue
        change = np.median(1 / truth[mask]) - np.median(rho[mask])
        candidate = rho + change
        good = mask & (candidate > 0) & np.isfinite(candidate)
        shifted[good] = candidate[good]
        log.append({"id": int(oid), "shift": float(change), "fallback": int((mask & ~good).sum())})
    return np.where(shifted == rho, depth, 1 / shifted), log


def build(view):
    cv2.setNumThreads(1)
    name, frame, unit = view
    is_target = frame in (1, 30, 60)
    hard = frame == 30 and tag(name) in HARD
    actual = hg.array(sam_file(name, frame))["labels"]
    truth, obj, valid = depth_truth(unit, frame)
    with np.load(unit / "labels/scene-geometry.npz") as a:
        principal = a["foreground_object_ids"].tolist()
    for arm in ("E0", "E1"):
        with np.load(source(name, frame, arm)) as f:
            z = f["depth"]
        for key, labels in [("SAM", actual), ("GT", obj)]:
            for width in [3, 2, 5] if is_target else [3]:
                variant = "L0-" + key + ("" if width == 3 else "-b" + str(width))
                dest = layer_path(name, frame, arm, variant)
                if not dest.is_file():
                    outputs, log = refine(z, labels, width)
                    save_json(dest.with_suffix(".json"), log)
                    save_npz(dest, **outputs)
                if key != "GT" or width != 3 or not is_target:
                    continue
                main = hg.array(dest)
                if arm == "E0":
                    for suffix, area in [("GTlvl", main["fg"]), ("BGlvl", ~main["fg"])]:
                        target = layer_path(name, frame, arm, "L0-" + suffix)
                        if target.exists() or (suffix == "BGlvl" and not hard):
                            continue
                        d, entries = shift_medians(main["depth"], obj, valid, area, truth)
                        save_json(target.with_suffix(".json"), entries)
                        save_npz(target, depth=d)
                target = layer_path(name, frame, arm, "L0-ID")
                if hard and not target.is_file():
                    corrected, entries = refine(z, obj, forced=principal)
                    save_json(target.with_suffix(".json"), entries)
                    save_npz(target, **corrected)
    return name, frame


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    start = monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        for item in pool.map(build, list(views())):
            print(*item, round(monotonic() - start, 2), flush=True)
