"""Optical scale diagnostic on the 48 already rendered motion clips.

Estimate a disk radius at three times on the interior of two known layers.
Only for scoring. Does not choose a prior, edit output, or feed a camera.
The same input, fit coordinates and templates are used for every arm.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from route3_ff_motion.scene import disk_kernel
from route3_ff_optics.data import dump

from src.ff_motion import byte, linear, srgb

from .inputs import DEST
from .more import specs
from .more_inputs import MORE
from .tables import numeric, write_csv

RADII = np.arange(0, 26.01, 0.5)
TIMES = (2, 12, 22)
HERE = DEST / "radius"
PER_LAYER = 2048


def selections(meta, j):
    """A conservative layer-interior mask in original 720p coordinates."""
    p = MORE / meta["code"]
    fg = np.unpackbits(np.load(p / "masks.npy", mmap_mode="r")[j], axis=1).astype(bool)
    masks = [fg.copy(), ~fg]
    dt = j - 12
    if meta["kind"] in ("front", "middle"):
        y, x = np.ogrid[:720, :1280]
        dx = x - dt * meta["extra_velocity"][0] - meta["extra_x"]
        line = dx + meta["extra_slope"] * (y - 360)
        if meta["kind"] == "front":
            open_region = np.minimum(abs(line), abs(line - 127)) > (meta["extra_width"] / 2 + 3)
            masks[0] &= open_region
        else:
            alpha = np.minimum(line - 34 * np.sin(y / 64), np.maximum(0.5 * y - 66, np.cos(dx / 22) * 27))
            open_region = alpha < -3
        masks[1] &= open_region
    selected = []
    rng = np.random.default_rng(20261220 + j + 100 * int(meta["code"].split("-")[-1]))
    size = []
    for active in masks:
        active[[0, -1]] = False
        active[:, [0, -1]] = False
        # Exclude aperture, shutter and resize support, including the sensor border.
        field = cv2.distanceTransform(active.astype("uint8"), cv2.DIST_L2, 5) > 34
        mask = cv2.resize(field.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
        y, x = np.nonzero(mask & np.roll(mask, -3, axis=0) & np.roll(mask, -3, axis=1))
        size.append(len(y))
        which = rng.choice(len(y), size=min(len(y), PER_LAYER), replace=False)
        xy = np.stack([y[which], x[which]], 1)
        selected.append(xy[:, None] + np.array([[0, 0], [3, 0], [0, 3]])[None])
    return np.concatenate(selected), len(selected[0]), size


def sample_area(image, indices):
    # 1280x720 to 1024x576 is a rational 5:4 area resize. Each output
    # coordinate touches exactly two samples per axis. Only gamma-encode
    # those neighbours after the full-resolution convolution.
    y, x = indices.transpose(2, 0, 1)
    by, bx = (y * 5) // 4, (x * 5) // 4
    wy, wx = 4 - y % 4, 4 - x % 4
    v = 0
    for i, vi in enumerate((wy, 5 - wy)):
        for k, vk in enumerate((wx, 5 - wx)):
            color = byte(srgb(image[by + i, bx + k]))
            v = v + (vi * vk)[:, :, None] * color
    return ((v + 12) // 25).astype("uint8")


def cache(job):
    meta, j = job
    name = meta["code"]
    out = HERE / "templates" / f"{name}-{j}.npz"
    if out.is_file():
        return
    points, split, counts = selections(meta, j)
    inp = cv2.imread(str(MORE / name / f"input/{j + 1:05}.png"))[:, :, ::-1]
    x = linear(inp.astype("f") / 255)
    ref = cv2.resize(inp, (1024, 576), interpolation=cv2.INTER_AREA)
    y, u = points.transpose(2, 0, 1)
    np.testing.assert_array_equal(sample_area(x, points), ref[y, u])
    template = [
        sample_area(cv2.filter2D(x, -1, disk_kernel(float(r)), borderType=cv2.BORDER_REPLICATE), points)
        for r in RADII
    ]
    with out.open("xb") as fp:
        np.savez(fp, points=points, split=split, counts=counts, templates=np.stack(template))


def compute(workers):
    start = time.monotonic()
    (HERE / "templates").mkdir(parents=True, exist_ok=True)
    jobs = [(meta, j) for meta in specs() for j in TIMES]
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(cache, jobs), 1):
            if i in (1, 2) or not i % 6:
                print(i, len(jobs), round(time.monotonic() - start, 1), flush=True)


def measure(meta, arms):
    name = meta["code"]
    sources = {arm: np.load(MORE / name / (arm + ".npy"), mmap_mode="r") for arm in arms}
    entries = []
    for j in TIMES:
        with np.load(HERE / "templates" / f"{name}-{j}.npz") as data:
            y, x = data["points"].transpose(2, 0, 1)
            templates = data["templates"].astype("f")
            counts = data["counts"]
            cut = int(data["split"])
        t = meta["t"][j]
        for k, (zone, sel) in enumerate([("subject", slice(None, cut)), ("background", slice(cut, None))]):
            wanted = 8 * 0.8 * (t if not k else 1 - t)
            entry = {
                "clip": name,
                "frame": j + 1,
                "kind": meta["kind"],
                "zone": zone,
                "expected": float(wanted),
                "available": int(counts[k]),
                "n": int(templates[:, sel].shape[1]),
            }
            if entry["n"] < 256:
                entries.append(entry)
                continue
            a = templates[:, sel]
            energy = float(np.sqrt(np.square(a[0, :, 0] - a[16, :, 0]).mean()))
            entry["texture"] = energy
            scores = {}
            for arm, im in sources.items():
                diff = a - im[j, y[sel], x[sel]][None]
                pixel = (diff[:, :, 0] ** 2).mean((1, 2))
                contrast = ((diff[:, :, 1:] - diff[:, :, :1]) ** 2).mean((1, 2, 3))
                best, other = int(np.argmin(pixel)), int(np.argmin(contrast))
                scores[arm] = {
                    "rgb": float(0.8 * RADII[best]),
                    "contrast": float(0.8 * RADII[other]),
                    "rmse": float(np.sqrt(pixel[best])),
                }
            entry["scores"] = scores
            entries.append(entry)
    return entries


def run(protocol, workers):
    arms = ["target"]
    for p in ["vda", "dpL"]:
        if protocol == "given":
            arms += [
                "ATB-" + p,
                "auto" if p == "vda" else "point-dpL-rack",
                "mv" if p == "vda" else "point-dpL-query",
            ]
        else:
            arms += ["ATB-cluster-" + p, f"cluster-{p}-rack", f"cluster-{p}-query"]
    start = time.monotonic()
    items = []
    with ThreadPoolExecutor(workers) as pool:
        for group in pool.map(lambda v: measure(v, arms), specs()):
            items.extend(group)
    summary = {"rows": len(items), "missing": sum("scores" not in v for v in items)}
    export = []
    for entry in items:
        for arm, v in entry.get("scores", {}).items():
            export.append(
                [
                    entry["clip"],
                    entry["frame"],
                    entry["kind"],
                    entry["zone"],
                    entry["n"],
                    numeric(entry["texture"]),
                    arm,
                    numeric(entry["expected"]),
                    numeric(v["rgb"]),
                    numeric(v["contrast"]),
                    numeric(v["rmse"]),
                ]
            )
    for label, min_energy in [("all", 0), ("textured", 2.0)]:
        groups = {}
        for name in ("subject", "background"):
            for j in TIMES:
                rows = [
                    e
                    for e in items
                    if e["zone"] == name and e["frame"] == j + 1 and e.get("texture", -1) >= min_energy
                ]
                if not rows:
                    continue
                d = {"n": len(rows), "expected": rows[0]["expected"], "metrics": {}}
                for arm in arms:
                    v = np.array([[e["scores"][arm][k] for k in ("rgb", "contrast")] for e in rows])
                    d["metrics"][arm] = {
                        "median": np.median(v, axis=0).tolist(),
                        "mean": v.mean(0).tolist(),
                        "mae": np.abs(v - d["expected"]).mean(0).tolist(),
                        "saturated": int((v[:, 1] == RADII[-1] * 0.8).sum()),
                    }
                groups[f"{name}_{j + 1}"] = d
        summary[label] = groups
    print(protocol, len(export), summary["missing"], round(time.monotonic() - start, 2), flush=True)
    dump(HERE / (protocol + ".json"), items)
    dump(DEST / "statistics" / ("radius-" + protocol + ".json"), summary)
    write_csv(
        "radius-" + protocol + ".csv",
        [
            "片段",
            "帧号",
            "类型",
            "区域",
            "样本数",
            "模板变化RMS_8位",
            "方法",
            "名义半径_px",
            "拟合RGB_px",
            "拟合对比度_px",
            "最佳RGB误差RMS_8位",
        ],
        export,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["cache", "given", "auto"])
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.task == "cache":
        compute(args.workers)
    else:
        run(args.task, args.workers)
