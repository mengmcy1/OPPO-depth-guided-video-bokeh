"""Optical and layer measures. These routines are evaluation-only."""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_video_io import dump

from .more_inputs import prompt_stem
from .motion_variants import PRIORS, frame_path
from .order_scene import KINDS, LENSES, RES
from .stats import read


def truth(path):
    with np.load(path) as z:
        pin = z["pin"].astype("f") / 255.0
        gt = {k: z[k] for k in LENSES}
        weight = {k: z[k + "_w"].astype("f") / 255.0 for k in LENSES}
    return pin, gt, weight


def measured(im, ref, masks):
    error = (((im.astype("f") - ref) / 255) ** 2).mean(2)
    return {
        k: [float(weight.sum(dtype="d")), float((error * weight).sum(dtype="d"))]
        for k, weight in masks.items()
    }


def zones(pin, lens):
    post = pin[..., 1] + pin[..., 2]
    return dict(
        full=np.ones_like(post),
        front=pin[..., 1],
        rear=pin[..., 2],
        intersection=pin[..., 4],
        pole=post,
        band=cv2.dilate(post, np.ones((23, 23), "uint8")),
        exchange=lens[..., 2],
        body=pin[..., 0],
        back=pin[..., 3],
    )


def prediction(f):
    with np.load(f) as z:
        base = {k: z[k] for k in LENSES}
        alt = {k: base[k] + z["delta_" + k] if "delta_" + k in z else base[k] for k in LENSES}
        alpha = z["base"][0].astype("f") / 255.0
        revised = z["appeared"][0].astype("f") / 255.0 if "appeared" in z else alpha
        initial = z["raw"].astype("f") / 255.0
        masks = np.unpackbits(z["selection"], axis=2).astype("f")
    return {"base": base, "cross": alt}, {"base": alpha, "cross": revised}, initial, masks


def measure(job):
    folder, row, p = job
    code = row["code"]
    dest = folder / "scores" / code / (p + ".json")
    if dest.exists():
        return
    cv2.setNumThreads(1)
    dev = folder / "dev" / code
    tr = np.load(dev / (prompt_stem(p) + ".npy"), mmap_mode="r")
    order = read(folder / "replay" / code / (p + ".json"))["order"]
    results = []
    for i in range(25):
        pin, gt, w = truth(dev / f"truth/{i + 1:02}.npz")
        img, alpha, prob, support = prediction(frame_path(folder / "replay", code, p, i))
        actor = pin[..., 0] > 0.5
        m = cv2.resize(tr[i].astype("uint8"), RES, interpolation=cv2.INTER_NEAREST_EXACT) > 0
        iou = float((m & actor).sum() / max(1, (m | actor).sum()))
        role = {}
        selected = {
            a: cv2.dilate(t, np.ones((7, 7), "uint8")) * prob for a, t in zip(order, support, strict=True)
        }
        for k, prior in {**selected, "top_base": alpha["base"], "top_cross": alpha["cross"]}.items():
            role[k] = {
                tag: [float(r.sum(dtype="d")), float((prior * r).sum(dtype="d"))]
                for tag, r in (
                    ("front", pin[..., 1]),
                    ("rear", pin[..., 2]),
                    ("cover", pin[..., 4]),
                    ("other", pin[..., 0] + pin[..., 3]),
                )
            }
        record = dict(index=i + 1, iou=iou, role=role, changed=alpha["base"] is not alpha["cross"])
        for k in LENSES:
            mask = zones(pin, w[k])
            scores = {"base": measured(img["base"][k], gt[k], mask)}
            scores["cross"] = measured(img["cross"][k], gt[k], mask) if record["changed"] else scores["base"]
            record[k] = scores
        results.append(record)
    dump(dest, dict(code=code, kind=row["kind"], p=p, frames=results))
    print(code, p, flush=True)


def merge(values):
    return np.sum(np.array(values, dtype="d"), 0)


def psnr(data):
    return float(10 * math.log10(data[0] / data[1])) if min(data) > 0 else None


def summary(block):
    frames = [f for r in block for f in r["frames"]]
    role = {}
    for tag in frames[0]["role"]:
        role[tag] = {}
        for key in frames[0]["role"][tag]:
            total, taken = merge([f["role"][tag][key] for f in frames])
            role[tag][key] = None if total == 0 else float(taken / total)
    out = dict(
        n=len(block),
        changed=sum(f["changed"] for f in frames),
        iou=float(np.mean([f["iou"] for f in frames])),
        role=role,
    )
    for lens in LENSES:
        out[lens] = {}
        for tag in frames[0][lens]:

            def m(f, k):
                return f[lens][tag][k]

            stats = {key: psnr(merge([m(f, key) for f in frames])) for key in frames[0][lens][tag]}
            stats["clip_db"] = float(
                np.mean([psnr(merge([m(f, "full") for f in r["frames"]])) for r in block])
            )
            out[lens][tag] = stats
        d = [
            psnr(merge([f[lens]["cross"]["full"] for f in r["frames"]]))
            - psnr(merge([f[lens]["base"]["full"] for f in r["frames"]]))
            for r in block
        ]
        out[lens]["matched"] = dict(
            mean=float(np.mean(d)),
            median=float(np.median(d)),
            up=sum(x > 1e-7 for x in d),
            down=sum(x < -1e-7 for x in d),
            tie=sum(abs(x) <= 1e-7 for x in d),
        )
    return out


def collect(folder):
    plan = read(folder / "plan.json")
    result = {}
    for p in PRIORS:
        clips = [read(folder / "scores" / r["code"] / (p + ".json")) for r in plan]
        assert len(clips) == 24 and all(len(v["frames"]) == 25 for v in clips)
        result[p] = {}
        for key, kinds in (("all", KINDS), ("swap", KINDS[:2]), *((k, [k]) for k in KINDS)):
            result[p][key] = summary([v for v in clips if v["kind"] in kinds])
        result[p]["clips"] = {v["code"]: summary([v]) for v in clips}
    dest = folder / "scores/summary.json"
    if dest.exists():
        assert read(dest) == result
    else:
        dump(dest, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--available", action="store_true")
    args = cli.parse_args()
    tasks = []
    for row in read(args.out / "plan.json"):
        name = row["code"]
        for prior in PRIORS:
            if args.available and not (
                (args.out / "replay" / name / (prior + ".json")).is_file()
                and (args.out / "dev" / name / "labels.json").is_file()
            ):
                continue
            tasks.append((args.out, row, prior))
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(measure, tasks))
    if not args.available:
        collect(args.out)
