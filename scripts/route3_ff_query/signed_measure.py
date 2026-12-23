"""Independent scoring on the dynamic order set, after RGB prediction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_video_io import dump

from .motion_variants import PRIORS, frame_path
from .order_measure import measured, merge, psnr, truth, zones
from .order_scene import KINDS, LENSES
from .stats import read


def load(record):
    with np.load(record) as z:
        maps = z["field"].astype("f") / 255.0
        images = {
            k[:-5]: {"hold": z[k], "pull": z[k] + z[k[:-5] + "_pull"]} for k in z.files if k.endswith("_hold")
        }
    return maps, images


def evidence(w, mask):
    return [float(mask.sum(dtype="d")), float((mask * w).sum(dtype="d"))]


def process(job):
    args, row, p = job
    cv2.setNumThreads(1)
    code = row["code"]
    path = args.root / "native" / args.name
    dest = path / "scores" / code / (p + ".json")
    if dest.is_file():
        return
    marker = path / code / "done.json"
    if args.available and not marker.is_file():
        return
    info = read(marker)
    assert p in info["priors"] and info["n"] == 25 and info["pin_max"] <= 1
    base = read(args.dev / "scores" / code / (p + ".json"))
    results = []
    for i, old in enumerate(base["frames"]):
        pin, gt, w = truth(args.dev / "dev" / code / f"truth/{i + 1:02}.npz")
        maps, images = load(frame_path(path, code, p, i))
        n, s, m = maps[:3]
        mid = (1 - s) * (1 - n) * m
        role = dict(top_base=old["role"]["top_base"], top_cross=old["role"]["top_cross"])
        for k, h in (("near", n), ("tracked", s * (1 - n)), ("middle", mid)):
            role[k] = {
                label: evidence(h, area)
                for label, area in (
                    ("front", pin[..., 1]),
                    ("rear", pin[..., 2]),
                    ("other", pin[..., 0] + pin[..., 3]),
                    ("actor", pin[..., 0]),
                )
            }
        rec = dict(j=i + 1, role=role, iou=old["iou"])
        for lens in LENSES:
            weight = zones(pin, w[lens])
            rec[lens] = dict(old[lens])
            for method, data in images.items():
                rec[lens][method] = measured(data[lens], gt[lens], weight)
        results.append(rec)
    dump(dest, dict(code=code, p=p, kind=row["kind"], metrics=results))
    print(code, p, flush=True)


def combine(items):
    frames = [f for r in items for f in r["metrics"]]
    out = {"clips": len(items), "iou": np.mean([f["iou"] for f in frames]).item()}
    role = {}
    for k, rows in frames[0]["role"].items():
        role[k] = {}
        for zone in rows:
            den, num = merge([f["role"][k][zone] for f in frames])
            role[k][zone] = None if not den else float(num / den)
    out["role"] = role
    for lens in LENSES:
        scores = {}
        for k in frames[0][lens]:
            stats = {}
            for area in frames[0][lens][k]:
                data = [merge([f[lens][k][area] for f in r["metrics"]]) for r in items]
                stats[area] = psnr(merge(data))
                if area == "full":
                    empty = [psnr(elem) for elem in data]
                    stats["clip_db"] = float(np.mean(empty))
                    if k == "base":
                        base = np.array(empty)
                    else:
                        d = np.array(empty) - base
                        stats["difference"] = float(np.mean(d))
                        stats["median"] = float(np.median(d))
                        stats["wins"] = int((d > 1.0e-7).sum())
                        stats["loss"] = int((d < -1.0e-7).sum())
            scores[k] = stats
        out[lens] = scores
    return out


def collect(args):
    path = args.root / "native" / args.name / "scores"
    record = {}
    for p in PRIORS:
        items = [read(path / row["code"] / (p + ".json")) for row in read(args.dev / "plan.json")]
        assert all(len(row["metrics"]) == 25 for row in items) and len(items) == 24
        group = dict(
            all=combine(items),
            swap=combine([r for r in items if r["kind"] in KINDS[:2]]),
            tracked=combine([r for r in items if np.mean([f["iou"] for f in r["metrics"]]) >= 0.8]),
        )
        for k in KINDS:
            group[k] = combine([r for r in items if r["kind"] == k])
        group["clips"] = {v["code"]: combine([v]) for v in items}
        record[p] = group
        for t in ("all", "swap"):
            for lens in LENSES:
                print(p, t, lens, {k: round(v["clip_db"], 3) for k, v in group[t][lens].items()})
    dest = path / "summary.json"
    if dest.exists():
        assert record == read(dest)
    else:
        dump(dest, record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "dev"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--name", required=True)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--available", action="store_true")
    opts = cli.parse_args()
    with ProcessPoolExecutor(opts.workers) as pool:
        list(pool.map(process, [(opts, r, p) for r in read(opts.dev / "plan.json") for p in PRIORS]))
    if not opts.available:
        collect(opts)
