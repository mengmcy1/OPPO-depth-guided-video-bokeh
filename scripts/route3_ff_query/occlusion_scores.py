"""Summaries and attribution for the fixed Query on/off experiment."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from route3_ff_optics.data import dump, split

from .inputs import DEST
from .occlusion import ROOT, measurements, overview, regions
from .stats import compare_sse, db, read
from .tables import numeric, write_csv

BASE = ROOT / "B"
VIDEO = ROOT / "motion"
LABELS = ("near", "far")


def archive(file, contents):
    if file.exists():
        if read(file) != contents:
            raise ValueError(f"Changed scores: {file}")
    else:
        dump(file, contents)


def export(name, rows):
    fields = []
    for (tag, subject, control, time_id), data in rows.items():
        for method, metrics in data.items():
            for region, (mass, err, structure, saved, added, absolute) in metrics.items():
                if mass:
                    fields.append(
                        [
                            tag,
                            subject,
                            control,
                            time_id,
                            method,
                            region,
                            mass,
                            err,
                            numeric(db(mass, err)),
                            numeric(structure / mass),
                            numeric(255 * absolute / mass),
                            saved,
                            added,
                        ]
                    )
    write_csv(
        name + ".csv",
        [
            "场景类型",
            "场景",
            "种子或先验",
            "焦点或帧",
            "开关",
            "评分区域",
            "有效像素权重",
            "SSE",
            "PSNR",
            "SSIM",
            "MAE_8bit",
            "较关掉减少SSE",
            "较关掉新增SSE",
        ],
        fields,
    )


def compare_images(rows, controls):
    summary = overview(rows)
    changes = {}
    for ctrl in controls:
        table = {}
        for region in summary["on"]:
            a, b = [np.array([r[k][region][:2] for r in rows]) for k in ("on", ctrl)]
            if np.any(a[:, 0]):
                table[region] = compare_sse(a, b)
        changes[ctrl] = table
    return {"scores": summary, "on_minus": changes}


def run_b():
    cases = [read(BASE / name / "scores.json") for name in split()[1]]
    stats = {}
    items = {}
    contrib = []
    for focus in LABELS:
        bucket = [row["scores"][focus] for row in cases]
        stats[focus] = {"counts": np.sum([r["hist"] for r in bucket], 0, dtype="i8").tolist()}
        for seed in ("1217", "17"):
            block = [r["seeds"][seed] for r in bucket]
            entry = compare_images([r["images"] for r in block], ("mute", "local", "shuffle", "push"))
            for c, v in zip(cases, block, strict=True):
                items[c["category"], c["name"], seed, focus] = v["images"]
                for k, samples in v["decomposition"].items():
                    for scope, u in samples.items():
                        contrib.append(
                            [
                                c["name"],
                                seed,
                                focus,
                                k,
                                scope,
                                u["before"],
                                u["after"],
                                u["recover"],
                                u["foreground"],
                                u["rest"],
                            ]
                        )
            totals = {}
            for k, scopes in block[0]["decomposition"].items():
                totals[k] = {}
                for scope, fields in scopes.items():
                    z = {field: sum(r["decomposition"][k][scope][field] for r in block) for field in fields}
                    np.testing.assert_allclose(
                        z["before"] - z["after"],
                        z["recover"] + z["foreground"] + z["rest"],
                        rtol=1e-7,
                        atol=1.0e-6,
                    )
                    totals[k][scope] = z
            ray_table = {}
            for arm in block[0]["ray"]:
                metrics = {}
                for mask in block[0]["ray"][arm]:
                    a = np.stack([v["ray"][arm][mask] for v in block])
                    b = np.stack([v["ray"]["off"][mask] for v in block])
                    count, error, alpha = a.sum(0)
                    metrics[mask] = {
                        "n": int(count),
                        "sse": error,
                        "psnr": db(count, error),
                        "transmission" if mask in ("blocked", "foreground_ob") else "front_mass": alpha
                        / count
                        if count
                        else None,
                        "gain": compare_sse(a[:, :2], b[:, :2]),
                    }
                ray_table[arm] = metrics
            entry.update(ray=ray_table, allocation=totals)
            stats[focus][seed] = entry
    export("occlusion-B", items)
    write_csv(
        "occlusion-rays.csv",
        [
            "场景",
            "种子",
            "焦点",
            "对照",
            "评分范围",
            "对照SSE",
            "Query SSE",
            "可恢复光线收益",
            "前景光线收益",
            "其余光线收益",
        ],
        contrib,
    )
    archive(DEST / "statistics/occlusion-B.json", stats)
    for label in LABELS:
        for seed in ("1217", "17"):
            result = stats[label][seed]
            print(
                label,
                seed,
                *[
                    f"{k} {v['gain']['pooled']:+.3f}"
                    for k, v in result["scores"]["on"].items()
                    if v.get("gain")
                ],
                flush=True,
            )


def video_item(code):
    from .more_inputs import MORE
    from .occlusion_motion import PRIORS, TIMES

    path = VIDEO / code
    out = path / "scores.json"
    if out.exists():
        return read(out)
    root = MORE / code
    row = read(path / "conditions.json")
    target = np.load(root / "target.npy", mmap_mode="r")
    with np.load(path / "exposure.npz") as f:
        whole, seen, edge = f["whole"], f["seen"], f["ob"]
    data = {}
    for prior in PRIORS:
        frames = {}
        off = np.load(path / f"off-{prior}.npy", mmap_mode="r")
        on = np.load(root / f"cluster-{prior}-query.npy", mmap_mode="r")
        atb = np.load(root / f"ATB-cluster-{prior}.npy", mmap_mode="r")
        for k, j in enumerate(TIMES):
            frames[str(j + 1)] = measurements(
                target[j].astype("f") / 255,
                {
                    "off": off[k].astype("f") / 255,
                    "on": on[j].astype("f") / 255,
                    "ATB": atb[j].astype("f") / 255,
                },
                regions(
                    seen[k],
                    np.ones_like(edge[k], bool),
                    edge[k] > 0,
                    {
                        "ob": edge[k],
                        "hidden": whole[k],
                        "unobserved": np.maximum(whole[k] - seen[k], 0),
                        "above_1_of_16": seen[k] >= 1 / 16,
                    },
                ),
            )
        data[prior] = frames
    output = {"name": code, "kind": row["kind"], "measures": data}
    archive(out, output)
    return output


def merge_frames(frames):
    items = list(frames)
    return {
        arm: {area: np.sum([v[arm][area] for v in items], 0).tolist() for area in values}
        for arm, values in items[0].items()
    }


def run_motion(workers):
    from .more_inputs import codes

    start = time.monotonic()
    rows = []
    with ThreadPoolExecutor(workers) as pool:
        for i, r in enumerate(pool.map(video_item, codes()), 1):
            if i % 4 == 0:
                print("SCORE", i, round(time.monotonic() - start, 2), flush=True)
            rows.append(r)
    items = {}
    out = {}
    for prior in ("vda", "dpL"):
        block = [r["measures"][prior] for r in rows]
        for r in rows:
            for frame, item in r["measures"][prior].items():
                items[r["kind"], r["name"], prior, frame] = item
        d = {"overall": compare_images([merge_frames(v.values()) for v in block], ("ATB",))}
        for frame in block[0]:
            d[frame] = compare_images([v[frame] for v in block], ("ATB",))
        out[prior] = d
        print(
            prior,
            *[
                f"{k} {v['gain']['pooled']:+.3f}"
                for k, v in d["overall"]["scores"]["on"].items()
                if v.get("gain")
            ],
            flush=True,
        )
    export("occlusion-motion", items)
    archive(DEST / "statistics/occlusion-motion.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["B", "motion"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.part == "B":
        run_b()
    else:
        run_motion(args.workers)
