"""Paired comparisons using total RGB SSE, never averages of frame PSNR."""

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
H2 = ROOT / "outputs/route3-v2data-h2-layered-2026-12-16"
FF = ROOT / "outputs/route3-feedforward-2026-12-16"
ZONES = ("near_in_focus", "far_recoverable", "boundary_2px", "full_image")
STOPS = (1.4, 2.0)


def read(path):
    return json.loads(path.read_text())


def save(path, data, small=False):
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if small and len(encoded) > 300000:
        raise ValueError(f"Summary is {len(encoded)} bytes")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(encoded)


def combine(rows):
    n = sum(r["pixels"] for r in rows)
    s = sum(r["sse"] for r in rows)
    if n == 0:
        raise ValueError("Empty evaluation region")
    return {"pixels": n, "sse": s, "psnr": -10 * math.log10(max(s / (3 * n), 1e-12))}


def add(table, name, scene, r):
    for area in ZONES:
        if area not in r["scores"]:
            continue
        cell = table[name, r["stop"], area]
        identity = (scene, r["key"])
        assert identity not in cell and r["scores"][area]["excluded_nonfinite_pixels"] == 0
        cell[identity] = r["scores"][area]


def paired(table, trial, baseline, stop, area, skip=()):
    fg = table[trial, stop, area]
    ref = table[baseline, stop, area]
    keys = sorted(k for k in fg if k[0] not in skip)
    assert keys and all(ref[k]["pixels"] == fg[k]["pixels"] for k in keys)
    scene_ids = sorted({k[0] for k in keys})
    pooled = [combine([v[k] for k in keys]) for v in (fg, ref)]
    by_scene = {}
    for s in scene_ids:
        ids = [k for k in keys if k[0] == s]
        a, b = [combine([v[k] for k in ids]) for v in (fg, ref)]
        by_scene[s] = {
            "psnr": a["psnr"],
            "baseline": b["psnr"],
            "delta": a["psnr"] - b["psnr"],
            "pixels": a["pixels"],
            "saved_sse": b["sse"] - a["sse"],
        }
    vals = [r["delta"] for r in by_scene.values()]
    hi = max(scene_ids, key=lambda s: abs(by_scene[s]["saved_sse"]))
    loss = min(scene_ids, key=lambda s: by_scene[s]["delta"])
    less = [k for k in keys if k[0] != hi]
    no_top = [combine([v[k] for k in less]) for v in (fg, ref)] if less else []
    return {
        "psnr": pooled[0]["psnr"],
        "baseline": pooled[1]["psnr"],
        "delta": pooled[0]["psnr"] - pooled[1]["psnr"],
        "pixels": pooled[0]["pixels"],
        "sse": pooled[0]["sse"],
        "scenes": len(vals),
        "cases": len(keys),
        "median": median(vals),
        "median_abs": median(map(abs, vals)),
        "win": sum(x > 1e-6 for x in vals),
        "loss": sum(x < -1e-6 for x in vals),
        "tie": sum(abs(x) <= 1e-6 for x in vals),
        "worst": loss,
        "worst_db": by_scene[loss]["delta"],
        "largest_abs_sse": hi,
        "excluding_largest": no_top[0]["psnr"] - no_top[1]["psnr"] if no_top else None,
        "by_scene": by_scene,
    }


def flatten(r):
    if isinstance(r, dict):
        return {k: flatten(v) for k, v in r.items() if k != "by_scene"}
    if isinstance(r, float):
        return round(r, 6)
    return r


def aggregate(table, comparisons):
    result = {}
    for trial, baseline in comparisons:
        rows = {}
        for n in STOPS:
            if not table.get((trial, n, ZONES[0])):
                continue
            for area in ZONES:
                rows[f"{n:g}/{area}"] = paired(table, trial, baseline, n, area)
        result[trial + " vs " + baseline] = rows
    return result


def initial():
    table = defaultdict(dict)
    for path in sorted((H2 / "scores").glob("*/*/*/A/report.json")):
        r = read(path)
        for row in r["scores"]:
            if row["mode"] == "P":
                add(table, r["arm"], r["name"].split("-")[1], row)
    for arm in ("E0", "E1"):
        assert len(table[arm, 1.4, "full_image"]) == 87
    return table


def pair_line(title, r):
    return (
        f"| {title} | {r['psnr']:.2f} | {r['delta']:+.2f} | {r['median']:+.2f} | "
        f"{r['win']}/{r['loss']}/{r['tie']} | dev{r['worst']} {r['worst_db']:+.2f} | "
        f"dev{r['largest_abs_sse']} 后 {r['excluding_largest']:+.2f} |"
    )


PAIR_COLUMNS = [
    "| 条件 | 合并 dB | 合并差 | 逐场中位差 | 胜/负/平 | 最差场景 | 去掉绝对 SSE 变化最大场景 |",
    "|---|---:|---:|---:|---:|---|---|",
]
