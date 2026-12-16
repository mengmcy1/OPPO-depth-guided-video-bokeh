"""Fixed six pre-encode local comparisons: coverage vs. compositing."""

import cv2
import numpy as np
from route3_ff_atb import put
from route3_ff_edge_report import EDGE, SCENES, WINDOWS, measure
from route3_ff_expand import RUN as PREV
from route3_ff_visuals import grid

from route3_ff_motion.cache import RUN, direct, load
from src.ff_alpha import covered_layer
from src.ff_motion import byte, clean_plate, linear, screened, srgb


def cut(d, box, pad):
    y, x, h, w = box
    sy, sx = max(y - pad, 0), max(x - pad, 0)
    small = {k: v[sy : y + h + pad, sx : x + w + pad].copy() for k, v in d.items()}
    return small, np.s_[y - sy : y + h - sy, x - sx : x + w - sx]


def estimate(d):
    raw = d["raw"].astype("f") / 255
    base = srgb(d["base"])
    rgb = linear(raw)
    dist = d["distance"]
    radius = d["radius"]
    mask = dist > 0
    result = {"base": byte(base)}
    # Identical broad replacement with only the alpha estimate changed.
    for name, alpha in [("mask", mask.astype("f")), ("ours", d["model"]), ("ext", d["external"])]:
        mat = covered_layer(rgb, mask, alpha, None, radius)
        result[name] = byte(srgb(direct(d["plain"], d["rear"], mat)))
        for use_disk in (False, True):
            key = ("plate_" if use_disk else "gs_") + name
            result[key] = byte(
                srgb(clean_plate(rgb, alpha, dist, d["free"], d["base"], d["rear"], plate=use_disk))
            )
    for mode in ("jump", "source", "excess"):
        result[mode] = byte(screened(raw, base, dist, mode=mode))
    return result


def lum(rgb):
    return cv2.cvtColor(rgb.astype("f"), cv2.COLOR_RGB2GRAY)


def extra(rgb, raw, d):
    g = lum(rgb)
    ref = lum(raw)
    v = []
    for axis in (0, 1):
        u = np.diff(ref, axis=axis)
        y = np.diff(g, axis=axis)
        crossing = np.diff((d > 0).astype("i"), axis=axis) != 0
        v.extend(np.maximum(abs(y) - abs(u), 0)[crossing])
    band = (d >= -10) & (d <= -3)

    def hp(x):
        return abs(x - cv2.blur(x, (3, 3)))

    return {
        "jump": float(np.mean(v)),
        "jump_p95": float(np.percentile(v, 95)),
        "outer_detail": float(hp(g)[band].mean() / max(0.02, hp(ref)[band].mean())),
    }


def region(code, j):
    data = dict(np.load(EDGE / code / f"{j:02d}.npz"))
    for k in list(data):
        if k not in ("raw", "hq", "atb", "distance", "box"):
            del data[k]
    data["previous"] = np.load(PREV / "edges/narrow" / f"{code}-{j:02d}.npz")["network"]
    return data


def probe():
    folder = RUN / "probe"
    folder.mkdir()
    cv2.setNumThreads(1)
    outputs = {}
    for code, idx, n, label, _ in SCENES:
        a, b, _ = WINDOWS[code][idx]
        key = code + str(n)
        prev = None
        rows = []
        for j in range(a, b + 1):
            d = region(code, j)
            local, sl = cut(load(code, j, True), d["box"], 40)
            pred = {k: v[sl] for k, v in estimate(local).items()}
            diff = abs(pred.pop("base").astype("f") - d["hq"])
            assert diff.max() <= 1
            d.update(pred)
            np.savez(folder / f"{code}-{j:02d}.npz", **pred)
            out, prev = measure(d, code, j, prev, extra_methods=["previous", *pred])
            for k, v in out.items():
                v.update(extra(d[k], d["raw"], d["distance"]))
            rows.append(out)
            if j == n:
                for part, (m, names) in enumerate(
                    [
                        (
                            ["raw", "atb", "hq", "previous", "mask", "ours", "ext"],
                            ["原片", "ATB", "A", "B", "硬掩码", "旧估计", "外部估计"],
                        ),
                        (
                            ["raw", "hq", "plate_mask", "gs_ours", "plate_ours", "gs_ext", "plate_ext"],
                            [
                                "原片",
                                "A",
                                "二值与推断后景",
                                "旧估计 + GS",
                                "旧估计 + 圆盘",
                                "外部估计 + GS",
                                "外部估计 + 圆盘",
                            ],
                        ),
                        (
                            ["raw", "atb", "hq", "jump", "source", "excess"],
                            ["原片", "ATB", "A", "仅跨边", "原梯度", "抑制新增梯度"],
                        ),
                    ]
                ):
                    grid(label + "   /   第 " + str(j) + " 帧", names, [[d[k] for k in m]], 265).save(
                        folder / f"{key}-{part}.png"
                    )
        avg = {
            k: {field: float(np.mean([r[k][field] for r in rows if field in r[k]])) for field in rows[-1][k]}
            for k in rows[-1]
        }
        outputs[key] = avg
        for metric in ("jump", "outer_detail", "temporal"):
            print(key, metric, " ".join(f"{k}={v[metric]:.2f}" for k, v in avg.items()), flush=True)
    put(folder / "summary.json", outputs)


if __name__ == "__main__":
    probe()
