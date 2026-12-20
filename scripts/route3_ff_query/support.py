"""Offline support diagnostics only. Never feed these numbers to the model."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from route3_ff_optics.data import DATA, OUT, dump, split

from .inputs import DEST


def reference(name):
    path = OUT / "batch" / name
    alpha, z, b, edge = np.load(path / "labels.npy").astype("f").transpose(2, 0, 1)
    visible = (alpha > 0.98) & (b > 0) & (b < 0.97 * z) & (edge > 0)
    with np.load(DATA / "units/training" / name / "labels/f030-peeled-color.npz") as label:
        rgb = label["rgb_linear"].astype("f").clip(0, 1)[visible]
    t = np.where(rgb > 0.0031308, 1.055 * rgb ** (1 / 2.4) - 0.055, rgb * 12.92)
    return t, visible


def evaluate(name):
    t, ok = reference(name)
    bank = np.load(DEST / "source" / (name + ".npy"), mmap_mode="r")
    cells = bank[:, ok].transpose(1, 0, 2, 3)

    def minimum(elements):
        v = elements.reshape(len(t), int(np.prod(elements.shape[1:-1])), elements.shape[-1])
        diff = v[:, :, :3].astype("f") / 255 - t[:, None]
        return np.where(v[:, :, 5] > 0, (diff**2).mean(2), 1.0).min(1)

    path = OUT / "batch" / name
    direct = np.load(path / "x.npy", mmap_mode="r")[ok][:, 5:]
    wide = np.load(OUT / "context" / (name + ".npy"), mmap_mode="r")[ok]
    old = np.concatenate([direct, wide], 1).reshape(len(t), 8, 5)
    metrics = {"previous": minimum(np.concatenate([old, old[:, :, -1:]], 2))}
    metrics["short"] = minimum(cells[:, 2:4])
    metrics["long"] = minimum(cells[:, [0, 5]])
    for i, key in enumerate(["raw", "local", "parallax"]):
        metrics[key] = minimum(cells[:, :, i])
    metrics["all"] = minimum(cells)
    metrics["new_long4"] = minimum(cells[:, [0, 1, 4, 5]])
    # The trained reader takes two hypotheses per source and omits the raw warp.
    metrics["reader8"] = minimum(cells[:, [0, 1, 4, 5], 1:])
    metrics["reader8_near"] = minimum(cells[:, [1, 2, 3, 4], 1:])
    metrics["reader_old_union"] = np.minimum(metrics["reader8"], metrics["previous"])
    metrics["union"] = np.minimum(metrics["all"], metrics["previous"])
    return {
        "name": name,
        "n": int(ok.sum()),
        "results": {
            k: {
                "sse": float(v.sum(dtype="d")),
                "correct": [int((v < a * a).sum()) for a in [0.02, 0.05, 0.1]],
            }
            for k, v in metrics.items()
        },
    }


def check(names, dest=None):
    tick = time.monotonic()
    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(evaluate, names))
    out = {}
    n = sum(q["n"] for q in rows)
    for k in rows[0]["results"]:
        v = [r["results"][k] for r in rows]
        out[k] = {
            "ratio": (np.sum([r["correct"] for r in v], 0) / n).tolist(),
            "db": float(-10 * np.log10(sum(a["sse"] for a in v) / n)),
        }
        print(k, np.round(out[k]["ratio"], 4), round(out[k]["db"], 4))
    print(n, time.monotonic() - tick)
    if dest:
        dump(dest, {"n": n, "summary": out, "rows": rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["train", "hold", "quick"])
    p.add_argument("--tag", default="")
    opts = p.parse_args()
    a = opts.part
    train, dev = split()
    check({"train": train, "hold": dev, "quick": train[:30]}[a], DEST / (a + opts.tag + "-support.json"))
