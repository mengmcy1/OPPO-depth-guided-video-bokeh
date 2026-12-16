"""Area-pooled and per-asset scores of controlled motion/occlusion renders."""

import argparse

import cv2
import numpy as np
from route3_ff_atb import put

from route3_ff_motion.data import DATA, read
from route3_ff_motion.scene import KINDS
from src.ff_alpha import distance
from src.ff_motion import byte, clean_plate, linear, screened, srgb


def evaluate(d, images):
    y = d["alpha"]
    band = abs(distance(y >= 0.5)) <= 4
    soft = (y > 0.05) & (y < 0.95)
    occ = cv2.dilate(d["pole"], np.ones((13, 13), "uint8")) > 0.05
    valid = np.zeros_like(band)
    valid[16:-16, 16:-16] = True
    areas = {
        "all": valid,
        "rim": band,
        "mixed": soft,
        "pole": occ,
        "exterior": (y < 0.05) & (~occ) & (abs(d["distance"]) <= 10),
        "interior": (y > 0.98) & (~occ) & (abs(d["distance"]) <= 10),
    }
    err = np.stack(
        [np.square((img.astype("f") - d["ref"].astype("f")) / 255.0).sum(2) for img in images.values()]
    )
    result = {}
    for a, m in areas.items():
        mask = m & valid
        result[a] = [int(mask.sum()), *err[:, mask].sum(1, dtype="float64").tolist()]
    return result


def reference_versions(d, plates):
    obs = d["raw"].astype("f") / 255
    base = srgb(d["base"])
    result = {"base": byte(base), "input": d["raw"]}
    for name in ["jump", "source", "excess"]:
        result[name] = byte(screened(obs, base, d["distance"], mode=name))
    if plates:
        for code, a in [("model", d["model"]), ("oracle", d["alpha"])]:
            for disk in [False, True] if code == "model" else [True]:
                key = code + ("_disk" if disk else "_rear")
                result[key] = byte(
                    srgb(
                        clean_plate(linear(obs), a, d["distance"], d["free"], d["base"], d["rear"], plate=disk)
                    )
                )
    return result


def summarize(rows, names):
    def group(sample):
        result = {}
        for zone in rows[0]["scores"]:
            data = np.array([r["scores"][zone] for r in sample])
            data = data[data[:, 0] > 0]
            if len(data) == 0:
                continue
            n, *sums = data.sum(0)
            v = 10 * np.log10(3 * n / np.maximum(sums, 1.0e-15))
            single = 10 * np.log10(3 * data[:, 0, None] / np.maximum(data[:, 1:], 1.0e-15))
            paired = single - single[:, :1]
            result[zone] = {
                "n": int(n),
                "cases": len(data),
                "pooled": v.tolist(),
                "paired_median": np.median(paired, axis=0).tolist(),
                "wins": (paired > 1.0e-7).sum(0).tolist(),
                "losses": (paired < -1.0e-7).sum(0).tolist(),
            }
        return result

    output = {"methods": names, "all": group(rows)}
    for k in KINDS:
        output[k] = group([r for r in rows if r["kind"] == k])
    output["without_pole"] = group([r for r in rows if r["kind"] != "occluder"])
    output["well_tracked"] = group([r for r in rows if r["iou"] >= 0.6])
    print("methods", names)
    for k, v in output.items():
        if k != "methods":
            print(k, "rim", np.round(v["rim"]["pooled"], 3), "all", np.round(v["all"]["pooled"], 3))
    return output


def run(label, plates):
    cv2.setNumThreads(1)
    rows = []
    for i, (info, d) in enumerate(read("dev")):
        pred = reference_versions(d, plates)
        for k in label:
            x = np.load(DATA / k / f"{i:04d}.npy")
            assert x.shape == d["ref"].shape and x.dtype == np.uint8
            pred[k] = x
        rows.append(dict(info, scores=evaluate(d, pred)))
        if i % 100 == 0:
            print(i, flush=True)
    summaries = summarize(rows, list(pred))
    stem = "-".join(label) if label else ("plates" if plates else "baseline")
    put(DATA / (stem + "-detail.json"), rows)
    put(DATA / (stem + "-summary.json"), summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels", nargs="*")
    p.add_argument("--plates", action="store_true")
    arg = p.parse_args()
    run(arg.labels, arg.plates)
