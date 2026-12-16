"""Paired reference errors, including changes relative to a blurred target.

Compute temporal error of the residual at each sensor pixel and along
ground-truth subject motion, so copying a sharp input cannot win by fiat.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from route3_ff_atb import put
from route3_ff_controlled import RADIUS
from route3_ff_expand import read

from route3_ff_motion.movie_inputs import KEYS, MOVIE, N
from src.ff_alpha import distance

ARMS = ("base", "projected", "weights", "rgb", "gated", "low")


def score(mode, code, *, study=None, additional=()):
    root = MOVIE / code
    report = root / mode if study is None else root / mode / study
    dest = report / "score-controls.json"
    if dest.exists():
        return read(dest)
    arms = ARMS + ("plain", "input") + (("atb",) if mode == "vda" else ()) + tuple(additional)
    desc = read(root / "scene.json")
    velocity = desc["velocity"]
    shift_matrix = np.array([[1.0, 0.0, velocity[0]], [0.0, 1.0, velocity[1]]], "f")
    last = None
    prev = None
    seq = []
    controls = []
    marker = np.load(root / "track.npz")["masks"]
    with np.load(root / "input/controls.npz") as q:
        radius = (q["q"].astype("f") / 255 - q["focus"][:, None, None]) * RADIUS
    for i in range(N):
        with np.load(root / mode / f"{i:03d}.npz") as f:
            values = {k: f[k] for k in ARMS}
        if mode == "vda":
            atb = cv2.imread(str(root / f"atb/{i + 1:05}.png"))[:, :, ::-1]
            values["atb"] = cv2.resize(atb, (1280, 720), interpolation=cv2.INTER_CUBIC)
        with np.load(root / f"frames/{i:03}.npz") as f:
            cut = f["subject"].astype("f")
            ids = f["ids"]
            ref = f["ref"]
            raw = f["raw"]
        values["plain"] = np.load(root / mode / "controls" / f"{i:03d}.npy")
        values["input"] = raw
        mask = cut > 0.5
        sd = distance(mask)
        pole = cv2.dilate((ids == 2).astype("uint8"), np.ones((19, 19), "uint8")) > 0
        edge = abs(sd) <= 4
        clear = ~pole & (cut < 0.01) & (abs(sd) > 24)
        controls.append(
            {
                "iou": float((mask & marker[i]).sum() / (mask | marker[i]).sum()),
                "target": desc["k"],
                "median_vda": float(np.median(-radius[i][clear])),
                "wrong_sign_vda": float(np.mean(radius[i][clear] > 0)),
            }
        )
        regions = {
            "full": np.ones_like(mask),
            "edge": edge,
            "mixed": (cut > 0.05) & (cut < 0.95),
            "interior": (sd >= 8) & (~pole),
            "outside": (sd >= -12) & (sd <= -2) & (~pole),
            "pole": pole,
            "far": clear,
        }
        this = {}
        for zone, select in regions.items():
            if select.any():
                this[zone] = [int(select.sum())]
        if i:
            around = edge | prev[0]
            moving = (
                (~pole)
                & edge
                & (
                    cv2.warpAffine(prev[1].astype("uint8"), shift_matrix, (1280, 720), flags=cv2.INTER_NEAREST)
                    > 0
                )
            )
            this["frame_change"] = [int(around.sum())]
            if moving.any():
                this["warped_change"] = [int(moving.sum())]
        errors = {}
        if study is not None:
            with np.load(report / f"{i:03d}.npz") as more:
                for key in additional:
                    if key in values:
                        raise ValueError(key)
                    values[key] = more[key]
        assert set(values) == set(arms)
        for k in arms:
            image = values[k]
            err = (image.astype("f") - ref) / 255.0
            errors[k] = err
            e2 = np.sum(err * err, axis=2)
            for zone, m in regions.items():
                if zone in this:
                    this[zone].append(float(e2[m].sum(dtype="float64")))
            if i:
                this["frame_change"].append(float(np.abs(err - last[k])[around].sum(dtype="float64")))
                if "warped_change" in this:
                    warp = cv2.warpAffine(last[k], shift_matrix, (1280, 720))
                    this["warped_change"].append(float(np.abs(err - warp)[moving].sum(dtype="float64")))
        prev = (edge, edge & (~pole))
        last = errors
        seq.append(this)
    zones = sorted({k for f in seq for k in f})
    out = {
        "code": code,
        "kind": desc["kind"],
        "k": desc["k"],
        "n": len(seq),
        "arms": arms,
        "regions": {z: np.sum([row[z] for row in seq if z in row], axis=0).tolist() for z in zones},
        "depth": {k: float(np.mean([v[k] for v in controls])) for k in controls[0]},
    }
    put(report / "errors-controls.json", seq)
    put(dest, out)
    return out


def summarize(entries):
    out = {}
    assert all(tuple(r["arms"]) == tuple(entries[0]["arms"]) for r in entries)
    for k in sorted({k for e in entries for k in e["regions"]}):
        raw = np.array([e["regions"][k] for e in entries if k in e["regions"]])
        if "change" in k:

            def transform(x):
                return x

            sign = -1
        else:

            def transform(x):
                return -10 * np.log10(x.clip(min=1.0e-15))

            sign = 1
        a = raw.sum(0)
        merged = transform(a[1:] / (3 * a[0]))
        results = transform(raw[:, 1:] / (3 * raw[:, :1]))
        diff = results - results[:, :1]
        out[k] = {
            "n": len(raw),
            "pixels": int(a[0]),
            "pooled": merged.tolist(),
            "mean": results.mean(0).tolist(),
            "median_delta": np.median(diff, axis=0).tolist(),
            "wins": (sign * diff > 1.0e-7).sum(0).tolist(),
            "losses": (sign * diff < -1.0e-7).sum(0).tolist(),
        }
    return out


def main(mode, study=None, additional=()):
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(3) as pool:
        data = list(pool.map(lambda k: score(mode, k, study=study, additional=additional), KEYS))
    groups = {"all": data, "track_ge_60": [r for r in data if r["depth"]["iou"] >= 0.6]}
    for kind in ("still", "motion", "pan", "occluder"):
        groups[kind] = [r for r in data if r["kind"] == kind]
    report = {k: summarize(rows) for k, rows in groups.items()}
    report["arms"] = data[0]["arms"]
    print(mode, report["arms"])
    for z, v in report["all"].items():
        print(z, np.round(v["pooled"], 5), "wins", v["wins"])
    for k in groups:
        print(k, "mean edge", np.round(report[k]["edge"]["mean"], 3))
    stem = mode if study is None else mode + "-" + study
    if study is not None:
        original = read(MOVIE / (mode + "-summary.json"))
        for zone in original["all"]:
            a = original["all"][zone]["pooled"]
            np.testing.assert_array_equal(report["all"][zone]["pooled"][: len(a)], a)
    put(MOVIE / (stem + "-summary.json"), report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["given", "vda"])
    p.add_argument("--study")
    p.add_argument("--additional", nargs="+", default=())
    args = p.parse_args()
    if bool(args.study) != bool(args.additional):
        p.error("Provide a study name and its additional methods")
    main(args.mode, args.study, args.additional)
