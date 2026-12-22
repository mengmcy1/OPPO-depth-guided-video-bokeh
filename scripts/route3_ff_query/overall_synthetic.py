"""Exact rescoring from complete 25-frame sums and matched condition files.

This script reads no model inputs for prediction. Means use clips as the
sampling unit. Spatial masks use pooled errors. Preserve the archived frames,
including outliers and all failures of earlier validation candidates.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.ff_video_io import dump

from .motion_variants import PRIORS
from .stats import compare_sse, db, paired, read

SPATIAL = ("full", "boundary", "core", "background", "noncut_boundary", "visible")
CLIP = ("PSNR", "SSIM", "LPIPS", "FD", "RM")
BASELINE = {"query": "on", "no_query": "off", "cover": "motion_gs", "ATB": "ATB"}
ARMS = (*BASELINE, "previous", "step")


def numbers(metric, weight):
    assert len(metric["frame_mse"]) == 25 and len(metric["pair_fd"]) == len(metric["pair_rm"]) == 24
    spatial = metric["sse"]
    scores = metric["mean"]
    n, sse = spatial["full"]
    assert n == 25 * 1024 * 576
    np.testing.assert_allclose(db(n, sse), scores["PSNR"], atol=3.0e-5)
    np.testing.assert_allclose(
        [np.mean(metric["pair_rm"]), np.mean(metric["pair_fd"])], [scores["RM"], scores["FD"]], atol=2.0e-6
    )
    mass, se, time_mass, te = np.sum(weight, 0)
    sums = {k: spatial[k] for k in SPATIAL if k != "visible"}
    sums["visible"] = [mass, se]
    return dict(
        **scores,
        **{k: db(*sums[k]) for k in SPATIAL},
        visible_RM=te / time_mass,
        support=sums,
        temporal=[time_mass, te],
    )


def clip_row(args, p, code):
    root = args.data / "more" / code
    ctrl = read(root / f"cluster-{p}.json")
    ref = read(root / f"ATB-cluster-{p}.json")
    if ctrl["focus"] != ref["focus"] or (ref["k"], ref["w"], ref["overlap"], ref["decode"]) != (16, 4, 2, 2):
        raise ValueError("ATB controls changed")
    with np.load(root / f"camera-cluster-{p}.npz") as z:
        np.testing.assert_array_equal(z["focus"], ref["focus"])
    raw = read(args.archive / f"sequence-scores/{code}/{p}.json")
    exposure = read(args.archive / f"sequence-exposure/{code}.json")
    prev = read(args.previous / f"sequence-scores/{code}.json")
    recent = read(args.visibility / f"step-final-scores/{code}.json")["fixed"]
    assert raw["code"] == exposure["code"] == prev["code"] == recent["code"] == code
    assert raw["prior"] == p and exposure["rays"] == 256 and len(exposure["frames"]) == 25
    assert recent["kind"] == prev["kind"] == exposure["kind"]
    assert prev[p]["before"] == raw["values"]["motion_gs"]
    assert recent[p]["before"] == prev[p]["after"]
    assert read(args.visibility / f"step-final/{code}/ready.json")["at_step"]
    result = {}
    for name, k in BASELINE.items():
        weight = [v[p]["scores"][k] for v in exposure["frames"]]
        result[name] = numbers(raw["values"][k], weight)
    for label, k in [("previous", "before"), ("step", "after")]:
        weight = [t[k] for t in recent[p]["weights"]]
        result[label] = numbers(recent[p][k], weight)
    for name, v in result.items():
        for k in SPATIAL:
            np.testing.assert_allclose(
                v["support"][k][0], result["step"]["support"][k][0], rtol=2.0e-6, atol=0.0001
            )
    return dict(code=code, kind=recent["kind"], scores=result, active=recent[p]["changed_frames"])


def combine(rows, k):
    items = [r["scores"][k] for r in rows]
    out = {m: np.mean([a[m] for a in items]) for m in CLIP}
    for m in SPATIAL:
        out[m] = db(*np.sum([a["support"][m] for a in items], 0))
    tw, te = np.sum([a["temporal"] for a in items], 0)
    out["visible_RM"] = te / tw
    return out


def pair_stats(a, b):
    result = {}
    for k in CLIP:
        d = paired([v[k] for v in a], [v[k] for v in b], tol=1.0e-7, bootstrap=True)
        result[k] = d
    for k in SPATIAL:
        result[k] = compare_sse(
            np.array([v["support"][k] for v in a]), np.array([v["support"][k] for v in b])
        )
    return result


def decompose(rows):
    out = {}
    for k in ("front", "middle", "pan", "translation", "all_extra", "without_extra"):
        keys = {"all_extra": ("front", "middle"), "without_extra": ("pan", "translation")}.get(k, (k,))
        group = [r for r in rows if r["kind"] in keys]

        def total(part, region):
            return np.sum([r["scores"]["step"]["support"][region] for r in part], 0)

        visible = total(group, "visible")
        row = dict(
            n=len(group),
            visible_fraction=(visible / total(rows, "visible")).tolist(),
            full_fraction=(total(group, "full") / total(rows, "full")).tolist(),
            active=sum(int(z["active"] > 0) for z in group),
        )
        for arm in ("ATB", "previous", "step"):
            row[arm] = combine(group, arm)
        out[k] = row
    return out


def rod_audit(args, p, rows):
    # Audit only; these are the stored MotionCover activations before any
    # fallback, not the cumulative opacity of all subsequent scene layers.
    plan = read(args.plan)
    tests = []
    y, x = np.ogrid[:576, :1024]
    for cfg, row in zip(plan, rows, strict=True):
        if cfg["code"] != row["code"]:
            raise ValueError("Unexpected plan order")
        if cfg["kind"] != "front":
            continue
        code = cfg["code"]
        assert cfg["depth_extra"] == 1.75
        weights = read(args.visibility / f"step-final-scores/{code}.json")["fixed"][p]["weights"]
        for j in range(25):
            px = (x + 0.5) / 0.8 - 0.5 - cfg["extra_x"] - cfg["extra_velocity"][0] * (j - 12)
            py = (y + 0.5) / 0.8 - 0.5 - 360.0 - cfg["extra_velocity"][1] * (j - 12)
            distance = px + cfg["extra_slope"] * py
            with np.load(args.archive / f"sequence/{code}/{p}-{j + 1:02}.npz") as f:
                alpha = f["motion_gs_alpha"]
            core = [
                float(alpha[abs(distance - v) < cfg["extra_width"] * 0.29].mean() / 255.0)
                for v in (0.0, 127.0)
            ]
            tests.append(
                dict(code=code, j=j + 1, core=core, mass=weights[j]["after"][0], sse=weights[j]["after"][1])
            )
    return tests


def run(args):
    cv2.setNumThreads(1)
    box = {}
    samples = {}
    for p in PRIORS:
        rows = [clip_row(args, p, f"take-{i:02}") for i in range(48)]
        samples[p] = rows
        main = {arm: combine(rows, arm) for arm in ARMS}
        fixed = read(args.visibility / "step-final-scores/summary.json")["fixed"][p]["all"]["after"]
        for k in (*CLIP, "visible"):
            np.testing.assert_allclose(main["step"][k], fixed[k], atol=1.0e-9)
        for k in ("boundary", "full", "core"):
            np.testing.assert_allclose(main["step"][k], fixed["pooled_" + k], atol=1.0e-9)
        delta = {
            a: pair_stats([r["scores"]["step"] for r in rows], [r["scores"][a] for r in rows])
            for a in ("ATB", "previous", "query")
        }
        total = np.array([r["scores"]["step"]["support"]["visible"] for r in rows])
        contribution = [
            dict(clip=r["code"], kind=r["kind"], weight=v[0], error=v[1])
            for r, v in zip(rows, total / total.sum(0), strict=True)
        ]
        rods = rod_audit(args, p, rows)
        dump(args.out / f"{p}-rods.json", rods)
        missed = [v for v in rods if min(v["core"]) < 0.25]
        mass, error = np.array([[q["mass"], q["sse"]] for q in rods]).sum(0)
        box[p] = dict(
            scores=main,
            vs=delta,
            groups=decompose(rows),
            loss=sorted(contribution, key=lambda r: -r["error"])[:8],
            rod_summary=dict(
                n=len(rods),
                low=len(missed),
                visible_mass_share=sum(t["mass"] for t in missed) / mass,
                visible_sse_share=sum(t["sse"] for t in missed) / error,
            ),
            drop18=decompose([r for r in rows if r["code"] != "take-18"])["all_extra"],
        )
        print(p, main["step"], box[p]["rod_summary"], flush=True)
    box["dpL_minus_vda"] = pair_stats(
        [r["scores"]["step"] for r in samples["dpL"]], [r["scores"]["step"] for r in samples["vda"]]
    )
    dump(args.out / "synthetic-clips.json", samples)
    dump(args.out / "synthetic.json", box)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("visibility", "archive", "previous", "out", "data", "plan"):
        cli.add_argument("--" + name, type=Path, required=True)
    run(cli.parse_args())
