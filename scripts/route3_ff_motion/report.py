"""Build the small, aggregate-only experimental record from the saved studies."""

import argparse
import json
from pathlib import Path

import numpy as np
from route3_ff_atb import ROOT

from route3_ff_motion.metrics import METHODS, MODES, RUN, summarize

RECORD = ROOT / "03_实验记录/records" / (RUN.name + ".json")
STAGES = ["track", "vda", "da3", "geometry", "atb"]


def read(name):
    return json.loads((RUN / name).read_text())


def tidy(x):
    if isinstance(x, dict):
        return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tidy(a) for a in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 8)
    if isinstance(x, np.integer):
        return int(x)
    return x


def tables(native576=False):
    data = {}
    modes = ("flat", "tilt-vda") if native576 else MODES
    for split in modes:
        folder = RUN / "metrics" / (split + ("-576" if native576 else ""))
        data[split] = [json.loads(f.read_text()) for f in sorted(folder.glob("*-??.json"))]
        if native576:
            # ATB and references are bit-for-bit the original files in both tables.
            for r in data[split]:
                prev = read(f"metrics/{split}/{r['code']}.json")
                assert prev["code"] == r["code"]
                assert prev["edge"]["boundary"][:2] == r["edge"]["boundary"][:2]
                for k, v in prev["mean"]["ATB"].items():
                    assert abs(v - r["mean"]["ATB"][k]) < 1.0e-4, (k, v, r["mean"]["ATB"][k])
        assert len(data[split]) == (16 if split == "flat" else 11)
    data["predicted"] = data["flat"] + data["tilt-vda"]
    groups = {}
    for key, rows in data.items():
        results = summarize(rows)
        results.pop("ious")
        if key != "predicted" and not native576:
            results["per_scene"] = {r["code"]: {"IoU": r["iou"], "metrics": r["mean"]} for r in rows}
        groups[key] = results
    # The two studies have different reference geometries. Preserve separate
    # summaries above. Pool only one predicted-control row for each clip.
    deltas = {}
    for other in ("A", "R2J", "ATB"):
        rows = data["predicted"]
        vals = np.array([r["mean"]["R3"]["PSNR"] - r["mean"][other]["PSNR"] for r in rows])
        samples = np.random.default_rng(171226).choice(vals, (10000, len(vals)), replace=True)
        deltas[other] = {
            "mean": float(vals.mean()),
            "median": float(np.median(vals)),
            "wins": int((vals > 1.0e-7).sum()),
            "losses": int((vals < -1.0e-7).sum()),
            "descriptive_p025_p975": np.percentile(samples.mean(1), [2.5, 97.5]).tolist(),
        }
    groups["paired_PSNR_R3_minus_other"] = deltas
    if native576:
        groups["timing_matched"] = (
            "Direct 576p rasterization for A and R3 with GPU controls and active-plate culling. Same 720p source, tracks, q, focus, reference, score masks and ATB as common576. Unquantized intermediate operations. Benchmark timing taken on separate swan video."
        )
        groups["aperture_closed_max"] = max(
            max(x.values()) for tag in ("tilt576", "flat576") for x in read(tag + "-arms.json")["zero"].values()
        )
    return groups


def real():
    methods = {
        "base": "A",
        "atb": "ATB",
        "low": "R1",
        "joint": "R2J",
        "adaptive": "R3",
        "offset": "off_focus_unconditional",
        "projected": "gradient",
        "weights": "learned_mixture",
        "rgb": "learned_rgb",
        "gated": "restrict_all",
        "shutter": "R2",
        "planar": "plane_only",
        "occupancy": "coverage_only",
        "moving": "motion_only",
        "smooth": "texture_only",
        "ridge": "ridge",
        "conflict": "depth_conflict",
    }
    result = {}
    interest = (
        "vepi",
        "temporal",
        "p95",
        "edge_excess",
        "jump",
        "jump_p95",
        "outer_detail",
        "echo",
        "subject",
        "far",
    )
    for group, post in [("old", ""), ("extra", "-extra")]:
        dirs = [
            "compare" + post,
            "compare-plate" + post,
            "compare-joint-" + group,
            "compare-conflict-" + group,
            "compare-ridge-" + group,
        ]
        clips = {}
        for folder in dirs:
            values = read(folder + "/summary.json")
            for code, item in values["clips"].items():
                clip = clips.setdefault(code, {"n": item["n"], "iou": item["iou"], "methods": {}})
                assert item["n"] == clip["n"] and abs(item["iou"] - clip["iou"]) < 1.0e-6
                for key, v in item["metrics"].items():
                    obs = {k: v[k] for k in interest}
                    if methods[key] in clip["methods"]:
                        np.testing.assert_allclose(
                            list(clip["methods"][methods[key]].values()), list(obs.values())
                        )
                    clip["methods"][methods[key]] = obs
        info = {
            k: {
                metric: float(np.mean([s["methods"][k][metric] for s in clips.values()])) for metric in interest
            }
            for k in methods.values()
        }
        smaller = [s["methods"]["R3"]["temporal"] < s["methods"]["A"]["temporal"] for s in clips.values()]
        for s in clips.values():
            s["methods"] = {k: s["methods"][k] for k in METHODS}
        result[group] = {
            "mean": info,
            "per_clip": clips,
            "n": sum(v["n"] for v in clips.values()),
            "temporal_lower_vs_A": int(sum(smaller)),
        }
    return result


def training():
    t = {}
    for key, folder in [("mixture", "weights"), ("direct", "rgb"), ("plate", "plates/fit")]:
        z = read("shutter/" + folder + "/fit.json")
        t[key] = {k: v for k, v in z.items() if k != "history"}
    for key in ("train", "dev"):
        t[key] = read("shutter/" + key + "/stats.json")
        counts = read("shutter/plates/" + key + "/info.json")
        t[key]["matched"] = counts["checked"]
        t[key]["additional"] = counts["extra"]
    t["plate_accuracy"] = read("shutter/plates/coverage.json")
    return t


def optical():
    t = {}
    for label in [
        "plates",
        "weights-rgb-gated-low",
        "low-occupancy-planar-shutter",
        "low-shutter-joint-offset",
    ]:
        z = read("shutter/" + label + "-summary.json")
        for i, name in enumerate(z["methods"]):
            scores = {
                g: {k: float(data[k]["pooled"][i]) for k in ("all", "rim", "mixed") if k in data}
                for g, data in z.items()
                if g != "methods"
            }
            if name in t:
                assert t[name] == scores
            t[name] = scores
    return t


def movie():
    table = {}
    for name in [
        "vda",
        "given",
        "vda-plate",
        "given-plate",
        "vda-joint",
        "vda-evidence",
        "vda-conflict",
        "vda-ridge",
    ]:
        d = read("movies/" + name + "-summary.json")
        table[name] = {"order": d["arms"], "pooled": {k: x["pooled"] for k, x in d["all"].items()}}
    return table


def cost():
    runs = {}
    for t in ["cost", "costgpu", "costband"]:
        runs[t] = {}
        for q in sorted((RUN / t).glob("*/summary.json")):
            rec = json.loads(q.read_text())
            if t == "costband":
                a = np.load(q.parent / "frames.npy", mmap_mode="r")
                b = np.load(RUN / "costgpu" / q.parent.name / "frames.npy", mmap_mode="r")
                rec["different_channels_vs_gpu"] = int(np.count_nonzero(a != b))
            runs[t][q.parent.name] = rec
    cases = read("prune-check.json")
    runs["spot"] = {
        k: {"n": len(cases), "max": int(max(v[k][1] for v in cases)), "over_one": sum(v[k][2] for v in cases)}
        for k in ("gpuadaptive", "pruneadaptive", "gpubase")
    }
    hist = RUN.parent / "route3-ff-alpha-2026-12-16/cost"
    runs["earlier_stages"] = {k: json.loads((hist / (k + ".json")).read_text()) for k in STAGES}
    runs["apertures"] = {
        k: read(k + "/run.json")
        for k in ("dance-fixed", "dance-fixed-2", "dance-fixed-inf", "dance-pruned", "horse", "horse-closed")
    }
    runs["replay"] = read("cli-compare.json")
    runs["same_cache"] = read("cli-reproduction.json")
    runs["seeded_repeats"] = [read(f"repeat-{i}/run.json") for i in [1, 2]]
    runs["repeat_check"] = read("repeat-summary.json")
    # Compare across processes AND across two timings. The individual timing
    # drivers already verify decoded resolution and same-tag equality.
    runs["end_to_end"] = {}
    for tag, order in [("e2e", ["R3", "ATB", "A"]), ("e2e2", ["ATB", "R3", "A"])]:
        runs["end_to_end"][tag] = {}
        for v in order:
            path = f"{tag}/{v}"
            rec = read(path + "/stats.json")
            assert rec["n"] == 25 and rec["version"] == v
            for item in ["input/controls.npz", "track.npz"]:
                with np.load(RUN / "e2e/A" / item) as ref, np.load(RUN / path / item) as current:
                    assert sorted(ref.files) == sorted(current.files)
                    for k in ref.files:
                        np.testing.assert_array_equal(ref[k], current[k])
            runs["end_to_end"][tag][v] = rec
    runs["end_to_end_scope"] = (
        "Two serial trials on one RTX 5090. Same first 25 swan RGB frames (decoded 720p PNGs), "
        "point (0.40,0.66), independent full front ends, fresh subprocess and model load at every step, "
        "through encoded 576p H.264. No installation, kernel compilation, output validation or video decode. "
        "All masks, disparity arrays and focus equal across all six trials. Peak used sampled via nvidia-smi "
        "at ~0.12 s intervals plus query latency. Per-stage reserved GiB comes from PyTorch. "
        "A and R3 with accelerated lens controls and K96, R3 with pruning. ATB W4/D2, K16."
    )
    return runs


def ablations():
    ext = read("probe/summary.json")
    holdout = {}
    for name in ("subject", "whole"):
        info = read(name + "/summary.json")
        holdout[name] = {
            "n": len(info),
            "changed": {k: v for k, v in info.items() if v["initial"] != v["chosen"]},
        }
    holdout["rabbit"] = read("whole/rabbit.json")
    holdout["real"] = read("whole/real.json")
    return {
        "initial_experiments": {
            k: {
                arm: {m: v[arm][m] for m in ("temporal", "jump", "interior_hp_error")}
                for arm in ("hq", "ours", "ext", "plate_ext", "excess")
            }
            for k, v in ext.items()
        },
        "prompt_selection": holdout,
        "windows": read("window-scores.json"),
        "flow": read("metrics/flow-issues.json"),
        "static_pixels": read("metrics/static-check.json"),
    }


def rear_control():
    from route3_ff_motion.metrics import REAR_METHODS

    rows = []
    for k in ["flat-rear", "tilt-vda-rear"]:
        rows.extend(json.loads(p.read_text()) for p in sorted((RUN / "metrics" / k).glob("*-??.json")))
    assert len(rows) == 27
    combined = summarize(rows, methods=REAR_METHODS)
    combined.pop("ious")
    return {
        "config": "Further hidden surface diagnostic, not enabled in R3. All rear variants use the same re-rendered 8-bit R1 endpoint, compared directly to their R3 replay.",
        "training": read("occlusion/data.json"),
        "head": {k: v for k, v in read("occlusion/fit.json").items() if k != "history"},
        "development": read("occlusion/summary.json"),
        "predicted_27": combined,
        "real": {k: read(f"compare-rear-{k}/summary.json")["average"] for k in ("old", "extra")},
    }


def main(dest):
    record = {
        "date": "2026-12-17",
        "base": "14248a9",
        "name": RUN.name,
        "question": "Can a feed-forward exposure-aware Gaussian renderer suppress added moving contours without restoring defocused texture or erasing real foreground?",
        "config": {
            "A": "3DGS + VDA pupil-corrected, v3 step 2400, A 1b EMA 30k, tear 18k, 512 long-side prediction, 720p output, K96, 50mm f/1.4. Reference disparity scale 16 x 1.248779626 x 1.25.",
            "R1": "12 scalar mixture weights + fixed gradient comparison and high-frequency restriction of the update. Reuses prior 236697-parameter coverage estimator.",
            "R2": "Learned premultiplied foreground opacity and background colour. A one-splat per pixel plate projected at all 96 aperture samples, residual fill by lookup. R1 fallback version called R2J.",
            "R3": "R2J plus local interior signed defocus, adjacent-mask speed and 8-bit detail protection. Coupled lens points for foreground lookup and rear projection. No per-video optimization.",
            "ATB": "Author checkpoint + common VDA controls. K16, W4, overlap 2, decode chunk 2, seed 0, native 1024x576. Not calibrated to identical PSF.",
            "external": "SAM2Matting Base+ 73dd721d77b56749248aefe5e8824d7f61b9d13c, research-only, with filling, initial predicted track. Not packaged.",
            "inputs": "RGB plus one first-frame positive point. Synthetic point derived once from interior distance. No reference image, intrinsics, foreground ID or alpha in predicted geometry inference.",
            "samples": "AM-2k/BG-20k project split 717/91 foreground assets. 364 development crop trials. 16 flat and 11 tilted eleven-frame sequences use disjoint animals among the same 91 and new backgrounds. Static test partition of 30 not used.",
            "flat": "Foreground near focus. Motion, pan, near occluder, and nearly stationary, four clips each. Inputs for localized comparisons cached FP16 or byte endpoints.",
            "tilt": "Independent moving inclined-plane development study, foreground CoC spans roughly -3 to 3 px. Known disparity and focus include GT and are diagnostic only. Unquantized intermediate renders.",
            "scores": "Per-video public PSNR/SSIM at 576p, average across clips. LPIPS Squeeze v0.1. FD via RAFT C_T_SKHT_V2, RM on all ten transitions. Boundary PSNR pools fractional area of 720p +-4 px on 576p errors. Native720 study instead upsamples ATB bicubic. No FVD.",
            "uncertainty": "Clip bootstrap of mean PSNR delta, 10000 draws seed 171226. Descriptive for development data only.",
            "real": "DAVIS old 4 and extra 8, 176 and 200 frames. Annotated-foreground union used only to score. Additional horsejump-low 25-frame probe. No optical reference. Temporal = mean absolute change of added luma at DIS-valid previous contours within 2px, 0..255. Jump = excess absolute adjacent luma difference across contour. VEPI at 576p. Equal clip weight.",
            "cost": "One RTX 5090, 25 same cached swan inputs, non-overlapping render processes. Warm cache, excludes model/input preparation, compilation, encoding. Peak reserved is render stage only. Earlier stage measurements are separately sourced on same host.",
        },
        "environment": {
            "GPU": "RTX 5090, NVIDIA 580.105.08, NVCC 12.8.93",
            "route3_and_DA3": "Python 3.10.22, torch 2.7.1+cu128, torchvision 0.22.1+cu128, numpy 1.26.4, gsplat 1.5.0, opencv 4.11.0.86",
            "VDA_and_metrics": "Python 3.10.21, torch 2.8.0+cu128, torchvision 0.23.0+cu128, numpy 1.26.0, lpips 0.1.4, opencv 4.8.0.74",
            "ATB": "f7a16959dd219080fb8eec0d32bb9602d8970c22, Python 3.10.21, torch 2.8.0+cu128, numpy 2.1.2, transformers 4.32.1",
            "tracking": "SAM2.1 Hiera Large, 2b90b9f5ceec907a1c18123530e92e794ad901a4",
        },
        "fit": training(),
        "crop_psnr": optical(),
        "native720": movie(),
        "common576": tables(),
        "direct576": tables(native576=True),
        "real": real(),
        "studies": ablations(),
        "speed": cost(),
        "crossing": read("crossings/summary.json"),
        "interventions": read("crossings/factors.json"),
        "additional_rear": rear_control(),
        "decision": "Keep A and C defaults. R3 is an opt-in candidate for visual review. Whole-subject, accelerated controls and active plate culling are explicit switches. No unconditional softening, selection by score alone, or ridge transfer enabled.",
        "limits": [
            "R3 does not consistently beat ATB. Mixed-motion foreground blur can be overestimated.",
            "Thin reins, masks that follow only one part, and nonmetric VDA scale remain failure modes.",
            "A few nearly uniform regions dominate FD. Keep scores and known-motion diagnostics together.",
            "Per-window and pooled gains do not establish a general preference or 3D novelty.",
        ],
        "artifacts": {
            "root": "outputs/" + RUN.name,
            "entry": "scripts/route3_ff_motion_video.py",
            "report": "汇总.md",
            "review": "review-paired/index.html",
            "offline": "review-paired/offline.html",
            "movie": "reel/OPPO-3DGS-R3-comparison.mp4",
            "cost": "costgpu/",
            "complete_timing": ["e2e/", "e2e2/"],
            "challenging": "whole/views.png",
            "reference": ["reference576/paired-A.png","reference576/paired-ATB.png"],
            "weights": ["shutter/weights/net.pt", "shutter/plates/fit/net.pt"],
            "details": [
                "occlusion/",
                "crossings/",
                "metrics/",
                "compare*/",
                "evidence/",
                "movies/",
                "tilt/",
                "ridge/",
                "joint/",
                "shutter/",
                "external-fill/",
            ],
        },
    }
    s = json.dumps(tidy(record), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if len(s.encode("utf8")) > 300000:
        raise RuntimeError("Reduce to aggregates")
    with dest.open("x") as f:
        f.write(s)
    print("saved", dest, len(s.encode("utf8")))
    print("paired", record["common576"]["paired_PSNR_R3_minus_other"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=RECORD)
    main(p.parse_args().output)
