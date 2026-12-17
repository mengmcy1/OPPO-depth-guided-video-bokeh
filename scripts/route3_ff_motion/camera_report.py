"""Aggregate the December 17 camera ablations. No per-frame data in Git."""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAME = "route3-ff-camera-2026-12-17"
HOME = ROOT / "outputs" / NAME
R3 = HOME.parent / "route3-ff-motion-2026-12-17"
CODES = [f"sequence-{i:02}" for i in range(16)] + [f"tilt-{i:02}" for i in range(11)]
METRICS = ["PSNR", "SSIM", "LPIPS", "RM", "FD"]
REAL = ["temporal", "vepi", "core", "far", "p95", "edge_excess"]
FOUR = ("libby", "swan", "goat", "dog")


def read(p):
    return json.loads((HOME / p).read_text())


def tidy(value):
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return round(float(value), 8)
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (tuple, list)):
        return [tidy(y) for y in value]
    if isinstance(value, dict):
        return {k: tidy(y) for k, y in value.items()}
    return value


def paired(delta):
    x = np.asarray(delta)
    boot = np.random.default_rng(171226).choice(x, (10000, len(x))).mean(1)
    return {
        "mean": x.mean(),
        "median": np.median(x),
        "abs_median": np.median(abs(x)),
        "wins": (x > 0).sum(),
        "losses": (x < 0).sum(),
        "ties": (x == 0).sum(),
        "mean_ci95": np.percentile(boot, [2.5, 97.5]),
    }


def psnr(n, sse):
    return float(10 * np.log10(n / sse))


def clip_summary():
    order = {
        "scores": ["ATB", "old", "fixed", "L96", "L32", "D32"],
        "refitsyn": ["M96", "M32", "S32"],
        "lens-integer": ["rATB", "rL96", "rD32", "zATB", "zL96", "zD32"],
        "lens-matched": ["rM96", "rS32", "zM96", "zS32"],
    }
    results = {}
    support = {}
    radius = {}
    for folder, names in order.items():
        methods = read(f"{folder}/methods.json")
        for code in CODES:
            f = read(f"{folder}/{code}.json")
            assert f["code"] == code and list(f["mean"]) == methods
            if folder == "lens-integer":
                radius[code] = f["setting"]
            edge = np.array(list(f["edge"].values()))
            assert list(f["edge"]) == ["boundary", "exterior", "interior", "mixed", "far", "core"]
            np.testing.assert_allclose(support.setdefault(code, edge[:, 0]), edge[:, 0], rtol=0, atol=1e-5)
            for j, (key, label) in enumerate(zip(methods, names, strict=True)):
                results.setdefault(code, {})[label] = ([f["mean"][key][k] for k in METRICS], edge[:, j + 1])
    names = list(results[CODES[0]])

    def aggregate(indices):
        count = 3 * np.sum([support[code] for code in indices], axis=0)
        out = {}
        for key in names:
            areas = np.sum([results[c][key][1] for c in indices], axis=0)
            quality = np.mean([results[c][key][0] for c in indices], axis=0)
            out[key] = [*quality, *(10 * np.log10(count / areas))]
        return out

    a = aggregate(CODES)
    bb = {}
    for test, ref in [
        ("S32", "old"),
        ("S32", "ATB"),
        ("M96", "old"),
        ("S32", "M96"),
        ("S32", "M32"),
        ("S32", "D32"),
        ("L96", "fixed"),
        ("D32", "L32"),
        ("fixed", "old"),
        ("rATB", "ATB"),
        ("rL96", "L96"),
        ("rL96", "rATB"),
        ("zL96", "zATB"),
        ("rS32", "rATB"),
        ("zS32", "zATB"),
        ("rS32", "S32"),
    ]:
        x = np.array([np.subtract(results[c][test][0], results[c][ref][0]) for c in CODES])
        by_metric = x * np.array([1, 1, -1, -1, -1])
        bb[test + "-" + ref] = {
            "psnr": paired(x[:, 0]),
            "wins": (by_metric > 0).sum(0),
            "median_delta": np.median(x, axis=0),
        }
    native = []
    for c in CODES[:6]:
        previous = read(f"lens/{c}.json")
        for k in ("depth_ATB", "depth_D32", "depth_L96"):
            assert abs(previous["mean"][k]["PSNR"] - read(f"lens-integer/{c}.json")["mean"][k]["PSNR"]) < 1e-4
        native.append([previous["mean"][k]["PSNR"] for k in ("radius_ATB", "radius_L96")])
    return {
        "n": 27,
        "frames": 297,
        "columns": METRICS + ["boundary4", "outer12", "inner12", "mixed", "far", "core"],
        "pooled": a,
        "flat": aggregate(CODES[:16]),
        "tilt": aggregate(CODES[16:]),
        "paired": bb,
        "without_2_FD_outliers": aggregate([c for c in CODES if c not in ("sequence-13", "tilt-10")]),
        "continuous_K_pilot": {
            "n": 6,
            "arms": ["ATB", "L96"],
            "continuous": np.mean(native, axis=0),
            "integer": [aggregate(CODES[:6])[m][0] for m in ("rATB", "rL96")],
        },
        "radius": radius,
        "per_clip_psnr_order": names,
        "per_clip_psnr": {c: [results[c][m][0][0] for m in names] for c in CODES},
    }


def movies():
    codes = [
        p.stem
        for p in sorted((HOME / "show").glob("*.json"))
        if not p.name.endswith("-detail.json") and p.stem not in ("head", "methods", "horse")
    ]
    assert len(codes) == 12
    by_clip = {}
    n = 0
    for c in codes:
        prefix = "compare-joint-old" if c in FOUR else "compare-joint-extra"
        backup = read(R3 / prefix / (c + ".json"))["summary"]
        a = read("films/" + c + ".json")
        b = read("refit/" + c + ".json")
        s = read("show/" + c + ".json")
        assert a["n"] == b["n"] == s["n"] == backup["n"]
        n += a["n"]
        schemes = {
            "A": backup["metrics"]["base"],
            "ATB": backup["metrics"]["atb"],
            **a["metrics"],
            "M96": b["metrics"]["L96"],
            "M32": b["metrics"]["D32"],
            "S32": s["metrics"]["S32"],
        }
        by_clip[c] = {key: [row[m] for m in REAL] for key, row in schemes.items()}
    assert n == 376
    groups = {key: np.array([row[key] for row in by_clip.values()]) for key in next(iter(by_clip.values()))}
    changes = {}
    for arm in ("old", "M96", "M32", "L96", "S32"):
        for ref in ("ATB", "old", "A"):
            if arm == ref:
                continue
            delta = groups[arm] - groups[ref]
            changes[arm + "-" + ref] = {
                "temporal_improvement": paired(-delta[:, 0]),
                "vepi": paired(delta[:, 1]),
                "mean_delta_no_scooter": np.delete(delta, codes.index("scooter-black"), axis=0).mean(0),
            }
    return {
        "clips": len(codes),
        "frames": n,
        "columns": REAL,
        "means": {k: v.mean(0) for k, v in groups.items()},
        "paired": changes,
        "per_clip": by_clip,
    }


def cameras():
    data = read("alignment.json")
    track = {}
    for cls in ["real", "still", "motion", "pan", "occluder", "tilt"]:
        rows = [v for v in data.values() if v["group"] == cls]
        if not rows:
            continue
        item = {"clips": len(rows), "pairs": sum(r["pairs"] for r in rows)}
        for zone in ("subject", "background"):
            subset = [r[zone] for r in rows if zone in r]
            if subset:
                item[zone] = {
                    "clips": len(subset),
                    "n": sum(d["n"] for d in subset),
                    "clip_medians": {
                        arm: np.median([d[arm] for d in subset], axis=0)
                        for arm in ("none", "old", "fixed", "affine")
                    },
                }
        track[cls] = item
    results = {}
    for key, files in [
        ("whole", [f"all/{c}/summary.json" for c in CODES]),
        ("central", [f"grid/{c}.json" for c in CODES]),
        ("pupil", [f"pupil/{c}.json" for c in CODES]),
    ]:
        a = [read(f)["sse"] for f in files]
        line = {}
        for arm in a[0]:
            d = np.asarray([row[arm] for row in a])
            avg = 10 * np.log10(d[:, 0] / d[:, 1])
            totals = d.sum(0)
            line[arm] = [avg.mean(), psnr(totals[2], totals[3])]
        results[key] = line
    return {
        "reprojection": track,
        "dog34": read("pilot/dog/summary.json"),
        "psnr_columns": ["mean_all", "pooled_boundary"],
        **results,
    }


def pooled(items):
    px = sum(v["pixels"] for v in items)
    sse = sum(v["sse"] for v in items)
    return psnr(px * 3, sse) if px else None


def optics(folder, mode):
    docs = sorted((HOME / folder / mode).glob("*.json"))
    projection = folder == "projection"
    assert len(docs) == (15 if projection else 45), (folder, mode, len(docs))
    items = [(f.stem[:3], v) for f in docs for v in (read(f) if projection else read(f)["cases"])]
    result = {}
    for stop in [1.4] if projection else [1.4, 2.0]:
        for plane, area in enumerate(("near_in_focus", "far_recoverable")):
            rows = [(c, x) for c, x in items if x["plane"] == plane and x.get("stop", 1.4) == stop]
            assert len(rows) == (14 + plane) * (1 if projection else 3)
            methods = sorted(rows[0][1]["scores"])
            data = {"cases": len(rows), "score_columns": [area, "boundary_2px", "full_image"]}
            data["psnr"] = {
                k: [pooled([x["scores"][k][a] for _, x in rows]) for a in data["score_columns"]]
                for k in methods
            }
            if not projection:
                data["median_guide_iou"] = np.median([x.get("iou", 1.0) for _, x in rows])
            data["per_scene_order"] = methods
            subset = {
                c: [pooled([x["scores"][k][area] for i, x in rows if i == c]) for k in methods]
                for c in sorted(set(c for c, _ in rows))
            }
            data["per_scene"] = subset
            if projection:
                comparison = [("gaussian", "pull"), ("gaussian", "two_pull")]
            elif "fill_base" in methods:
                comparison = [("fill_base", "base"), ("fill_protected", "joint"), ("fill_base", "archive_K64")]
            else:
                comparison = [("joint", "base")]
            data["paired"] = {}
            for a, b in comparison:
                deltas = [z[methods.index(a)] - z[methods.index(b)] for z in subset.values() if None not in z]
                data["paired"][a + "-" + b] = paired(deltas)
            result[f"f{stop:g}-" + area] = data
    return result


def timing():
    runs = {}
    for method in ["R3", "local96", "local48", "disk32", "split32", "ATB"]:
        rows = [read(f"time{i}/{method}/stats.json") for i in (1, 2)]
        assert all(r["n"] == 25 and r["idle_mib"] == 0 for r in rows)
        mean = np.mean([r["total"] for r in rows])
        runs[method] = {
            "seconds": [r["total"] for r in rows],
            "mean": mean,
            "fps": 25 / mean,
            "peak_gpu_gib": max(r["peak_used_mib"] for r in rows) / 1024,
            "step_mean": {s: np.mean([r["steps"][s] for r in rows]) for s in rows[0]["steps"]},
            "deferred": rows[0].get("defer_vda", False),
            "matched": rows[0].get("matched", False),
        }
    return runs


def rescore_post():
    from route3_ff_motion.rail import panels

    records = read("rail.json")
    cases = []
    for frame in records["frames"]:
        i, x, y = (frame[k] for k in ("j", "x", "y"))
        sample = {}
        for folder in ("films", "near", "refit", "show", "front"):
            with np.load(HOME / f"{folder}/libby-{i:03}.npz") as data:
                a, b, _, _ = data["box"]
                for k in data.files:
                    if k == "box" or k == "raw" and folder != "films":
                        continue
                    label = {"L96": "M96", "D32": "M32"}[k] if folder == "refit" else k
                    sample[label] = data[k][y - a : y + 85 - a, x - b - 20 : x - b + 21].copy()
        cases.append(sample)
    stats = panels(cases)
    np.testing.assert_equal(stats["old"], records["out"]["old"])
    stats["ATB"] = records["out"]["ATB"]
    return {
        "registered_centre_left_right_band": {
            k: [v[z][0] for z in ("centre", "left", "right", "band")] for k, v in stats.items()
        },
        "grid_centre_band": {k: [v[a][0] for a in ("centre", "band")] for k, v in records["out"].items()},
    }


def refit():
    spec = read("matched/fit.json")
    spec.pop("history")
    return {
        "train": spec,
        "inputs": read("matched/inputs.json"),
        "dev": read("matched/dev.json"),
        "changed": "only training emitter z2/z seed 1.25 to 1; same R1 architecture, fixed EMA and supervision",
    }


def arm_evaluation():
    return {key: {"metrics": read(f"near/{key}.json")["metrics"]} for key in ["libby", "dog-agility"]}


def resource_check():
    d = {c: read(f"depth-video-{c}.json") for c in FOUR}
    for row in d.values():
        assert not row["archived_q"] and not row["archived_focus"]
        assert all(row[k]["n"] == 0 for k in ("depth", "q", "focus"))
    variants = {}
    for f in sorted(HOME.glob("depth-*.json")):
        if "video" in f.name:
            continue
        x = read(f)
        variants[f.stem] = {k: x[k] for k in ("allocated", "reserved", "q", "focus", "seconds")}
    cli = {}
    for k in ["repeat", "reused", "swan-zero", "goat"]:
        path = HOME / ("cli-" + k)
        entry = read(path / "run.json")
        cli[k] = {
            a: entry[a]
            for a in ("total_s", "shape", "count", "geometry", "f_number", "background_radius", "cache_saved")
        }
        cli[k]["bytes"] = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    assert sorted(p.name for p in (HOME / "cli-repeat").iterdir()) == ["bokeh.mp4", "run.json"]
    assert (HOME / "cli-repeat/bokeh.mp4").read_bytes() == (HOME / "cli-reused/bokeh.mp4").read_bytes()
    assert (HOME / "cli-repeat/bokeh.mp4").read_bytes() == (HOME / "preset-swan/bokeh.mp4").read_bytes()
    assert (
        read("preset-swan/run.json")["preset"] == "local32"
        and read("preset-96/run.json")["preset"] == "local96"
    )
    return {
        "vda_720": d,
        "swan25_vda_variants": variants,
        "cli": cli,
        "recovered_and_fresh_identical": True,
        "preset_matches_explicit": True,
        "local_cache_bytes": sum(f.stat().st_size for f in (HOME / "cache-swan").rglob("*") if f.is_file()),
        "recovery": "Original fresh command interrupted after SAM2. Same inputs resumed in local reusable cache. New complete fresh no-cache run and preset gave identical MP4 files.",
    }


def strength():
    result = {}
    for code in FOUR:
        items = read("strength/" + code + ".json")
        result[code] = {k: {"score": v, "ATB": read(f"strength/{code}-ATB-{k}.json")} for k, v in items.items()}
    return result


def extra_scenes():
    from route3_ff_motion.extra_camera import POINTS, eligible

    eligible()
    per = {}
    for code, point in POINTS.items():
        a = read(f"additional/{code}.json")
        choice = read(f"additional/{code}-target.json")
        assert choice["union"] == a["iou_union"]
        assert a["n"] == 25 and list(point) == a["point"]
        per[code] = {
            "point": point,
            "target": choice,
            "fallbacks": a["fallbacks"],
            "iou": a["iou_union"],
            "missing": a["missing_masks"],
            "scores": {method: [measures[k] for k in REAL] for method, measures in a["mean"].items()},
        }
    m = {
        method: np.array([record["scores"][method] for record in per.values()])
        for method in ("fixed", "M96", "S32", "ATB")
    }
    pairs = {}
    for method in ("fixed", "ATB", "M96"):
        d = m["S32"] - m[method]
        pairs[method] = {"temporal_improvement": paired(-d[:, 0]), "vepi": paired(d[:, 1])}
    return {
        "n": len(per),
        "frames": len(per) * 25,
        "draw": "DAVIS 2017 train; 16:9, >=25 frames, 53 eligible after exclusions. Seed 171226. Target was clicked once on first RGB. No tuning on results.",
        "columns": REAL,
        "means": {k: v.mean(0) for k, v in m.items()},
        "S32_vs": pairs,
        "per_clip": per,
    }


def report():
    video = read("video.json")
    assert video["frames"] == 401
    assert read("additional-video.json")["frames"] == 200
    checks = read("review/metadata.json")["clips"]
    assert len(checks) == 17
    return {
        "name": NAME,
        "base": "834fec8",
        "data": "development only, no independent test scenes",
        "worst_transitions": read("audit/stats.json"),
        "task": "camera intrinsics and dependencies of R3, local-camera rendering, sampling and memory ablations",
        "settings": {
            "gpu": "RTX 5090",
            "checkpoints": {
                "R1": "matched/net.pt",
                "legacy_R1": "shutter/weights/net.pt",
                "shutter": "shutter/plates/fit/net.pt",
                "coverage": "route3-ff-alpha-2026-12-16/fit/alpha.pt",
                "heads_only": 712626,
            },
            "conditioning": "Same source, estimated disparity, focus, lens scale. Tracked mask additionally available to Gaussian renderer. ATB W4 overlap2 decode2 uses it indirectly through focus.",
            "camera": "DA3 unconditioned RGB, inverse W2C, 11-frame windows, up to two nearest neighbours. K 392 to 512 then crop and scale",
            "method": "local 3DGS, no DA3 or global pose. Single click, SAM2.1 large, VDA-L and R3 motion blend. Local K fx=fy=long side. Video-normalized disparity, no metric reconstruction.",
            "sampling": "L original angular distribution, D optimized paired disk, S split the same footprint between source and screen on smooth distant surfaces",
            "legend": "old=archived R3, fixed=intrinsic correction, L96/L32/D32=local + original R1, M96/M32=matched R1 with legacy96/disk32, S32=matched R1 and sensor split",
            "foreground": "R1 uses initial z2/z=1 instead of 1.25 in matched training. Optical focus feedback uses same frozen SAM2/VDA controls as before.",
            "benchmark": "Same 25 predecoded 720p swan PNGs to 576p H264 including startup. ATB W4, overlap 2, D2. 2 rounds per method, no initial compilation. GPU usage sampled by nvidia-smi, total elapsed per group, caches and estimated inputs checked.",
            "strength": "base K16. r arms get the requested reference background radius, using a per-video gain clipped at 2, common integer K 4 to 32. z arms use oracle signed defocus. Neither is an RGB-only result.",
            "static": "45 isolated frames, GT/E0/E1 depth. All cameras retain archived P2 focus from common oracle support. ext uses GT support mask, mask variant estimates it at 1 px on predicted depth. R2J static with original R1. No comparison to dynamic benchmarks.",
            "projection": "f030 f/1.4. Physical, uncorrected foreground with a focal backing. GT uses reference guide, estimated depth uses predicted guide. Pull samples the centre depth, two_pull separates near occluders. One implementation each.",
            "scoring": "Synthetic 1024x576 27 equal-weight clips of 11, region PSNR from pooled RGB SSE. Paired bootstrap 10000 with seed 171226, descriptive only. Real averaged by video. ATB native 576 VEPI, displayed bicubic at 720 for temporal score.",
            "timing_variants": "local96/local48 and R3 use default VDA. ATB,disk32 and split32 delay expansion of the two high-resolution skip maps. Matched R1 on disk32/split32 only.",
        },
        "synthetic": clip_summary(),
        "real": movies(),
        "additional_real": extra_scenes(),
        "alignment": cameras(),
        "timing": timing(),
        "resources": resource_check(),
        "temporary_storage": read("storage.json"),
        "training": refit(),
        "sampling": read("quadrature.json"),
        "crops": {c: read("probes-split/" + c + ".json")["stats"] for c in ("goat", "swan")},
        "post": rescore_post(),
        "occluder": arm_evaluation(),
        "front_on_matched": {
            "legend": "B32 extends focus, X32 switches to optical, P32 both",
            **{c: read("front/" + c + ".json")["metrics"] for c in ["libby", "dog-agility"]},
        },
        "strength": strength(),
        "static": {
            k + "/" + g: optics(k, g)
            for k in ("cycles", "cycles-ext", "cycles-mask", "projection")
            for g in ("GT", "E0", "E1")
            if (k != "cycles" or g == "GT") and (k != "cycles-mask" or g != "GT")
        },
        "review": {
            "locations": len(checks),
            "frames": sum(t["last"] - t["first"] + 1 for t in checks),
            "video_frames": video["frames"],
            "fps": 12,
            "layout": ["input", "ATB", "old", "S32"],
        },
        "outcome": [
            "Keep A default and R3 as the visual reference. Optional S32 reduces latency and GPU peak at near-original contour quality. It is not metric reconstruction or a globally aligned 4D scene.",
            "Fix K rescaling in new DA3 estimates. Reused archived Gaussian fields retain their original camera. Background alignment improved against a DIS proxy but independent subject motion remains.",
            "Aggregate synthetic PSNR and RM favour S32 over ATB. LPIPS and mean optical-flow distance favour ATB. Timing and image quality have different operating points.",
            "Motion-compensated added luma change around real contours decreased on all 12 clips versus original R3. The aligned libby post near f027 and occluded training-domain crops are exceptions locally.",
            "On GT controls, forward projection beat one- and two-layer lookup at boundaries, but not on the pooled far recoverable region. E1 did not support general superiority.",
            "Focal extension helps with known foreground order. Gains diminish with predicted depth and predicted focus support, especially on E1. The foreground order ablations remain diagnostic.",
            "Keep VDA features at the original temporal length. Reordering alone was exact on the four videos. Further frame and MLP splitting is not the deployment configuration.",
        ],
        "outputs": {
            "root": "outputs/" + NAME,
            "report": "汇总.md",
            "review": "review/offline.html",
            "strength": "strength/index.html",
            "video": "OPPO-camera-comparison.mp4",
            "new_r1": "matched/net.pt",
            "camera_grid": "grid",
            "reference": "scores",
            "matched": "refitsyn",
            "real": "show",
            "additional_real": "additional",
            "additional_video": "OPPO-camera-additional.mp4",
            "sample_probes": "probes-split",
            "conditions": ["lens-integer", "lens-matched"],
            "static": "cycles-ext",
            "estimated_guide": "cycles-mask",
            "projection": "projection",
            "times": ["time1", "time2"],
            "tests": "verify-tests.log",
            "temporary_storage": "storage.json",
            "worst_transition_panels": "audit",
            "preset_verification": ["preset-swan", "preset-96"],
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Write the compact project record once")
    args = parser.parse_args()
    data = tidy(report())
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    size = len(payload.encode())
    print("record bytes", size)
    assert size <= 300000 and "/root/" not in payload
    if args.record:
        path = ROOT / "03_实验记录/records" / (NAME + ".json")
        with path.open("x", encoding="utf-8") as f:
            f.write(payload)
