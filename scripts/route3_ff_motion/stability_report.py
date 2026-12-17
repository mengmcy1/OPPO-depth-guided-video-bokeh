"""Recompute the stability and near-layer evidence from archived summaries."""

import argparse
import json

import cv2
import numpy as np

from route3_ff_motion.camera_report import (
    CODES,
    FOUR,
    METRICS,
    REAL,
    ROOT,
    paired,
    tidy,
)
from route3_ff_motion.near_probe import CODES as POLES
from route3_ff_motion.near_probe import psnr
from route3_ff_motion.rail import panels
from route3_ff_motion.stability import HOME, PREVIOUS, read


def benchmark(folder, versions, count):
    results = {}
    for method in versions:
        runpaths = [HOME / f"{folder}-{order}" / method for order in ("A", "B")]
        raw = [read(p / "stats.json") for p in runpaths]
        for row in raw:
            assert row["version"] == method and row["n"] == count
            assert row["idle_mib"] == 0 and row["defer_vda"] and row["active_windows"]
            assert row["matched"] == (method in ("split32", "local96"))
            if method != "ATB":
                assert row["compact_splat"]
                assert not row["stages"]["gs"]["fallbacks"] and not row["stages"]["gs"]["dense_retries"]
        reference = runpaths[0] / "result.mp4"
        exact = reference.read_bytes() == (runpaths[1] / "result.mp4").read_bytes()
        assert exact
        previous = None
        if count == 25 and method in ("split32", "ATB", "R3"):
            previous = reference.read_bytes() == (PREVIOUS / "time1" / method / "result.mp4").read_bytes()
            assert previous
        means = {k: np.mean([r["steps"][k] for r in raw]) for k in raw[0]["steps"]}
        results[method] = {
            "elapsed_s": [r["total"] for r in raw],
            "mean_s": np.mean([r["total"] for r in raw]),
            "fps": count / np.mean([r["total"] for r in raw]),
            "peak_card_GiB": max(r["peak_used_mib"] for r in raw) / 1024,
            "mean_stages": means,
            "two_runs_identical": exact,
            "previous_mp4_equal": previous,
        }
    return results


def windows():
    files = sorted((HOME / "windows").glob("*.json"))
    rows = [read(p) for p in files]
    assert len(rows) == 16 and sum(v["n"] for v in rows) == 591
    for row in rows:
        assert row["shape"] == [1280, 720]
        for kind in ("floating", "quantized", "focus"):
            assert row["differences"][kind] == [0, 0.0]
    original = sum(row["original_count"] for row in rows)
    active = sum(row["new_count"] for row in rows)
    assert (original, active) == (37, 31)
    post = read(HOME / "post-window-scores.json")
    assert len(post["attribution"]) == 2
    return {
        "model": "Unchanged relative VDA-L with high resolution skips deferred. Same 32-frame input with duplicate-frame preprocessing reused. 10 context frames (two alignment anchors and 8 crossfade frames).",
        "lengths_swan": sorted(r["n"] for r in rows if r["name"].startswith("swan")),
        "other_lengths": {r["name"]: r["n"] for r in rows if not r["name"].startswith("swan")},
        "cases": len(rows),
        "frame_instances_including_repeats": sum(r["n"] for r in rows),
        "original_passes": original,
        "new_passes": active,
        "max_abs_depth_diff": 0,
        "changed_disparity_values": 0,
        "changed_focus_values": 0,
        "post_attribution": {
            "tracked_column": "libby 26-28. Relative to the same per-frame track. Before disparity quantization.",
            "f27_to_28_signed_mean_px": {k: v[0] for k, v in post["attribution"][1].items()},
            "added_change_centre_strip": post["added_luma"],
        },
    }


def resources():
    measured = benchmark("fair", ("R3", "split32", "local96", "ATB"), 25)
    longer = benchmark("fifty", ("split32", "ATB"), 50)
    cli = {}
    for k in ("32", "96"):
        path = HOME / ("active-" + k)
        values = read(path / "run.json")
        assert values["active_windows"] and values["compact_splat"] and values["deferred_vda"]
        assert not values["cache_saved"] and not values["dense_retries"] and not values["cuda_fallbacks"]
        assert (path / "bokeh.mp4").read_bytes() == (HOME / ("preset-" + k) / "bokeh.mp4").read_bytes()
        assert set(p.name for p in path.iterdir()) == {"run.json", "bokeh.mp4"}
        cli["local" + k] = {
            "active_windows_fresh_cli_matches": True,
            "output_bytes": sum(p.stat().st_size for p in path.iterdir()),
        }
    return {
        "protocol": "Swan, predecoded 720p PNG through fresh tracking and depth per method to 1024x576 H.264. Same masks and controls, 5090, isolated processes, two opposite orders. Includes launch and encoding, excludes first compile. Board peak from nvidia-smi samples. ATB W4 overlap 2 decode 2, no precision or weight changes.",
        "time25": measured,
        "time50": longer,
        "preset_cli_720": cli,
    }


def score(x):
    result = {}
    for c in x:
        col = x[c]["mean"]
        for i, (name, values) in enumerate(col.items()):
            w = [values[k] for k in METRICS]
            edges = x[c]["edge"]["boundary"]
            result.setdefault(name, []).append([*w, edges[0], edges[i + 1]])
    pack = {}
    for k, items in result.items():
        arr = np.array(items)
        n, s = arr[:, -2:].sum(0)
        pack[k] = [*arr[:, :5].mean(0), 10 * np.log10(3 * n / s)]
    return pack


def synthetic(path):
    d = {code: read(path / (code + ".json")) for code in CODES}
    variants = list(d[CODES[0]]["mean"].keys())
    means = score(d)
    changes = {}
    for name in variants[1:]:
        diff = np.array(
            [[item["mean"][name][k] - item["mean"]["S32"][k] for k in METRICS] for item in d.values()]
        )
        changes[name] = {
            "psnr": paired(diff[:, 0]),
            "rm_gain": paired(-diff[:, 3]),
            "fd_gain": paired(-diff[:, 4]),
        }
    reference = {c: read(PREVIOUS / f"refitsyn/{c}.json") for c in CODES}
    for c in CODES:
        for k in METRICS[:2] + ["RM"]:
            np.testing.assert_allclose(
                d[c]["mean"]["S32"][k], reference[c]["mean"]["S32"][k], rtol=0, atol=1.0e-5
            )
    return {
        "order": variants,
        "metrics": METRICS + ["boundary4_pooled"],
        "means": means,
        "without_poles": score({c: row for c, row in d.items() if c not in POLES}),
        "poles": score({c: d[c] for c in POLES}),
        "delta_to_S32": changes,
        "per_clip_PSNR": {c: [v["mean"][name]["PSNR"] for name in variants] for c, v in d.items()},
        "baseline_max_abs_replay_diff": {
            k: max(abs(d[c]["mean"]["S32"][k] - reference[c]["mean"]["S32"][k]) for c in d) for k in METRICS
        },
    }


def registered(path):
    frames = []
    for f in read(PREVIOUS / "rail.json")["frames"]:
        j, x, y = f["j"], f["x"], f["y"]
        with np.load(path / f"libby-{j:03}.npz") as a:
            u, v, _, _ = a["box"]
            frames.append(
                {k: a[k][y - u : y - u + 85, x - v - 20 : x - v + 21].copy() for k in a.files if k != "box"}
            )
    stats = panels(frames)
    region = {}
    for k, v in stats.items():
        luma = np.stack([cv2.cvtColor(a[k], cv2.COLOR_RGB2GRAY).astype("f") for a in frames])
        actual = abs(np.diff(luma, axis=0))
        region[k] = [v["centre"][0], v["band"][0], actual[:, :, 13:28].mean(), actual.mean()]
    return {"columns": ["added_centre", "added_band", "direct_centre", "direct_band"], "scores": region}


def real(path, short=False):
    clips = sorted(
        p.stem
        for p in (PREVIOUS / "show").glob("*.json")
        if not p.stem.endswith("-detail") and p.stem not in ("head", "methods", "horse")
    )
    assert len(clips) == 12
    clips = list(FOUR) if short else clips
    by = {k: read(path / (k + ".json")) for k in clips}
    n = sum(r["n"] for r in by.values())
    assert n == (176 if short else 376)
    means = {}
    values = {}
    for arm in by[clips[0]]["metrics"]:
        x = np.array([[by[c]["metrics"][arm][k] for k in REAL] for c in clips])
        values[arm] = x
        means[arm] = x.mean(0)
    labels = list(values)
    paired_d = {}
    for arm, x in values.items():
        d = x - values["S32"]
        if arm != "S32":
            paired_d[arm] = {"temporal_improvement": paired(-d[:, 0]), "vepi": paired(d[:, 1])}
    for c in clips:
        assert (
            by[c]["metrics"]["S32"]["temporal"]
            == read(PREVIOUS / f"show/{c}.json")["metrics"]["S32"]["temporal"]
        )
    return {
        "order": labels,
        "metrics": REAL,
        "n": n,
        "means": means,
        "paired": paired_d,
        "per_clip_temporal": {c: [values[arm][i, 0] for arm in labels] for i, c in enumerate(clips)},
        "libby_registered": registered(path),
    }


def oracle(key):
    docs = {code: read(HOME / f"pole/{code}-{key}.json") for code in POLES}
    reference = docs[POLES[0]]
    totals = {area: np.sum([x["sse"][area] for x in docs.values()], axis=0) for area in reference["sse"]}
    return {
        "order": reference["arms"],
        "pooled": psnr(totals, reference["arms"]),
        "pole_boundary_by_clip": {c: row["psnr"]["near_edge"] for c, row in docs.items()},
    }


def occlusion(mode):
    folder = HOME / "near" / mode
    all_scores = {}
    all_sse = []
    diags = {}
    for code in POLES:
        doc = read(folder / (code + ".json"))
        keys = list(doc["mean"])
        log = read(folder / (code + "-support.json"))
        assert len(log) == 11
        zones = {area: np.sum([x["sse"][area] for x in log], axis=0) for area in log[0]["sse"]}
        all_sse.append(zones)
        all_scores[code] = psnr(zones, keys)["near_edge"]
        diags[code] = np.array([a["diagnostic"] for a in log]).mean(0)
    merged = {area: np.sum([x[area] for x in all_sse], axis=0) for area in all_sse[0]}
    return {
        "order": keys,
        "pooled": psnr(merged, keys),
        "pole_boundary_by_clip": all_scores,
        "diagnostic_columns": [
            "occupancy",
            "alpha_iou",
            "raw_radius_mae",
            "predicted_radius_mae",
            "raw_frame_median",
            "predicted_frame_median",
            "average_near_weight",
        ],
        "per_clip": diags,
        "mean": np.array(list(diags.values())).mean(0),
    }


def quick_comparison(a, b, arm):
    out = {}
    for key in ("near_edge", "over_subject", "over_far", "inside", "outside"):
        delta = a["pooled"][key][arm] - a["pooled"][key][b]
        out[key] = float(delta)
    return out


def common_scores():
    folder = HOME / "common"
    from route3_ff_motion.matched_scores import compare_synthetic

    for code in CODES:
        compare_synthetic(code)
    synthetic_rows = {code: read(folder / f"{code}.json") for code in CODES}
    methods = ("ATB", "old", "M96", "S32")
    matrix = {
        k: np.array([[v["mean"][k][name] for name in METRICS] for v in synthetic_rows.values()])
        for k in methods
    }
    comparisons = {}
    for k in methods[:-1]:
        comparison = matrix["S32"] - matrix[k]
        comparisons["S32_vs_" + k] = {
            name: paired(comparison[:, i] * (1 if name in ("PSNR", "SSIM") else -1))
            for i, name in enumerate(METRICS)
        }
    records = [p for p in sorted(folder.glob("*.json")) if p.stem not in CODES]
    movies = {p.stem: read(p) for p in records}
    assert len(movies) == 12 and sum(d["n"] for d in movies.values()) == 376
    variants = ("ATB", "old_down", "S32_down", "S32_native")
    real_values = {
        m: np.array([[x["metrics"][m][key] for key in REAL] for x in movies.values()]) for m in variants
    }
    comparison = {}
    for m in variants[1:]:
        d = real_values[m] - real_values["ATB"]
        comparison[m + "_vs_ATB"] = {"temporal_improvement": paired(-d[:, 0]), "vepi": paired(d[:, 1])}
    return {
        "synthetic": {
            "same_batch": list(methods),
            "columns": [*METRICS, "pooled_boundary4"],
            "means": score(synthetic_rows),
            "improvement": comparisons,
            "max_replay_difference": {
                m: {
                    field: max(
                        abs(
                            row["mean"][m][field]
                            - read(
                                PREVIOUS / ("scores" if m in ("ATB", "old") else "refitsyn") / (code + ".json")
                            )["mean"]["L96" if m == "M96" else m][field]
                        )
                        for code, row in synthetic_rows.items()
                    )
                    for field in METRICS
                }
                for m in methods
            },
        },
        "real": {
            "grid": [1024, 576],
            "videos": 12,
            "frames": 376,
            "order": variants,
            "columns": REAL,
            "notes": "Recompute DIS and scoring zones at 576p. ATB uses its raw output. old_down and S32_down use area reduction after 720p rendering. S32_native renders directly on the disparity and mask resized to 576p, as timed.",
            "means": {k: v.mean(0) for k, v in real_values.items()},
            "pairs": comparison,
            "by_clip_temporal": {c: [real_values[k][i, 0] for k in variants] for i, c in enumerate(movies)},
        },
    }


def scope_checks():
    single = {
        code: read(HOME / "whole-local" / (code + ".json")) for code in ("bmx-trees", "dance-twirl", "tilt-02")
    }
    assert sum(row["n"] for row in single.values()) == 61
    multi = read(HOME / "group/bmx-trees.json")
    assert multi == read(HOME / "primary/bmx-trees.json")
    assert (HOME / "single-release/bokeh.mp4").read_bytes() == (PREVIOUS / "preset-swan/bokeh.mp4").read_bytes()
    meta = read(HOME / "primary/run.json")
    assert meta["focus_first"] and meta["whole_subject"] and meta["count"] == multi["n"] == 25
    return {
        "notes": "Only on three clips with changed single-click support. The two-point study adds user input in one preselected clip and is outside the comparison table. All videos on the common 576p grid.",
        "first_click": single,
        "selection": "whole changes both support and focus. mask_only and focus_only change one each. ATB sees the same disparity and corresponding focus, without an explicit mask.",
        "rider": {
            "code": "bmx-trees",
            "points01": [meta["point"], *meta["also_point"]],
            "notes": "rider selects the whole person, group adds a bicycle. Both tracks use one focus. mask_only is --focus-first, which retains the rider focus. The output focus and cached masks were checked against separate runs. IoU compares to both objects in the annotations.",
            "comparison": multi,
            "controls_match": True,
            "single_swan_mp4_exact": True,
        },
    }


def summary():
    old = synthetic(HOME)
    for k, folder in (("preset-swan", "preset-32"), ("preset-96", "preset-96")):
        assert (PREVIOUS / k / "bokeh.mp4").read_bytes() == (HOME / folder / "bokeh.mp4").read_bytes()
        meta = read(HOME / folder / "run.json")
        assert meta["compact_splat"] and not meta["dense_retries"] and not meta["cuda_fallbacks"]
    run = read(HOME / "near/fit.json")
    run.pop("history")
    trial = {
        k: occlusion(k)
        for k in ["primary", "depth", "back", "back_depth", "support", "support_depth", "cross", "cross_depth"]
    }
    for key in ["primary", "back", "support", "cross"]:
        for suffix in ("", "_depth"):
            d = trial[key + suffix if key != "primary" or not suffix else "depth"]
            ref = trial["support" + suffix]
            for area in d["pooled"]:
                for arm, v in d["pooled"][area].items():
                    if arm in ref["pooled"][area]:
                        np.testing.assert_allclose(v, ref["pooled"][area][arm], atol=1e-6, rtol=0.0)
    real_support = real(HOME / "near/support")
    cross = real(HOME / "near/cross")
    np.testing.assert_allclose(real_support["means"]["visible"], cross["means"]["visible"], atol=1e-6)
    graph = synthetic(HOME / "near/cross")
    validation = synthetic(HOME / "near/support")
    np.testing.assert_allclose(
        np.take(validation["means"]["visible"], [0, 1, 3, 5]),
        np.take(graph["means"]["visible"], [0, 1, 3, 5]),
        atol=1e-6,
    )
    demo = read(HOME / "raster.json")
    probe = read(HOME / "raster-probe.json")
    assert demo["views_checked"] == probe["views_checked"] == 1504
    return {
        "id": HOME.name,
        "base": "0cbb4ad",
        "device": "RTX 5090, CUDA 12.8",
        "scope": "Development only. Same original 12 real and 27 synthetic clips. No independent tests and no reuse of the eight post-selection DAVIS videos.",
        "measurements": {
            "synthetic": "Shared 576p controls and rendering grid, full frame PSNR by clip, boundary within 4px on either side at 720p pooled by SSE. RM and FD follow the report. Rounding and scoring batch size can affect LPIPS and RAFT.",
            "real": "12 original DAVIS videos at 720p. Added absolute luma change on DIS-warped manual contour. VEPI after matched 576p resizing. No optical reference.",
            "pole": "Four of the 27 clips have a foreground bar 8px from focus in defocus radius at 720p. Both sides within 8px, pooled on common grid. 'over_subject' exposure alpha>0.5, 'over_far' alpha<0.02 behind the bar.",
            "oracle": "Uses known sharp layers, geometry and per-frame object labels. This is a diagnostic. ATB and S32 use estimated controls. given_depth, depth and *_depth use GT defocus for both subject and background.",
        },
        "temporal": {
            "strategy": "Farneback cycles on RGB only, confidence from cycle, appearance, surface and depth sign. Symmetric correction to signed radius outside track, or mixture probabilities. Never warp prior rendered colors.",
            "synthetic": old,
            "real": real(HOME),
        },
        "near": {
            "oracle": oracle("oracle"),
            "baseline": oracle("observed"),
            "training": run,
            "holdout": read(HOME / "near/calibration.json"),
            "method": "Training split, 717 foregrounds. Three non-pole source patches each. Stochastic near layers, 2..15px defocus with perturbed prior, no serialized training samples. A constrained RGB factorization and 12-point planar training renderer. Inference on frozen local32, independently composited 25-child near splats on the same 32 lens offsets.",
            "arms": {
                "S32": "frozen local32",
                "near_gs": "predicted near premultiplied RGBA projected with 3D Gaussians and a predicted integrated back layer",
                "near_pull": "same estimates with locally planar lookup in place of the extra Gaussian projection",
                "subject": "limit learned replacement to nearby track support",
                "extension": "extrapolate baseline color from unoccluded neighbors",
                "aperture": "integrate estimated sharp backing using radius from nearby clear surfaces",
                "two_plates": "combine extension and learned colors based on track support",
                "central": "aperture scaled by visible fraction of the centre ray",
                "visible": "integrate visible backing colors and transmission; use aperture support as blend confidence",
                "focused": "as visible, with nearby track constraint",
                "cross_gs": "as visible, but require track support on opposite sides of foreground",
                "cross_pull": "same rule, change the extra front projection to lookup and recompute derived support",
            },
            "occlusion": trial,
            "near_edge_gain": {
                k: quick_comparison(trial[k], "S32", v)
                for k, v in [("primary", "near_gs"), ("support", "visible"), ("cross", "cross_gs")]
            },
            "prior_four_real": {k: real(HOME / "near" / k, short=True) for k in ["primary", "back"]},
            "support": {"synthetic": validation, "real": real_support},
            "cross": {"synthetic": graph, "real": cross},
        },
        "raster": {
            "scratch": "32 FP32 hit records per pixel plus pool for extra pages with dense retry, same 256 limit. 257 still uses gsplat.",
            "against_previous_source": probe,
            "paired": demo,
            "cli": {
                "fresh32_exact": True,
                "cached96_exact": True,
                "render_peak_reserved_GiB": [
                    read(HOME / k / "run.json")["peak_render_reserved_gib"] for k in ("preset-32", "preset-96")
                ],
            },
            "scope": "Use compact storage automatically on local presets. No change to trained weights or visible output. Whole-stack peak remains governed by the upstream stages.",
        },
        "vda": windows(),
        "full_pipeline": resources(),
        "common": common_scores(),
        "focus_scope": scope_checks(),
        "decisions": [
            "Keep A default. local32 and local96 retain the same weights. Enable compact small-splat projection and output-aware VDA scheduling on local presets only.",
            "Temporal filtering did not resolve the registered f027 column. Do not add dense correspondences to the presets.",
            "Recovered opacity and radius on held-out interventions. Predicting the posterior color can still wrongly restore sharp texture.",
            "Visible background evidence improved all four synthetic poles but worsened real temporal changes. Opposing track support mostly removed the regression, with little difference from planar lookup. Near-layer variants remain experiments.",
            "No global camera trajectory or metric depth claim. Real clips have no optical ground truth.",
            "Group prompts and primary focus are optional. The first-click table remains unchanged. Verify each additional object is meant to share one focus plane.",
        ],
        "references": [
            "https://arxiv.org/abs/2501.12375",
            "https://github.com/DepthAnything/Video-Depth-Anything/blob/main/video_depth_anything/video_depth.py",
            "https://openaccess.thecvf.com/content/CVPR2021/papers/Kopf_Robust_Consistent_Video_Depth_Estimation_CVPR_2021_paper.pdf",
            "https://arxiv.org/abs/2308.08843",
        ],
        "artifacts": {
            "root": "outputs/" + HOME.name,
            "summary": "汇总.md",
            "temporal_scores": ".",
            "oracle": "pole",
            "near_weights": "near/net.pt",
            "studies": ["near/primary", "near/back", "near/support", "near/cross"],
            "common_scores": "common",
            "reference_check": "raster-probe.json",
            "timing": "raster.json",
            "tests": "release-tests.log",
            "depth_check": "windows",
            "comparison": "comparison/index.html",
            "post": "post-window-scores.json",
            "scope": ["whole-local/OPPO-focus-scope.mp4", "group/bmx-trees.mp4", "primary/OPPO-cyclist.mp4"],
            "timings": ["fair-A", "fair-B", "fifty-A", "fifty-B"],
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    d = tidy(summary())
    body = json.dumps(d, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    assert len(body.encode()) <= 300000 and "/root/" not in body
    print("record bytes", len(body.encode()))
    if args.record:
        with (ROOT / "03_实验记录/records" / (HOME.name + ".json")).open("x", encoding="utf-8") as f:
            f.write(body)


if __name__ == "__main__":
    main()
