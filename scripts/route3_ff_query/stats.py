"""Summaries for the B hold-out, fixed-focus clips and synthetic focus pulls.

Keep the units of replication explicit. For B, pool SSE and compare matched
scenes (including both end frames of a scene in the same resampling unit).
For videos, compare clip means and report intensity/edge metrics separately.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
from route3_ff_optics.data import dump

from .inputs import DEST


def read(path):
    return json.loads(path.read_text())


def db(n, err):
    return 10 * np.log10(n / err) if err > 0 and n > 0 else None


def paired(a, b, tol=1.0e-5, bootstrap=False):
    x = np.asarray(a, float) - np.asarray(b, float)
    if x.ndim != 1 or not len(x) or not np.all(np.isfinite(x)):
        raise ValueError(x)
    out = {
        "n": len(x),
        "mean": x.mean(),
        "median": np.median(x),
        "mad0": np.median(abs(x)),
        "greater": int((x > tol).sum()),
        "less": int((x < -tol).sum()),
        "tie": int((abs(x) <= tol).sum()),
    }
    if bootstrap:
        rng = np.random.default_rng(1220)
        sim = x[rng.integers(0, len(x), size=(10000, len(x)))].mean(1)
        out["ci95_mean"] = np.quantile(sim, [0.025, 0.975]).tolist()
    return out


def compare_sse(a, b):
    """Pooled PSNR contrast, percentile CI and influence of any single scene."""
    if not np.array_equal(a[:, 0], b[:, 0]):
        raise ValueError("Unmatched pixels")
    ok = (a[:, 0] > 0) & (a[:, 1] > 0) & (b[:, 1] > 0)
    x = np.column_stack((a[ok, 1], b[ok, 1]))
    if not len(x):
        return None
    total = x.sum(0)

    def gain(z):
        return 10 * np.log10(z[..., 1] / z[..., 0])

    p = paired(gain(x), 0.0, tol=1.0e-4)
    sample = np.random.default_rng(1220).integers(0, len(x), size=(10000, len(x)))
    p["pooled"] = gain(total)
    p["ci95_pooled"] = np.quantile(gain(x[sample].sum(1)), [0.025, 0.975]).tolist()
    if len(x) > 1:
        influence = gain(total - x)
        p["loo"] = [influence.min(), influence.max()]
    return p


def by_scene(rows, key, region):
    data = defaultdict(lambda: np.zeros(2, dtype="d"))
    for row in rows:
        r = row["results"][key]
        if region in ("near", "far"):
            j = int(region == "far")
            support = r["observed"]
            unit = [support["n"][j], support["sse"][j]]
        elif region == "backing":
            unit = [r[region]["n"], r[region]["sse"]]
        else:
            indices = {"n_edge": [0, 1], "f_edge": [2, 3], "f14": [0, 2], "f2": [1, 3]}.get(
                region, range(4)
            )
            target = r["edge" if "edge" in region else "all"]
            unit = [target["n"] * len(indices), sum(target["sse"][j] for j in indices)]
        data[row["name"]] += unit
    return {k: data[k] for k in sorted(data)}


def participation(rows, key):
    blocks = [r["results"][key]["rays"] for r in rows]

    def stats(pts):
        n = sum(s["n"] for s in pts)
        return {
            "rays": n,
            **{
                dest: sum(s[term] for s in pts) / n if n else None
                for dest, term in [("weight", "sum"), ("wt_gt_001", "active"), ("fg_error", "fg_mae_sum")]
            },
        }

    return {
        focus: {region: stats([a[i][region] for a in blocks]) for region in blocks[0][i]}
        for i, focus in enumerate(["near", "far"])
    }


def experiment(key, comparisons=()):
    batch = read(DEST / "static" / key / "scores.json")
    rows = batch["rows"]
    if len({r["name"] for r in rows}) != 30:
        raise ValueError(key)
    summary = {}
    per_scene = {}
    regions = ("all", "edge", "near", "far", "n_edge", "f_edge", "f14", "f2", "backing")
    for arm, values in rows[0]["results"].items():
        geometry = {region: by_scene(rows, arm, region) for region in regions}
        per_scene[arm] = {k: np.array(list(v.values())) for k, v in geometry.items()}
        numbers = {k: db(*array.sum(0)) for k, array in per_scene[arm].items()}
        if arm in batch["summary"]:
            for region, v in batch["summary"][arm].items():
                if region in numbers:
                    np.testing.assert_allclose(numbers[region], v, rtol=1.0e-7)
        if "rays" in values:
            numbers["directions"] = participation(rows, arm)
        pin = "zero" if "zero" in values else "zero_byte_max"
        if pin in values:
            numbers["closed"] = max(row["results"][arm][pin] for row in rows)
        if "directions" in values:
            from .angular import aggregate

            numbers["angular"] = aggregate(rows, arm)
        summary[arm] = numbers
    diff = {}
    for x, y in comparisons:
        diff[x + " minus " + y] = {
            r: compare_sse(per_scene[x][r], per_scene[y][r]) for r in ("all", "edge", "near", "far")
        }
    return {"metrics": summary, "paired": diff}


def static():
    return {
        k: experiment(k, pairs)
        for k, pairs in {
            "links": [
                ("coherent", b) for b in ("base", "push_joint", "local_joint", "coherent:base_tangent")
            ],
            "links17": [("coherent17", b) for b in ("base17", "push17", "coherent17:shuffle")],
            "coherent-v1": [
                ("coherent", b) for b in ("coherent:shuffle", "coherent:color", "coherent:update")
            ],
            "angles": [
                ("polar", k)
                for k in ("polish", "polar-push", "polar-local", "polar:uniform", "polar:isotropic")
            ]
            + [("polar-push", "polish-push"), ("polar-local", "polish-local")],
            "covariance": [
                (base, base + ":" + op)
                for base in ("coherent", "coherent17")
                for op in ("base_isotropic", "base_tangent", "base_push_gated")
            ],
            "oblique-safe": [
                ("slant", k)
                for k in (
                    "slant:adaptive",
                    "slant:reversed",
                    "slant:isotropic",
                    "slant:push_gated",
                    "polar",
                )
            ],
            "protected": [("coherent:protected", "coherent"), ("coherent17:protected", "coherent17")],
            "only-dp": [("query", "base")],
            "only-dpL": [("query", "base")],
            "bank": [("coherent", k) for k in ("legacyQ", "midQ", "colorQ", "local_joint")],
            "reduction": [
                ("coherent", "uniform"),
                ("coherent", "coherent:uniform"),
                ("coherent17", "local17"),
            ],
            "polished": [
                ("polish", k)
                for k in [
                    "polish-push",
                    "polish-local",
                    "polish:uniform",
                    "polish:self",
                    "polish:isotropic",
                ]
            ],
            "updates": [("update", "update:merged")],
            "endpoints": [
                ("query", "base"),
                ("query17", "base17"),
                ("query", "independent_push"),
                ("query17", "independent_push17"),
            ],
            "joint-full": [
                ("spatial", "spatial:" + k) for k in ("self", "shuffle", "update", "color", "isotropic")
            ],
            "joint-compare": [("spatial", k) for k in ("local", "planar", "offset", "tangent", "flat")],
            "swap": [(k, "vda:vda") for k in ("vda:dp", "vda:aligned", "vda:mix")],
            "retrained": [("dp:dp", "vda:vda"), ("mix:mix", "vda:vda")],
            "combo": [(k, "vda-query") for k in ("dp-query", "aligned-query", "mix-query")],
            "dp-cross": [
                ("dp-sourceDP", "vda-sourceVDA"),
                ("dp-sourceDP", "dp-base"),
                ("dp-sourceDP", "dp-sourceVDA"),
            ],
        }.items()
    }


def video_rows(groups):
    rows = defaultdict(dict)
    names = None
    for group in groups:
        seq = sorted((DEST / "metrics" / group).glob("*.json"))
        if not seq:
            raise FileNotFoundError(group)
        if names is not None and names != [p.stem for p in seq]:
            raise ValueError(group)
        names = [p.stem for p in seq]
        for path in seq:
            r = read(path)
            if r["code"] != path.stem:
                raise ValueError(path)
            for k, row in r["values"].items():
                if k in rows and path.stem in rows[k]:
                    raise ValueError((group, k))
                rows[k][path.stem] = row
    return rows


def with_extra_flow(rows):
    """Fill completed auxiliary FD columns for display, leaving archived data unchanged."""
    groups = {}
    for method, clips in rows.items():
        source = DEST / "extra-flow" / method
        groups[method] = clips
        if not (source / "mean.json").exists():
            continue
        if len(clips) != 48 or any("FD" in x["mean"] for x in clips.values()):
            raise ValueError(method)
        merged = {}
        for k, row in clips.items():
            extra = read(source / (k + ".json"))
            if extra["code"] != k or extra["arm"] != method or len(extra["pair_fd"]) != 24:
                raise ValueError(k)
            np.testing.assert_allclose(np.mean(extra["pair_fd"]), extra["FD"], atol=1.0e-6, rtol=1.0e-5)
            merged[k] = {**row, "mean": {**row["mean"], "FD": extra["FD"]}, "pair_fd": extra["pair_fd"]}
        np.testing.assert_allclose(
            read(source / "mean.json")["mean"], np.mean([r["mean"]["FD"] for r in merged.values()])
        )
        groups[method] = merged
    return groups


def video_summary(allrows, select=None, comparisons=()):
    values = {}
    metrics = {}
    for key, rows in allrows.items():
        ids = sorted(rows) if select is None else list(select)
        selected = [rows[name] for name in ids]
        fields = selected[0]["mean"]
        data = {tag: np.array([r["mean"][tag] for r in selected]) for tag in fields}
        metrics[key] = data
        means = {tag: x.mean() for tag, x in data.items()}
        regions = {m: db(*np.sum([r["sse"][m] for r in selected], 0)) for m in selected[0]["sse"]}
        temporal = {}
        for area in selected[0]["temporal"]:
            q = [r["temporal"][area] for r in selected]
            n = sum(v["count"] for v in q)
            temporal[area] = {
                "pixels": n,
                **{k: sum(v[k] for v in q) / n if n else None for k in q[0] if k != "count"},
            }
        values[key] = {"n": len(ids), "mean": means, "pooled": regions, "temporal": temporal}
    pairs = {}
    for a, b in comparisons:
        pairs[a + " minus " + b] = {
            m: paired(x, metrics[b][m], tol=(1e-5 if m == "PSNR" else 1e-8), bootstrap=True)
            for m, x in metrics[a].items()
            if m in metrics[b]
        }
    return {"metrics": values, "paired": pairs}


def pulls(groups, subset=None, comparisons=()):
    values = {}
    full = {}
    sequence = None
    for name in groups:
        files = sorted((DEST / "pulls" / name).glob("*.json"))
        ids = [p.stem for p in files if subset is None or p.stem in subset]
        if sequence is None:
            sequence = ids
        if not ids or ids != sequence:
            raise ValueError(name)
        clips = [read(p) for p in files if p.stem in ids]
        arms = clips[0]["args"]["arms"]
        for row in clips:
            assert row["args"]["arms"] == arms
        suffix = "" if clips[0]["args"]["prior"] == "vda" else "-" + clips[0]["args"]["prior"]
        for i, arm in enumerate(arms):
            k = arm + ("-two" if clips[0]["args"].get("binary") else "") + suffix
            if k in values:
                raise ValueError(k)
            pooled = {}
            for area in clips[0]["totals"]:
                sums = np.sum([x["totals"][area] for x in clips], 0)
                s, t = np.split(sums, 2)
                pooled[area] = [db(s[0], s[i + 1]), 255 * t[i + 1] / t[0] if t[0] else None]
            full[k] = {r: np.array([z["scores"][r][arm] for z in clips]) for r in ("full", "edge")}
            values[k] = {
                "n": len(ids),
                "pooled": pooled,
                "mean": {r: v.mean(0).tolist() for r, v in full[k].items()},
            }
    return {
        "metrics": values,
        "paired": {
            a + " minus " + b: {
                r: paired(full[a][r][:, 0], full[b][r][:, 0], bootstrap=True) for r in ("full", "edge")
            }
            for a, b in comparisons
        },
    }


def proxy_groups(part, base="ATB"):
    rows = [read(p) for p in sorted((DEST / "proxy" / "regional" / part).glob("*.json"))]
    expected = 20 if part == "batch20" else 200
    if len(rows) != expected:
        raise ValueError((part, len(rows)))

    def summary(items):
        detail = {}
        for key in rows[0]["scores"]:
            selected = [v["scores"][key] for v in items]
            agg = {reg: np.array([r["sums"][reg] for r in selected], float) for reg in selected[0]["sums"]}
            dbs = {
                reg: db(3 * 255**2 * n, sse) for reg, (n, sse) in ((k, a.sum(0)) for k, a in agg.items())
            }
            values = [r["psnr"]["full"] for r in selected]
            vs = paired(values, [row["scores"][base]["psnr"]["full"] for row in items], bootstrap=True)
            detail[key] = {
                "n": len(items),
                "pooled": dbs,
                "rm": np.mean([r["rm"] for r in selected]),
                "mean": np.mean(values),
                "noncentral": np.mean([r["psnr"]["noncentral"] for r in selected]),
                "mean_boundary": np.mean([r["psnr"]["boundary"] for r in selected]),
                "vs": vs,
                "reference": base,
            }
        return detail

    result = {"all": summary(rows)}
    if expected == 200:
        for k in (4, 8, 16, 32):
            result[f"k{k}"] = summary([r for r in rows if r["k"] == k])
        result["only_central_before"] = summary([r for r in rows if not r["previous_video"]])
        result["previous"] = summary([r for r in rows if r["previous_video"]])
    return result


def rack_reference():
    earlier = DEST.parent / "route3-ff-rack-2026-12-17/quality"
    rows = [read(p) for p in sorted(earlier.glob("*-areas.json"))]
    if len(rows) != 27:
        raise ValueError(len(rows))
    methods = rows[0]["keys"]
    if not all(x["keys"] == methods for x in rows):
        raise ValueError("Inconsistent archived arms")
    ref = {}
    for k in ("ATB", "auto"):
        pooled = {}
        average = {}
        i = methods.index(k)
        for field in ("full", "edge"):
            a, b = np.split(np.sum([z["totals"][field] for z in rows], 0), 2)
            pooled[field] = [db(a[0], a[1 + i]), 255 * b[1 + i] / b[0] if b[0] else None]
            average[field] = np.mean([r["zones"][field][k] for r in rows], 0).tolist()
        ref[k] = {"n": len(rows), "pooled": pooled, "mean": average}
    return ref


def davis_metrics(arms):
    home = DEST / "davis" / "metrics"
    earlier = DEST.parent / "davis-baselines-20260929" / "any2bokeh" / "evaluation" / "scores"
    names = [x.stem for x in sorted(earlier.glob("*.json"))]
    if len(names) != 50:
        raise ValueError(names)
    stats = {}
    baseline = None
    for arm in ["ATB", *arms]:
        source = earlier if arm == "ATB" else home / "vepi" / arm
        by_video = [read(source / (name + ".json")) for name in names]
        m = np.array([r["VEPI_public_mp4"] for r in by_video])
        p = np.array([r["VEPI_png"] for r in by_video])
        if baseline is None:
            baseline = m
        stats[arm] = {
            "vepi_mp4": m.mean(),
            "vepi_png": p.mean(),
            "vs_atb": paired(m, baseline, bootstrap=True),
        }
    for sub in ["legacy" if "legacy" in arms else "", "-".join(k for k in arms if k != "legacy")]:
        if not sub:
            continue
        region = [read(home / "regional" / sub / (name + ".json")) for name in names]
        iou = np.array([np.mean(r["iou"]) for r in region])
        for key in region[0]["areas"]["core"]:
            result = {}
            for area in region[0]["areas"]:
                records = [v["areas"][area][key] for v in region]
                valid = [v for v in records if v["pairs"] > 0 and v["pixels"] > 0]
                result[area] = {
                    "n": len(valid),
                    "texture": np.mean([x["texture"] for x in valid]),
                    "change": np.mean([x["change"] for x in valid]),
                }
            stats[key]["diagnostic"] = result
            if key != "ATB":
                stats[key].update(
                    mean_iou=iou.mean(), median_iou=np.median(iou), lost=int((iou < 0.1).sum())
                )
    return stats


def cam_metrics():
    out = {}
    for scene in ("cat", "plant"):
        rows = [read(DEST / "camvfx" / f"{scene}-{j:02}" / "render-32/scores.json") for j in (0, 16, 33)]
        output = {}
        for region in rows[0]:
            output[region] = {}
            for key in rows[0][region]:
                vals = [v[region][key] for v in rows if v[region][key]["n"]]
                n = sum(v["n"] for v in vals)
                output[region][key] = {
                    "n": n,
                    "psnr": db(n, sum(v["sse"] for v in vals)),
                    "mean_rm": float(np.mean([v["rm"] for v in vals])) if vals else None,
                }
        out[scene] = output
    return out


def diagnostics():
    selections = {}
    for row in sorted((DEST / "fixed").glob("*")):
        if not row.is_dir():
            continue
        q = {v: read(row / (v + ".json")) for v in ("vda", "dp", "request-vda", "request-dp", "mix")}
        selections[row.name] = {
            k: [v["request"], v["radius"], v["k"], v["used"], v["iou"]] for k, v in q.items()
        }
    out = {}
    for k in ("vda", "dp", "mix", "request-vda", "request-dp"):
        error = np.array([m[k][1] - m["request-vda"][0] for m in selections.values()])
        out[k] = {
            "mae": np.mean(abs(error)),
            "bias": np.mean(error),
            "median_abs": np.median(abs(error)),
            "percentile_abs90": np.quantile(abs(error), 0.9),
        }
    return out


def size_profile():
    info = {}
    for path in sorted((DEST / "priors").glob("*/profile.json")):
        row = read(path)
        t = np.array([z["seconds"] for z in row["repeats"]])
        if len(t) != 3 or row["clip"] != "sequence-00":
            raise ValueError(path)
        info[path.parent.name] = {
            "probe": row["clip"],
            "device": row["device"],
            "frames": row["frames"],
            "parameters": row["model"]["parameters"],
            "input_hw": row["repeats"][0]["inference_hw"],
            "peak_allocated_gib": max(s["peak_allocated_gib"] for s in row["repeats"]),
            "peak_reserved_gib": max(s["peak_reserved_gib"] for s in row["repeats"]),
            "median_ms_per_frame": float(np.median(t) * 1000 / row["frames"]),
            "elapsed_s": t.tolist(),
            "vs_cache_max": row["vs_cache_max"],
            "repeat_max": max(v["max_byte_delta"] for v in row["repeats"]),
        }
    rows = video_rows(["fixed", "request", "sizes"])
    methods = sorted(k for k in info if k in rows)
    if not {"dp", "vda", "dpS", "dpB", "dpL", "dp518"}.issubset(methods):
        raise ValueError(methods)
    names = [tag + k for k in methods for tag in ("", "request-")]
    comparisons = [
        (n, target)
        for target in ("vda", "request-vda")
        for n in names
        if n.startswith("request-") == target.startswith("request-") and target != n
    ]
    comparisons.extend([("dp518", "dp"), ("request-dp518", "request-dp")])
    return {"timings": info, "quality": video_summary({k: rows[k] for k in names}, comparisons=comparisons)}


def window_diagnostics():
    measures = video_rows(["large", "stitched", "more"])
    method = "point-dpStable-query"
    rival = "point-dpL-query"
    names = sorted(measures[method])
    if len(names) != 48 or sorted(measures[rival]) != names:
        raise ValueError("Expected the same 48 clips for both depth windows")
    same = {k: measures[k] for k in (method, rival, "point-dpStable-rack", "point-dpL-rack", "mv")}
    overall = video_summary(
        same,
        comparisons=[
            (method, rival),
            (method, "mv"),
            (method, "point-dpStable-rack"),
            ("point-dpStable-rack", "point-dpL-rack"),
        ],
    )
    overall["without_19"] = {
        name: row["mean"]
        for name, row in video_summary(same, select=[k for k in names if k != "take-19"])["metrics"].items()
    }
    values = []
    seen = {}
    for name in names:
        d = DEST / "more" / name
        w = read(d / "dpStable.json")
        with np.load(d / "camera-dpL.npz") as z:
            q = z["q"]
        with np.load(d / "camera-dpStable.npz") as z:
            stable = z["q"]

        def rate(a):
            return ((a == 0) | (a == 255)).mean((1, 2))

        before, after = rate(q), rate(stable)
        if not np.isclose(w["clipped_after"], after.mean()):
            raise ValueError(name)
        values.append([w["ratio"], before.mean(), after.mean(), w["max_byte"]])
        if name in ("take-19", "take-46", "take-35"):
            seen[name] = {
                "scale": w["ratio"],
                "p10": w["p10"],
                "p90": w["p90"],
                "clipped": [before.mean(), after.mean()],
                "frame17": [before[16], after[16]],
                "arms": {
                    k: {"mean": same[k][name]["mean"], "fd_13_14": same[k][name]["pair_fd"][12]}
                    for k in ("mv", rival, method)
                },
            }
    a = np.asarray(values)
    return {
        "overlap_frames": [10, 16],
        "crossfade": [13, 16],
        "ratio_p10_p50_p90": np.quantile(a[:, 0], [0.1, 0.5, 0.9]).tolist(),
        "max_native_byte_difference": int(a[:, 3].max()),
        "mean_saturation": a[:, 1:3].mean(0).tolist(),
        "decreased_saturation": int((a[:, 2] < a[:, 1]).sum()),
        "examples": seen,
        **overall,
    }


def multi_videos():
    rows = video_rows(["more", "semantic", "clustered"])
    decision = read(DEST / "guard-more.json")
    select = ("cluster-vda-query", "cluster-vda-rack", "rgb-vda-query", "rgb-vda-rack", "mv", "auto")
    results = {m: rows[m] for m in select}
    for arm in ("query", "rack"):
        results["consistent-" + arm] = {
            k: rows[("cluster" if v["use_expanded"] else "rgb") + "-vda-" + arm][k]
            for k, v in decision.items()
        }
    return video_summary(
        results,
        comparisons=[
            ("cluster-vda-query", "rgb-vda-query"),
            ("cluster-vda-query", "cluster-vda-rack"),
            ("cluster-vda-query", "mv"),
            ("consistent-query", "rgb-vda-query"),
            ("consistent-query", "mv"),
        ],
    )


def stratified_optics():
    rows = {
        k: read(DEST / "static" / k / "scores.json")["rows"]
        for k in ("links", "links17", "joint-compare", "covariance")
    }
    meta = {r["name"]: r["meta"] for r in rows["links"]}
    grouping = {
        cat: sorted(k for k, v in meta.items() if v["category"] == cat)
        for cat in sorted({v["category"] for v in meta.values()})
    }
    sorted_scenes = sorted(meta, key=lambda k: meta[k]["strength"])
    grouping.update(small=sorted_scenes[:10], medium=sorted_scenes[10:20], large=sorted_scenes[20:])
    cache = {}
    for k, table in rows.items():
        assert sorted(r["name"] for r in table) == sorted(meta)
        cache[k] = {
            arm: {name: by_scene(table, arm, name) for name in ("edge", "all", "near", "far")}
            for arm in table[0]["results"]
        }
    out = {}
    for key, names in grouping.items():
        block = {
            "n": len(names),
            "strength_px": [
                min(meta[n]["strength"] for n in names),
                max(meta[n]["strength"] for n in names),
            ],
            "effects": {},
        }
        for g, a, b in [
            ("links", "coherent", "base"),
            ("links17", "coherent17", "base17"),
            ("links", "coherent", "local_joint"),
            ("links", "coherent", "push_joint"),
            ("links17", "coherent17", "push17"),
            ("joint-compare", "spatial", "planar"),
            ("covariance", "coherent", "coherent:base_isotropic"),
            ("covariance", "coherent17", "coherent17:base_isotropic"),
        ]:
            measured = {}
            for tag in ("all", "edge", "near", "far"):
                x = np.array([[cache[g][arm][tag][k] for arm in (a, b)] for k in names])
                if not np.array_equal(x[:, 0, 0], x[:, 1, 0]):
                    raise ValueError(tag)
                y = x[x[:, 0, 0] > 0, :, 1]
                if len(y):
                    measured[tag] = float(10 * np.log10(y[:, 1].sum() / y[:, 0].sum()))
            block["effects"][a + " minus " + b] = measured
        out[key] = block
    return out


def part(name):
    if name == "surface_groups":
        return stratified_optics()
    if name == "multiple":
        return multi_videos()
    if name == "window":
        return window_diagnostics()
    if name == "davis_cluster":
        return davis_metrics(["cluster"])
    if name == "consensus":
        return {
            "synthetic": pulls(
                ["main", "motion27", "consensus"],
                comparisons=[("mv-check", v) for v in ["auto", "mv", "mv-half"]],
            ),
            "real": read(DEST / "real-rack" / "consensus-diagnostics.json"),
        }
    if name == "unified":
        return experiment(
            "union",
            [
                (a, b)
                for a, b in [
                    ("unionQ", "coherent"),
                    ("unionQ", "legacyQ"),
                    ("unionQ", "unionQ:set_long"),
                    ("unionQ", "unionQ:set_legacy"),
                    ("coherent:set_union", "coherent"),
                    ("unionQ", "unionQ:uniform"),
                ]
            ],
        )
    if name == "large":
        fixed = video_rows(["sizes", "large-fixed", "fixed", "request", "fixed-atb"])
        comparisons = [
            ("dpL", "ATB-dpL"),
            ("request-dpL", "ATB-request-dpL"),
            ("ATB-dpL", "ATB"),
            ("ATB-request-dpL", "ATB-request-vda"),
        ]
        more = video_rows(["more", "large", "large-ATB"])
        comparisons2 = [
            ("point-dpL-query", "point-dpL-rack"),
            ("point-dpL-query", "mv"),
            ("point-dpL-query", "ATB-dpL"),
            ("point-dpL-rack", "ATB-dpL"),
            ("point-dpL-rack", "auto"),
            ("point-dpL-rack", "auto-dp"),
            ("ATB-dpL", "ATB-vda"),
        ]
        return {
            "fixed": video_summary(
                {k: fixed[k] for k in sorted({a for p in comparisons for a in p})}, comparisons=comparisons
            ),
            "more": video_summary(more, comparisons=comparisons2),
        }
    if name == "davis_auto":
        return davis_metrics(["automatic"])
    if name == "seed":
        groups = {}
        for g in ("extra", "davis"):
            for v in ("vda", "dp"):
                groups[g + "-" + v] = read(DEST / "davis" / "metrics" / "seeds" / (g + "-" + v + ".json"))[
                    "summary"
                ]
        return groups
    if name == "automatic":
        pair = [("rgb-vda-query", "mv"), ("rgb-vda-rack", "auto"), ("rgb-vda-query", "rgb-vda-rack")]
        keys = ["more", "semantic"]
        if len(list((DEST / "metrics" / "point").glob("*.json"))) == 48:
            keys.append("point")
            pair.extend([("point-dp-query", "mv"), ("point-dp-query", "auto-dp")])
        if len(list((DEST / "metrics" / "semdp").glob("*.json"))) == 48:
            keys.append("semdp")
            pair.extend([("rgb-dp-query", "rgb-vda-query"), ("rgb-dp-query", "rgb-dp-rack")])
        return video_summary(video_rows(keys), comparisons=pair)
    if name == "sizes":
        return size_profile()
    if name == "static":
        return static()
    if name == "proxy":
        return {
            "primary": proxy_groups("primary"),
            "extra": proxy_groups("controlled", "ordered"),
            "partial": proxy_groups("batch20", "ordered"),
            "video": video_summary(video_rows(["proxy"]), comparisons=[("ordered", "ATB")]),
        }
    if name == "fixed":
        conditions = video_rows(["fixed", "request", "fixed-atb"])
        return dict(
            camera_stats=diagnostics(),
            **video_summary(
                conditions,
                comparisons=[
                    ("vda", "ATB"),
                    ("dp", "ATB-dp"),
                    ("dp", "vda"),
                    ("ATB-dp", "ATB"),
                    ("mix", "vda"),
                    ("request-vda", "ATB-request-vda"),
                    ("request-dp", "ATB-request-dp"),
                    ("request-dp", "request-vda"),
                    ("ATB-request-dp", "ATB-request-vda"),
                ],
            ),
        )
    if name == "rack":
        table = pulls(
            [
                "main",
                "motion27",
                "matched27",
                "protected27",
                "original-ord",
                "original-depth",
                "original-two",
            ],
            comparisons=[
                ("mv", "auto"),
                ("mv", "mv-uniform"),
                ("mv", "mv:push"),
                ("mv", "mvbilinear:push"),
                ("mv", "mvequal-uniform"),
                ("mv", "mv-shuffled"),
                ("mv-protected", "mv"),
                ("light", "auto"),
                ("light", "lightPull"),
                ("light", "lightStill"),
                ("light-dp", "light"),
            ],
        )
        old = rack_reference()
        for area in ("full", "edge"):
            np.testing.assert_allclose(
                old["auto"]["mean"][area], table["metrics"]["auto"]["mean"][area], atol=0.0001
            )
        table["metrics"]["ATB"] = old["ATB"]
        return table
    if name == "more":
        from .defocus import summary

        methods = video_rows(["more"])
        kinds = read(DEST / "more" / "plan.json")
        compare = [
            ("mv", "auto"),
            ("mv", "ATB-vda"),
            ("auto", "ATB-vda"),
            ("auto-dp", "ATB-dp"),
            ("auto-dp", "auto"),
            ("ATB-dp", "ATB-vda"),
            ("mv", "mv-push"),
            ("mv", "mv-uniform"),
        ]
        group = [
            "additional",
            "additional-dp",
            "additional-mix",
            "matched48",
            "more-ord",
            "more-depth",
            "more-two",
        ]
        out = {
            "input": summary(),
            "main": video_summary(methods, comparisons=compare),
            "all": pulls(
                group,
                comparisons=[
                    ("mv", "auto"),
                    ("mv", "mv:push"),
                    ("mv", "mvbilinear:push"),
                    ("mv", "mvequal-uniform"),
                    ("mv", "mv-shuffled"),
                    ("mv", "mv-uniform"),
                    ("light", "auto"),
                    ("light", "lightPull"),
                    ("light", "lightStill"),
                    ("light-dp", "light"),
                ],
            ),
        }
        for k in sorted({r["kind"] for r in kinds}):
            keys = [u["code"] for u in kinds if u["kind"] == k]
            out[k] = {"scores": video_summary(methods, select=keys), "pulls": pulls(group, subset=keys)}
        return out
    if name == "davis":
        return davis_metrics(["legacy", "guided", "vda", "dp", "tracked", "trackedQ", "trackedPush"])
    if name == "camvfx":
        return cam_metrics()
    raise ValueError(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "names",
        nargs="+",
        choices=[
            "static",
            "proxy",
            "fixed",
            "rack",
            "more",
            "davis",
            "camvfx",
            "sizes",
            "automatic",
            "seed",
            "unified",
            "consensus",
            "large",
            "davis_auto",
            "surface_groups",
            "davis_cluster",
            "multiple",
            "window",
        ],
    )
    for name in parser.parse_args().names:
        obj = part(name)
        path = DEST / "statistics" / (name + ".json")
        dump(path, obj)
        print(name, path.stat().st_size)
