"""Pool motion diagnostics without mixing exposures, time pairs or priors.

Run after motion_scores, motion_identity, cover_metrics, motion_sequence_scores.
Only aggregate 48 development clips, in pairs. No model, input data or GPU needed.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.ff_video_io import dump

from .motion_scores import paired_summary
from .occlusion_scores import merge_frames
from .stats import compare_sse, db, paired, read

PRIORS = ("vda", "dpL")
ARMS = ("off", "on", "motion_gs", "motion_2d", "stable", "ATB")
REAL = ("dog", "libby", "goat", "blackswan")
METRICS = ("PSNR", "SSIM", "LPIPS", "RM", "FD")


def transferred(rows):
    counts, total, maximum, over1 = np.asarray(rows, dtype=np.int64).T
    return dict(channels=int(counts.sum()), mae255=total.sum() / counts.sum(),
                max255=int(maximum.max()), over1=int(over1.sum()))


def sequence(rows):
    """Equal weight per clip. Report pixel-pooled region scores separately."""
    arms = {}
    for key in ARMS:
        clips = [item["values"][key] for item in rows]
        means = {m: np.mean([v["mean"][m] for v in clips]) for m in METRICS}
        zones = {}
        for area in ("full", "core", "boundary", "background"):
            n, sse = np.sum([v["sse"][area] for v in clips], axis=0)
            zones[area] = db(n, sse)
        for area in ("core", "crossing", "background"):
            obs = [v["temporal"][area] for v in clips]
            total = sum(v["count"] for v in obs)
            for m in ("rm", "fd"):
                zones[f"{area}_{m}"] = sum(v[m] for v in obs) / total if total else None
        arms[key] = {"mean": means, "region": zones}

    def vector(key, metric):
        return [item["values"][key]["mean"][metric] for item in rows]

    pairs = {}
    for left, right in (("motion_gs", "on"), ("stable", "on"), ("stable", "motion_gs"),
                        ("motion_gs", "motion_2d"), ("motion_gs", "ATB"), ("on", "ATB"), ("on", "off")):
        pairs[f"{left}-{right}"] = {
            m: paired(vector(left, m), vector(right, m), tol=1e-7, bootstrap=True) for m in METRICS
        }
    return dict(n=len(rows), arms=arms, differences=pairs)


def measure_transfer(rows):
    direct = [sample for r in rows for sample in r["control"]["three_frames"].values()]
    if len(direct) != 3 * len(rows):
        raise ValueError("Missing frame controls")
    return {
        "archive": transferred([r["control"]["vs_archive"] for r in rows]),
        "three_frames": {k: transferred([v[k] for v in direct]) for k in direct[0]},
    }


def activations(alpha):
    out = {}
    for key, array in alpha.items():
        footprint = array
        delta = np.abs(np.diff(footprint, axis=1))
        out[key] = {
            "clips": len(footprint), "active_clips": int((footprint.max(axis=1) > 0).sum()),
            "frames": int((footprint > 0).sum()), "peak": int(delta.max()),
            "mean_jump": delta.mean(), "mean_peak": delta.max(axis=1).mean(),
            "p95_jump": np.quantile(delta, 0.95),
        }
    return out


def identity(rows, p):
    units = [v for item in rows for frame in item["frames"].values()
             for v in frame[p]["source"].values() if v["mass"] > 0]

    def total(k):
        return sum(v[k] for v in units)

    result = dict(mass=total("mass"), reject=total("reject") / total("mass"))
    for radius in ("one", "good", "four"):
        result[radius] = {
            k: sum(v[radius][k] for v in units) / total(k if "blend" in k else "mass")
            for k in ("present", "top", "blend", "verified_blend")
        }
    return result


def hidden(groups, p):
    result = {}
    for group, rows in groups.items():
        stats = result[group] = {}
        for arm in ("cover", "thin", "line", "motion"):
            items = [f[p]["support"][arm] for r in rows for f in r["frames"].values()]
            sums = {k: sum(v[k] for v in items) for k in items[0]}
            sums.update(frames=len(items), active=sum(v["pixels"] > 0 for v in items))
            if "true" in sums:
                overlap = sums["overlap"]
                sums.update(precision=overlap / sums["pixels"], recall=overlap / sums["true"],
                            iou=overlap / (sums["pixels"] + sums["true"] - overlap))
            stats[arm] = sums

    def array(category, key, which):
        return np.array([np.sum([v[p][category][key][which] for v in r["frames"].values()], axis=0)
                         for r in groups["front"]])

    for category, areas in (("behind", ("alpha", "core", "edge")), ("exposure", ("subject", "far"))):
        result[category] = {}
        for area in areas:
            row = result[category][area] = {}
            ref = array(category, "motion_gs", area)
            keys = ["on", "motion_gs", "recovered", "shuffled"]
            if category == "exposure":
                keys.extend(("subject", "distant"))
            for key in keys:
                pairs = array(category, key, area)
                n, sse = pairs.sum(axis=0)
                row[key] = {"psnr": db(n, sse), "sse": sse, "mass": n, "vs_cover": compare_sse(pairs, ref)}
    return result


def comparisons(folder, codes, p, pairs):
    rows = [merge_frames(read(folder / f"{c}.json")["scores"][p].values()) for c in codes]
    return {
        area: {f"{a}-{b}": paired_summary(rows, area, a, b)["delta"] for a, b in pairs}
        for area in ("weighted", "full", "ob")
    }


def matched(root, codes, p):
    pairs = [
        ("recovered", "on"), ("recovered", "motion_gs"), ("recovered", "shuffled"),
        ("recovered", "push_after"), ("recovered", "fixed_after"),
        ("recovered", "motion_2d_after"), ("motion_gs2_after", "motion_2d2_after"),
        ("recovered", "mono_gs_after"), ("recovered", "motion_fixed_after"),
        ("motion_gs", "no_query"),
    ]
    return comparisons(root / "matched-scores", codes, p, pairs)


def operators(root):
    """Paired all-layer tests on the same surface and counterpart retraining."""
    codes = [f"take-{i:02}" for i in range(48)]
    front = [c for c in codes if read(root / "cover-metrics" / (c + ".json"))["kind"] == "front"]
    pairs = [("recovered", k) for k in ("on", "all_push", "all_push_gated", "all_tangent", "all_fixed")]
    pairs.extend((("reference_lead", "recovered"), ("paired", "plane"), ("paired2", "plane2")))
    return {
        p: {g: comparisons(root / "operators-scores", group, p, pairs)
            for g, group in (("all", codes), ("front", front))}
        for p in PRIORS
    }


def real(root, code):
    old = read(root / "real-motion" / code / "scores.json")
    new = read(root / "sequence-scores" / code / "real.json")
    if old["track"] != new["track"] or old["iou"] != new["iou"]:
        raise ValueError(code)
    out = {"track": old["track"], "iou": np.mean(old["iou"])}
    for area in old["areas"]:
        arm = out[area] = {}
        for k in ("off", "on", "motion_gs", "recovered", "stable", "ATB"):
            candidate = new if k == "stable" else old
            arm[k] = {m: candidate["areas"][area][k][m] for m in ("change", "texture")}
    return out


def visibility_summary(rows, p, jobs):
    """PSNR and RM use their own support sums. Drop pairs outside a subset."""
    arms = {}
    totals = {}
    for key in ARMS:
        def accumulate(clip):
            data = np.array([frame[p]["scores"][key] for frame in clip["frames"]])
            spatial = data[jobs, :2].sum(0)
            valid = [j for j in jobs if j - 1 in jobs]
            return np.r_[spatial, data[valid, 2:].sum(0)]
        total = np.stack([accumulate(x) for x in rows])
        totals[key] = total
        n, err, count, rm = total.sum(0)
        arms[key] = dict(psnr=db(n, err), rm=rm / count if count else None, sse=err)
    pairs = {}
    for a, b in (("motion_gs", "on"), ("stable", "on"), ("stable", "motion_gs"),
                 ("motion_gs", "motion_2d"), ("motion_gs", "ATB"), ("on", "off")):
        x, y = totals[a], totals[b]
        np.testing.assert_array_equal(x[:, [0, 2]], y[:, [0, 2]])
        pairs[f"{a}-{b}"] = compare_sse(x[:, :2], y[:, :2])
    return dict(clips=len(rows), frames=len(jobs), mass=n, pair_mass=count, arms=arms, pairs=pairs)


def matting_summary(rows, p):
    results = {}
    for key in ("motion_gs", "stable", "motion_2d"):
        terms = np.array([[frame[p]["mattes"][key] for frame in v["frames"]] for v in rows])
        est, gt, overlap, error = terms.sum(axis=(0, 1))
        diff = np.diff(terms[:, :, 0] - terms[:, :, 1], axis=1)
        results[key] = {
            "precision": overlap / est, "recall": overlap / gt, "iou": overlap / (est + gt - overlap),
            "soft_error_per_true_pixel": error / gt, "mean_abs_area_change_error": np.abs(diff).mean(),
            "worst_abs_area_change_error": np.abs(diff).max(),
        }
    return results


def continuous_exposure(root, groups, p):
    clips = {c: read(root / "sequence-exposure" / (c + ".json")) for c in groups["all"]}
    if any(r["code"] != c or len(r["frames"]) != 25 or r["rays"] != 256 for c, r in clips.items()):
        raise ValueError("Incomplete exposure audit")
    front = [clips[c] for c in groups["front"]]
    result = {"matte": matting_summary(front, p)}
    for group, codes in groups.items():
        selected = [clips[c] for c in codes]
        indices = list(range(25))
        result[group] = visibility_summary(selected, p, indices)
        result[group + "_other22"] = visibility_summary(selected, p, [j for j in indices if j not in (2, 12, 22)])
    return result


def summarize(root):
    codes = [f"take-{i:02}" for i in range(48)]
    coverage = {c: read(root / "cover-metrics" / (c + ".json")) for c in codes}
    evidence = {c: read(root / "identity" / (c + ".json")) for c in codes}
    front = [c for c in codes if coverage[c]["kind"] == "front"]
    if len(front) != 12 or not all(coverage[k]["kind"] == evidence[k]["kind"] for k in codes):
        raise ValueError("Inconsistent development split")
    groups = {"all": codes, "front": front, "other": [c for c in codes if c not in front]}
    masks = {}
    for c in [*codes, *REAL]:
        with np.load(root / "time-cover" / "alpha" / (c + ".npz")) as f:
            masks[c] = {k: (f[k] > 127).sum(axis=(-2, -1)) for k in ("before", "after")}
    result = {}
    for i, prior in enumerate(PRIORS):
        rows = {c: read(root / "sequence-scores" / c / (prior + ".json")) for c in codes}
        if any(r["code"] != c or r["prior"] != prior for c, r in rows.items()):
            raise ValueError("Mismatched sequence")
        for c, row in rows.items():
            np.testing.assert_array_equal(row["control"]["area"]["motion_gs"], masks[c]["before"][i])
        result[prior] = {
            "sequence": {g: sequence([rows[c] for c in group]) for g, group in groups.items()},
            "transfer": measure_transfer(list(rows.values())),
            "visible": continuous_exposure(root, groups, prior),
            "identity": {g: identity([evidence[c] for c in group], prior) for g, group in groups.items()},
            "support": hidden({g: [coverage[c] for c in groups[g]] for g in ("front", "other")}, prior),
            "matched": matched(root, codes, prior),
            "activation": {
                g: activations({k: np.stack([masks[c][k][i] for c in groups[g]]) for k in ("before", "after")})
                for g in ("front", "other")
            },
        }
    result["real"] = {c: real(root, c) for c in REAL}
    for c in REAL:
        result["real"][c]["activation"] = activations(masks[c])
    return result


def write_comparison(root, report, path):
    """Small offline table. Pair by clip on 25 frames, reusing the pooled exposure CI."""
    keys = ["PSNR", "exposure", "SSIM", "LPIPS", "RM", "FD"]
    output = {}
    for p in PRIORS:
        records = output[p] = {"rows": [], "visible": {}, "sequence": {}}
        for name in ("all", "front", "other"):
            full = report[p]["sequence"][name]["differences"]
            visible = report[p]["visible"][name]["pairs"]
            records["sequence"][name] = {
                pair: {i: [v[k]["mean"], *v[k]["ci95_mean"]] for i, k in enumerate(keys) if k in v}
                for pair, v in full.items()
            }
            records["visible"][name] = {
                pair: {1: [v["pooled"], *v["ci95_pooled"]]} for pair, v in visible.items()
            }
        for i in range(48):
            code = f"take-{i:02}"
            clip = read(root / "sequence-scores" / code / (p + ".json"))
            measures = read(root / "sequence-exposure" / (code + ".json"))
            row = {"code": code, "kind": measures["kind"]}
            for key in ARMS:
                values = clip["values"][key]["mean"].copy()
                total = np.sum([f[p]["scores"][key] for f in measures["frames"]], 0)
                values["exposure"] = db(*total[:2])
                row[key] = [values[k] for k in keys]
            records["rows"].append(row)
    template = Path(__file__).with_name("motion_compare.html").read_text()
    with path.open("x", encoding="utf-8") as file:
        file.write(template.replace("__RUNS__", json.dumps(output, separators=(",", ":"), allow_nan=False)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare", type=Path, help="Also export a self-contained, interactive clip summary")
    p.add_argument("--operators", type=Path, help="Also report the all-layer projection test")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    results = summarize(args.root)
    dump(args.out, results)
    if args.compare:
        write_comparison(args.root, results, args.compare)
    if args.operators:
        dump(args.operators, operators(args.root))
