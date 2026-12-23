"""Paired statistics of the near-sheet geometry interventions. No frame tables in Git."""

import argparse
import json
from pathlib import Path

import numpy as np

from .motion_variants import PRIORS
from .stats import paired, read
from .surface_summary import once, rounded

ID = "route3-near-distance-2026-12-23"
PUBLIC = "VEPI_public_mp4"
N = {"synth": 48, "dynamic": 24, "real": 50, "extra": 40}


def compare(rows):
    a, b = np.asarray(rows).T
    return dict(a=a.mean(), b=b.mean(), **paired(a, b, tol=1.0e-7, bootstrap=True))


def scores(root, method, group):
    if group == "dynamic":
        base = root / "native" / method
        info = read(base / "scores/summary.json")
    else:
        base = root / method / group
        data = root / (method + "-scores") / group
    files = sorted(base.glob("*/" + ("done.json" if group == "dynamic" else "ready.json")))
    if len(files) != N[group]:
        raise ValueError((method, group, len(files)))
    entries = [read(f) for f in files]
    arms = entries[0]["arms"]
    assert all(t["frames"] == 25 and t["arms"] == arms for t in entries)
    result = dict(
        n=len(files),
        checks=0 if method == "missing" else sum(t["checks"] for t in entries),
        zero_max=max(t["pin_max"] for t in entries),
        baseline_max=max(t["reference_max"] for t in entries),
    )
    names = [x["clip"] for x in entries]
    for p in PRIORS:
        methods = {}
        for key in arms:
            counts = {x["clip"]: x["changes"][p][key] for x in entries if x["changes"][p][key]}
            val = {}
            if group == "dynamic":
                clips = info[p]["clips"]
                assert sorted(clips) == names
                for lens in ("hold", "pull"):
                    db = compare([[clips[k][lens][j]["clip_db"] for j in (key, "base")] for k in names])
                    groups = {}
                    for g in ("all", "swap", "stagger", "behind"):
                        block = info[p][g][lens]
                        groups[g] = {
                            m: block[key][m] - block["base"][m]
                            for m in ("clip_db", "pole", "intersection", "exchange")
                            if block[key][m] is not None
                        }
                    val[lens] = dict(db=db, by_group=groups)
                if method == "event":
                    val["changes"] = {
                        k: [counts[k], *[clips[k][g][key]["difference"] for g in ("hold", "pull")]]
                        for k in counts
                    }
            elif group == "synth":
                records = [read(data / (k + ".json"))[key][p] for k in names]
                assert all(
                    t["changed_frames"] == counts.get(k, 0) for t, k in zip(records, names, strict=True)
                )
                delta = compare([[v[t]["mean"]["PSNR"] for t in ("after", "before")] for v in records])
                m = read(data / "summary.json")[key][p]
                np.testing.assert_allclose(delta["a"], m["all"]["after"]["PSNR"])
                val["pull"] = dict(
                    db=delta,
                    by_group={
                        g: {
                            a: m[g]["after"][a] - m[g]["before"][a]
                            for a in ("PSNR", "SSIM", "LPIPS", "FD", "RM", "pooled_boundary", "visible")
                        }
                        for g in ("all", "front", "other")
                    },
                )
                if counts:
                    val["changes"] = {
                        k: [counts[k], v["after"]["mean"]["PSNR"] - v["before"]["mean"]["PSNR"]]
                        for k, v in zip(names, records)
                        if k in counts
                    }
            else:
                seq = [
                    read(data / p / (k + ".json"))["arms"]
                    if group == "extra"
                    else read(data / (k + ".json"))[p]
                    for k in names
                ]
                for m in (PUBLIC, "boundary_change"):
                    val[m] = compare([[r[key][m], r["base"][m]] for r in seq])
                if group == "extra":
                    val["without_shooting"] = compare(
                        [[r[key][PUBLIC], r["base"][PUBLIC]] for k, r in zip(names, seq) if k != "shooting"]
                    )
                if counts:
                    val["changes"] = {
                        k: [
                            counts[k],
                            r[key][PUBLIC] - r["base"][PUBLIC],
                            r[key]["boundary_change"] - r["base"]["boundary_change"],
                        ]
                        for k, r in zip(names, seq)
                        if k in counts
                    }
            methods[key] = dict(clips=len(counts), frames=sum(counts.values()), **val)
        result[p] = methods
    return result


def fixed_cases(root):
    refs = [read(f) for f in sorted((root / "ambiguity").glob("*/results.json"))]
    assert len(refs) == 12
    results = {}
    for p in PRIORS:
        results[p] = {}
        for g in refs[0]["means"][p]:
            values = [r["means"][p][g] for r in refs]
            results[p][g] = {
                k: compare([[u[k], u["base"]] for u in values]) for k in values[0] if k != "base"
            }
    return dict(
        gaps=results,
        per_clip_sensor_match=True,
        check_max=np.max([r["maximum_difference"] for r in refs], 0).tolist(),
        ceiling_two_labels_mean_mse_db=float(
            np.mean([-10 * np.log10(np.mean([f["mse_between"] for f in r["frames"]]) / 4) for r in refs])
        ),
        limit="For each pair of equally likely targets the conditional minimum mean MSE is one quarter of the squared distance between the targets. Only for this fixed-composite generator.",
    )


def assemble(root):
    bundle = {
        name: {g: scores(root, name, g) for g in groups}
        for name, groups in {
            "distance": N,
            "contact": ("synth", "dynamic", "extra"),
            "missing": ("extra",),
            "event": N,
        }.items()
    }
    rope = {
        tag: read(root / (tag + "-rope.json"))["summary"]
        for tag in ("distance", "shape", "contact", "missing", "event")
    }
    for p in PRIORS:
        for r in rope.values():
            assert r[p]["base"] == rope["distance"][p]["base"]
    counts = read(root / "shape/extra/shooting/ready.json")
    assert not counts["reference_max"] and not counts["pin_max"]
    output = {p: read(root / f"public/shooting-{p}/run.json") for p in PRIORS}
    return dict(
        id=ID,
        original="2c92ba5",
        protocol={
            "sets": N,
            "frames": 25,
            "rays": 32,
            "pixels": [1024, 576],
            "prior": PRIORS,
            "independent_test": False,
            "real": "50 old controls from prior step benchmark, before the latest 3 subject switches. Never pool with new 40 in this analysis.",
            "extra": "40 additional DAVIS controls with VDA linked tracking and separate focal request per prior.",
            "dynamic": "24 moving scenes, fixed hold and a pull from the same observation. PSNR within clip by total SSE, then video means.",
            "synth": "Earlier 48 pulls, including 12 foreground-post films with a common normalized gap of 0.75.",
            "contact": "Pixel support above 0.9 near opacity. Fraction within the subject 5th to 95th percentile. Reciprocal flow within 1.5px, RGB error below 25.5. Require two supporting source times. Missing uses single frame if less than half of the core mass has at least two matches.",
            "event": "At least three detections, two matched switches, nonnegative median guide lead and >=3 px excess at a canonical setting. No extension of missing occluders. Strict reciprocal correspondences vs combined with region matching. Width bounded by 1/3 of the separation subject to the network floor.",
            "commands": "Deployment uses actual aspect and automatic focus normalization. The fixed comparisons stretch the 4 non-16:9 clips and use a nominal K=16.",
            "validation": "Paired per-video means. 10000 bootstrap resamples with seed 1220. Tie tolerance 1e-7.",
            "rope": "Erode rope by 9px. Fit a disk to its mean-subtracted linear luminance. Maximum fitted radius 9px. A jump is >3px.",
            "changes": "Per video arrays begin with number of changed frames, followed by hold/pull PSNR deltas for dynamic, pull delta for synth, or VEPI and boundary residual deltas for real.",
        },
        experiments=bundle,
        ambiguity=fixed_cases(root),
        rope=rope,
        shape_checks=counts["checks"],
        deployment=read(root / "public/check.json")["summary"],
        cli={
            p: {
                k: v[k]
                for k in (
                    "original_hwc",
                    "roi_720",
                    "frame_wh",
                    "closed_max",
                    "frames",
                    "samples",
                    "scales",
                    "steady_near",
                    "peak_allocated_gib",
                    "elapsed",
                )
            }
            for p, v in output.items()
        },
        findings=[
            "Leave the prior as a cue rather than globally replacing placement. Identical sensors can favor opposite settings.",
            "Compressing axial support alone does not recover the thin rope. Moving its center and capping the width together reduces switches.",
            "The event intervention is optional. Small overall change, concentrated in a few clips. The aspect-preserving DP2 L replay retains flicker.",
        ],
        artifacts=dict(
            directory="outputs/" + ID,
            paired="near/index.html",
            native="near-native/index.html",
            cli="python -m route3_ff_query.infer --steady-near",
            sources=[
                "near_distance",
                "near_distance_motion",
                "near_distance_ambiguity",
                "near_distance_rope",
                "near_distance_missing",
                "near_distance_tracks",
                "near_distance_score",
                "near_distance_summary",
                "near_distance_native",
                "near_distance_review",
            ],
        ),
    )


def brief(root):
    from src.ff_switch_surface import flanked

    older = read(root / "public/check.json")["summary"]
    after = read(root / "public/check-brief.json")["summary"]
    files = sorted((root / "area-choices/synth").glob("*.json"))
    if len(files) != 48 or any(any(flanked(row["tracks"], 25)) for f in files for row in read(f).values()):
        raise RuntimeError("Expected no qualifying short events on the earlier 48")
    return dict(
        id="route3-near-brief-2026-12-23",
        comparator=ID,
        protocol="1-2 contiguous detection frames. Both immediately adjacent inactive observations must match via RGB, reciprocal flow and depth. The whole clip still needs >=3 original active frames.",
        direct="Original aspect, actual video pipeline, identical saved depth and masks. Compare old, steady and added brief treatment.",
        video={
            "old_and_steady": older["scores"],
            "with_brief": after["scores"],
            "extra_frames": {p: len(after["geometry"][p]["brief_zero_based"]) for p in PRIORS},
            "replay": after["repeat"],
        },
        development="Isolate only the incremental short detections against the original camera. Do not sum their score changes with the preceding long tracks.",
        conditions={g: scores(root, "brief", g) for g in ("dynamic", "extra", "real")},
        motion48=dict(clips=len(files), triggers=0),
        artifacts=["near-brief/index.html", "outputs/" + ID, "python -m route3_ff_query.infer --brief-near"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--record", type=Path)
    cli.add_argument("--brief", action="store_true")
    cfg = cli.parse_args()
    data = brief(cfg.root) if cfg.brief else assemble(cfg.root)
    raw = json.dumps(rounded(data), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    size = len(raw.encode())
    if size > 300000:
        raise ValueError(size)
    if cfg.record:
        once(cfg.record, raw)
    print("record", size, "bytes")
