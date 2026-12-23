"""Transfer of a fixed renderer-specific aperture gain, with nominal rows preserved."""

import argparse
from pathlib import Path

import numpy as np

from .angular_video_summary import METRICS
from .motion_variants import PRIORS
from .radius_replay import gains
from .static_width_summary import publish
from .stats import paired, read

REGIONS = ("far_predicted", "exterior", "tracked", "untracked")
METHODS = ("atb", "base", "paired", "base_gain", "paired_gain")
PAIRS = (
    ("paired", "base"),
    ("base_gain", "base"),
    ("paired_gain", "paired"),
    ("paired_gain", "base_gain"),
    ("base_gain", "atb"),
    ("paired_gain", "atb"),
    ("paired", "atb"),
)


def aggregate_radius(rows, keys):
    """Fit per frame, then summarize each clip on exactly matched supports."""
    out = {}
    for name in REGIONS:
        use = [j for j, g in enumerate(rows) if g[name] is not None]
        if not use:
            continue
        stats = [rows[i][name] for i in use]
        result = {"n": len(stats), "ids": [keys[i] for i in use], "tiles": sum(r["n"] for r in stats)}
        for metric in ("radius", "correlation", "residual"):
            matrix = {method: np.array([t["estimate"][method][metric] for t in stats]) for method in METHODS}
            table = {method: dict(median=np.median(a), mean=np.mean(a)) for method, a in matrix.items()}
            if metric != "residual":
                for method in METHODS[1:]:
                    a = matrix[method]
                    base = matrix["atb"]
                    diff = a - base
                    table[method].update(
                        signed_median=np.median(diff),
                        mae=np.mean(abs(diff)),
                        median_abs=np.median(abs(diff)),
                        above=int((diff > 0).sum()),
                        below=int((diff < 0).sum()),
                    )
                for method in ("base", "paired"):
                    base = matrix["atb"]
                    table[method]["change_in_abs_gap"] = paired(
                        abs(matrix[method + "_gain"] - base),
                        abs(matrix[method] - base),
                        tol=1.0e-7,
                        bootstrap=True,
                    )
            if metric == "radius":
                result["values"] = {m: v.tolist() for m, v in matrix.items()}
            result[metric] = table
        out[name] = result
    return out


def metrics(matrix):
    summary = {key: dict(mean=np.mean(v), median=np.median(v)) for key, v in matrix.items()}
    pairs = {k + "-" + t: paired(matrix[k], matrix[t], tol=1.0e-7, bootstrap=True) for k, t in PAIRS}
    return dict(values=summary, changes=pairs)


def summary(args):
    benchmark = read(args.benchmark)
    if benchmark["protocol"]["scoring"]["fields"] != list(METRICS):
        raise ValueError("Check metric order")
    ids = benchmark["videos"]
    split = {g: [i for i, v in enumerate(ids) if v["set"] == g] for g in ("original", "extra")}
    if len(split["original"]) != 50 or len(split["extra"]) != 40:
        raise ValueError("Split sizes")
    hold = [ids[i] for i in split["extra"]]
    train = [ids[i] for i in split["original"]]
    keys = [v["id"] for v in hold]
    fit = read(args.out / "calibration.json")
    gain = gains(args.out)
    markers = [read(args.out / f"render/{k}/ready.json") for k in keys]
    if any(a["gain"] != gain or a["checked"] != 100 or a["pinhole_max"] for a in markers):
        raise ValueError("Incomplete strength comparison")
    cases = {}
    for p in PRIORS:
        learned = fit[p]["main"]
        if set(learned["ratio"]) | set(learned["missing"]) != {v["id"] for v in train}:
            raise ValueError("Calibration overlap")
        if any(k in learned["ratio"] for k in keys):
            raise ValueError("Unexpected calibration sample")
        ref = benchmark["priors"][p]["clips"]
        values = []
        radial = []
        for i, k in zip(split["extra"], keys, strict=True):
            scored = read(args.out / f"scores/{p}/{k}.json")["arms"]
            prior = read(args.readers / f"reader-scores/extra/{p}/{k}.json")["arms"]
            if not set(scored) == {"base_gain", "paired_gain"}:
                raise ValueError(k)
            np.testing.assert_allclose(
                [prior["base"][m] for m in METRICS], ref[i]["base"], atol=1.0e-7, rtol=1.0e-7
            )
            merged = dict(
                base=prior["base"],
                paired=prior["paired"],
                **scored,
                atb=dict(zip(METRICS, ref[i]["atb"], strict=True)),
            )
            values.append([[merged[t][m] for m in METRICS] for t in METHODS])
            radial.append(read(args.out / f"measurement/{p}/{k}.json")["summary"])
        all_data = np.array(values)
        groups = {}
        for name, active in (
            ("all", np.ones(len(keys), bool)),
            ("aspect_16_9", np.array([v["wh"][0] * 9 == v["wh"][1] * 16 for v in hold])),
            ("multiple", np.array([v["ids"] > 1 for v in hold])),
        ):
            channels = METRICS if name == "all" else (METRICS[0], METRICS[2])
            val = {
                f: metrics(
                    {method: all_data[active, n, METRICS.index(f)] for n, method in enumerate(METHODS)}
                )
                for f in channels
            }
            groups[name] = dict(n=int(active.sum()), metrics=val)
        cases[p] = dict(
            clips=all_data[:, :, [0, 2]].tolist(), groups=groups, radii=aggregate_radius(radial, keys)
        )
    return dict(
        id="route3-radius-transfer-2026-12-24",
        fit=fit,
        protocol=dict(
            calibration="50 earlier clips, frames 3/13/23. Only untracked textured 24x24 tiles, nominal signed background radius <= -3 px. Median ratio of within-clip median fitted ATB and original model radii. No annotations or quality-based search.",
            evaluation="40 additional DAVIS videos, 25 frames, paired fixed-crop evaluation. Development, no project test. Full table retains all 40. No gamma tuning.",
            motion="Per prior same RGB, tracking, depth, focus and nominal controls. Predict scene once per candidate. Vary optical aperture and prefilter only.",
            method="base uses stock motion.pt. paired adds per-ray RGB and relative coverage to mixed training. '_gain' scales aperture after scene construction. ATB unchanged.",
            grid="Input controls 1280x720 and output 1024x576. K16 nominal, 32 pupil samples. Clipwise paired 10000 draws, seed 1220.",
            radius="Linear luminance against mean-centered disk bank. Far_predicted is annotation-free. Exterior patches exclude the union of annotations and track. Diagnostic, not metric depth.",
            groups="Tracked and untracked denote annotated and within or outside predicted mask respectively. Keep only clips with eligible patches for a given zone.",
            clips=keys,
            methods=METHODS,
            clip_fields=[METRICS[0], METRICS[2]],
            independent=False,
        ),
        controls=dict(
            pin_checks=sum(m["checked"] for m in markers),
            pin_max=0,
            matched_max=max(max(t["baseline_max"].values()) for t in markers),
            nonexact=[q["clip"] for q in markers if max(q["baseline_max"].values())],
        ),
        results=cases,
        findings=[
            "The fixed gain reduces mean absolute effective-radius discrepancy on background patches under both priors. 39 of 40 clips have eligible patches excluding track and annotations.",
            "Adjusted paired results improve VEPI and reduce boundary change against their own nominal renders on all 40. Paired VEPI minus ATB has a negative mean and a 95% bootstrap interval containing zero with both priors.",
            "The calibration uses baseline outputs on the old 50. It neither replaces fixed-K results nor establishes matched foreground blur or visual equivalence. No scaled result for mixed is inferred.",
        ],
        paths=["outputs/route3-radius-transfer-2026-12-24/", "aperture-match/index.html"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "readers", "benchmark"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--record", type=Path)
    args = cli.parse_args()
    publish(summary(args), args.record)
