"""Collect continuous sensor support, matched controls and photometry.

No pixel counts are pooled across random seeds, nor are individual rays
treated as independent scenes for resampling.
"""

import argparse
from pathlib import Path

import numpy as np

from .angular_area_eval import CURRENT, ORIGINAL
from .angular_summary import contrast, metric_table, selected
from .static_width_summary import publish
from .stats import compare_sse, db, read

PAIRS = (
    ("box_rays", "both"),
    ("box_all", "box_rays"),
    ("box_all", "both"),
    ("ray_color", "ray"),
    ("box_color", "box_all"),
    ("box_color", "ray_color"),
    ("both", "tent"),
    ("both", "axial_zero"),
    ("both", "axial_disk"),
    ("box_all", "original"),
    ("ray_color", "original"),
    ("box_color", "original"),
    ("ray_color", "ray_push"),
    ("ray_color", "ray_single"),
    ("ray_color", "reader_only"),
    ("reader_only", "original"),
)
SCENE_FIELDS = ("far_weighted", "near_edge", "near_full")
GROUPS = ("near_observed_rear", "far_observed_rear", "near_foreground_ob", "far_foreground_ob")


def density(rows):
    out = {}
    for k in rows[0]["areas"]:
        n, m, u, y = np.sum([v["areas"][k] for v in rows], axis=0)
        out[k] = dict(
            n=int(n),
            mixed=int(m),
            fraction=m / n if n else None,
            center_absolute_error=u / n if n else None,
            mean_foreground=y / n if n else None,
        )
    return out


def check(rows):
    points = np.concatenate([z["point_disagreement"] for z in rows])
    precision = np.array([i for z in rows for i in z["check16"]])
    assert len(precision) == len(rows) * 3
    return dict(
        scenes=len(rows),
        raster_centers=len(points) * 512 * 512,
        disagreements=int(points.sum()),
        max_disagreements=int(points.max()),
        mixed_in_center_labels=sum(r["source_fractional"] for r in rows),
        mismatch_pin=sum(r["source_not_center"] for r in rows),
        grid_check=dict(
            views=len(precision),
            fn="union of mixed at 8x8 or 16x16",
            samples=int(precision[:, 0].sum()),
            mae=precision[:, 1].sum() / precision[:, 0].sum(),
        ),
        all=density(rows),
        kinds={
            k: density([v for v in rows if v["category"] == k])
            for k in sorted(set(v["category"] for v in rows))
        },
    )


def measure(totals):
    n, loss, mae, sse, estimated, truth, wrong = totals
    return dict(
        n=int(n),
        psnr=db(n, loss),
        mae=mae / n,
        mse=sse / n,
        alpha=estimated / n,
        truth=truth / n,
        center_error=wrong / n,
    )


def singles(root, s, names, keys):
    out = {}
    for m in keys:
        marks = [read(root / f"area/{s}/{m}/{k}.json") for k in names]
        out[m] = {code: np.stack([r[code] for r in marks], axis=0) for code in GROUPS}
    table = {}
    for k, t in out.items():
        table[k] = {}
        for zone, w in t.items():
            np.testing.assert_array_equal(w[:, :, [0, 5]], out[keys[0]][zone][:, :, [0, 5]])
            table[k][zone] = {
                f: measure(q)
                for f, q in zip(("pure", "mixed", "all"), (*w.sum(axis=0), w.sum(axis=(0, 1))), strict=True)
            }
    return table


def summary(root, control, split):
    parts = read(split)
    names = parts["validation"]
    if len(set(names + parts["train"])) != 295 or len(names) != 30:
        raise ValueError("Different split")
    rows = {
        part: [read(root / f"{part}/{k}/stats.json") for k in parts[part]] for part in ("train", "validation")
    }
    results = {}
    for s in (1217, 17):
        keys = ORIGINAL + CURRENT
        scores = {k: selected((control if k in ORIGINAL else root), s, names, k) for k in keys}
        reference = np.load(control / f"runs/{s}/both/plan.npy")
        runs = {}
        for key in CURRENT:
            folder = root / f"runs/{s}/{key}"
            np.testing.assert_array_equal(np.load(folder / "plan.npy"), reference)
            cfg = read(folder / "config.json")
            assert cfg["steps"] == 2650 and cfg["train"] == 265 and cfg["params"] == 308876
            runs[key] = dict(**read(folder / "complete.json"), config=cfg)
        thin = np.array([z["category"] == "thin_structure" for z in rows["validation"]])
        assert thin.sum() == 6
        strata = {}
        for tag, keep in (("thin", thin), ("rest", ~thin)):
            strata[tag] = {}
            for a, b in PAIRS:
                item = {}
                for k in ("near_edge", "far_weighted"):
                    q = compare_sse(scores[a][k][keep], scores[b][k][keep])
                    item[k] = {n: q[n] for n in ("pooled", "median", "greater", "less", "ci95_pooled")}
                strata[tag][a + "-" + b] = item
        results[str(s)] = dict(
            scores={k: metric_table(v) for k, v in scores.items()},
            paired=contrast(scores, PAIRS),
            conditional=singles(root, s, names, keys),
            strata=strata,
            training=runs,
            per_scene={k: [[db(*pt) for pt in t[tag]] for tag in SCENE_FIELDS] for k, t in scores.items()},
        )
    return dict(
        id="route3-pupil-coverage-2026-12-23",
        protocol=dict(
            controls="route3-angular-rgb-2026-12-23",
            source="B training split, f030. Raster all labelled objects, use nearest visible mesh. Training and internal holdout separate. No project test scenes.",
            grid="8x8 uniform samples in unit BOX. Compare centre and first camera of each focus against 16x16. Per-camera binary centre audited against original Embree labels.",
            endpoints="32 predicted vs 64 reference, f/1.4 and f/2. Soft area scores over matched individual 16 aperture locations, f/1.4.",
            box_rays="Only the off-axis coverage target uses area labels. Same support, validity, hard visibility regions.",
            box_all="Also use fractional central alpha for its BCE. Keep geometry and retrieval targets fixed.",
            ray_color="Add 0.025 each for re-observed background and valid foreground edge RGB to ray training.",
            box_color="Add the same two terms to box_all.",
            ray_push="Region-weighted ray color, train bilinear projection with matched initialization and offsets.",
            ray_single="Region-weighted ray color, use matched-capacity single-image candidates.",
            reader_only="Region-weighted ray color, freeze original scene backbone. Only 69977 Query parameters optimized.",
            axial_zero="Retrain with vanishing axial variance under the original joint supervision.",
            axial_disk="Retrain with one mean projected covariance for all samples at each radius, including the original tangential footprint and density.",
            error="alpha and truth are foreground fractions. center_error is measured against the hard ray hit. mae and mse are relative to the soft reference.",
            seeds=[1217, 17],
            bootstrap="Paired 10000 draws by scene, seed 1220",
            per_scene_fields=SCENE_FIELDS,
            order=names,
            zero_verified_new=2 * len(CURRENT) * len(names),
            independent=False,
        ),
        labels={k: check(v) for k, v in rows.items()},
        results=results,
        findings=[
            "A center-ray hit and a pixel footprint are different targets. Partial foreground coverage accounts for only a fraction of the observed error.",
            "Region-weighted angular color improves the far weighted scores on both seeds, but near full-frame results are seed-sensitive.",
            "Learned axial extent helps compared with vanishing thickness under joint supervision. Independently optimized bilinear splats are competitive with region-weighted color. No general projection superiority is implied.",
        ],
        paths=[
            "outputs/route3-pupil-coverage-2026-12-23/",
            "scripts/route3_ff_query/angular_coverage.py",
            "scripts/route3_ff_query/angular_train.py",
            "scripts/route3_ff_query/angular_area_eval.py",
            "area/index.html",
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "control", "split"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--record", type=Path)
    args = p.parse_args()
    publish(summary(args.root, args.control, args.split), args.record)
