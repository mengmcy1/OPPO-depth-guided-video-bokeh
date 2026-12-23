"""Report the factorial controls and ray errors without averaging checkpoint predictions."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .static_width_summary import publish
from .stats import compare_sse, db, read

BASIC = ("original", "camera", "visible", "ray", "both", "relative", "relative_rgb")
PROJECT = ("tent", "single", "tent_native", "single_native")
ABLATE = ("raw", "mute", "shuffle", "tent_at_test", "thin_at_test", "core_at_test")
COMPOSE = ("all", "under", "color", "depth", "shape", "ray_rear", "relative_rear", "camera_rear")
LOCATIONS = {
    **dict.fromkeys(BASIC[1:5], "treatment"),
    **dict.fromkeys(PROJECT[:2], "treatment"),
    **dict.fromkeys(COMPOSE, "compose"),
    **dict.fromkeys(PROJECT[2:], "native"),
    **dict.fromkeys(ABLATE, "ablation"),
    "original": "frozen",
    "camera": "control",
    "visible": "control",
    "relative": "oriented",
    "relative_rgb": "relative_rgb",
    "video": "video",
    "no_reader": "video",
    "fixed_axes": "video",
    "aligned_tent": "video",
    "proxy": "motion_pair",
    "mixed": "motion_pair",
    "rgb": "motion_rgb",
    "paired": "motion_rgb",
}
FIELDS = (
    ("near", "full"),
    ("near", "edge"),
    ("near", "sharp"),
    ("far", "full"),
    ("far", "weighted"),
    ("far", "blocked"),
    ("far", "unobserved"),
    ("far", "edge"),
    ("middle", "full"),
    ("middle", "edge"),
    ("near2", "full"),
    ("near2", "edge"),
    ("far2", "full"),
    ("far2", "edge"),
)
KEYS = ("far_weighted", "near_edge", "near_full", "far_full", "middle_full")
MAIN = (
    ("ray", "camera"),
    ("visible", "camera"),
    ("both", "camera"),
    ("both", "visible"),
    ("both", "ray"),
    ("relative", "camera"),
    ("relative_rgb", "ray"),
    ("relative_rgb", "both"),
    ("ray", "original"),
    ("both", "original"),
    ("both", "tent"),
    ("both", "single"),
    ("both", "tent_native"),
    ("both", "single_native"),
    ("both", "raw"),
    ("both", "shuffle"),
    ("both", "mute"),
    ("both", "thin_at_test"),
    ("both", "tent_at_test"),
    ("both", "core_at_test"),
    ("camera", "original"),
    ("relative_rgb", "original"),
) + tuple((k, "camera" if k == "camera_rear" else "original") for k in COMPOSE)
SEEDS = (1217, 17)


def selected(root, seed, names, tag):
    src = root / f"evaluation/{LOCATIONS.get(tag, tag)}/{seed}/metrics"
    q = [read(src / (name + ".json")) for name in names]
    if not all(r["scene"] == k and r["pinhole"][tag] == 0 for k, r in zip(names, q, strict=True)):
        raise ValueError("Mismatched scenes or failed central view")
    stats = {lens + "_" + z: np.array([v["scores"][lens][tag][z] for v in q]) for lens, z in FIELDS}
    for lens in ("near", "far"):
        for z in ("observed_rear", "foreground_ob", "blocked", "paired_contrast"):
            stats["ray_" + lens + "_" + z] = np.array([v["rays"][lens][tag][z] for v in q])
    return stats


def metric_table(values):
    aggregate = {}
    for key, x in values.items():
        z = x.sum(0)
        aggregate[key] = db(*z[:2])
        if len(z) > 2:
            aggregate[key + "_wrong"] = z[2] / z[0]
            aggregate[key + "_reversed_rgb"] = db(z[0], z[3])
            aggregate[key + "_reversed_wrong"] = z[4] / z[0]
    return aggregate


def contrast(values, pairs):
    result = {}
    for a, b in pairs:
        if a not in values or b not in values:
            continue
        t = {}
        for k in KEYS:
            z = compare_sse(values[a][k][:, :2], values[b][k][:, :2])
            t[k] = {
                n: z[n]
                for n in ("pooled", "median", "greater", "less", "tie", "ci95_pooled", "loo")
                if n in z
            }
        result[a + "-" + b] = t
    return result


def cohort(root, names, seed, methods, pairs):
    data = {k: selected(root, seed, names, k) for k in methods}
    base = methods[0]
    rows = {key: metric_table(v) for key, v in data.items()}
    for x in data.values():
        for k in x:
            np.testing.assert_array_equal(x[k][:, 0], data[base][k][:, 0])
    scene = {
        k: [[db(a, b) for a, b in q[t][:, :2]] for t in ("far_weighted", "near_edge")]
        for k, q in data.items()
    }
    paired = contrast(data, pairs)
    return dict(metrics=rows, paired=paired, by_scene=scene, zero_verified=len(names) * len(methods))


def factor(root, seed, code):
    folder = root / f"factor/{code}/{seed}"
    records = [read(f) for f in sorted(folder.glob("training-*.json"))]
    if len(records) != 30:
        raise ValueError((seed, code, len(records)))
    tables = {}
    for lens in ("near", "far"):
        summary = {}
        for zone in ("full", "edge", "weighted", "blocked"):
            counts = np.sum([r[lens]["image"][zone] for r in records], 0)
            summary[zone] = counts.tolist()
        rear = np.sum([r[lens]["rays"]["paired"]["observed_rear"] for r in records], 0)
        summary["observed_rear"] = rear.tolist()
        summary["interventions"] = []
        for i in range(2):
            samples = [r[lens]["rays"]["observed"][i] for r in records]
            summary["interventions"].append(
                {
                    "gt_backing_db": db(rear[0], sum(x["use_gt_backing"] for x in samples)),
                    "rear_alone_db": db(rear[0], sum(x["use_rear_alone"] for x in samples)),
                    "exposure": sum(x["visible_mass"] for x in samples) / rear[0],
                }
            )
        tables[lens] = summary
    return tables


def documentation(root, split):
    inventory = read(split)
    names = inventory["train"]
    if set(names) & set(inventory["validation"]) or len(set(names)) != 265:
        raise ValueError("Unexpected split")
    paths = list((root / "captures").glob("*/ready.json"))
    assert set(z.parent.name for z in paths) == set(names)
    captures = [read(f) for f in paths]
    ver = Counter(r["version"] for r in captures)
    assert all(r["spp"] == 128 and r["frame"] == 30 and len(r["indices"]) == 8 for r in captures)

    def summarize(key):
        z = np.asarray([v[key] for v in captures], dtype="d")
        return dict(median=np.median(z), maximum=z.max())

    alignment = read(root / "checks.json")["scores"]
    assert alignment["count"] == 265
    return dict(
        train=len(names),
        internal=len(inventory["validation"]),
        independent=False,
        version=dict(ver),
        spp=128,
        alignment_order=["8-view mean vs reference", "8-view mean vs swapped focus"],
        alignment=alignment,
        training_views=265 * 16,
        stored_rgb_bytes=sum((z.parent / "rgb.npy").stat().st_size for z in paths),
        per_scene_seconds=summarize("total_s"),
        center_mae=summarize("center_mae"),
        center_p99=summarize("center_p99"),
        training="Four stratified antipodal pairs at both near and far, f/1.4; sample two pairs in each 128x128 crop, rotate/reflect the pupil with the sensor. All conditions retain integrated aperture and center labels.",
        evaluation="512x512, f/1.4 and f/2, near/far 32 predicted vs 64 reference rays. Midpoint f/1 uses 16 native rays. Foreground order scores use 16 true rays. Pooled PSNR on display values. Different seeds reported separately.",
        wrong="Predicted foreground for observed_rear. Predicted transmission for foreground_ob and blocked.",
        bootstrap="Paired by scene, 10000 draws, seed 1220. Higher is better for scores, lower for wrong-surface coverage.",
        by_scene_fields=["far_weighted", "near_edge"],
        factors="Order [mass, earlier SSE, earlier front with new rear, new front with earlier rear, later SSE, front savings, rear savings]. Diagnostics only.",
    )


def summary(root, split):
    names = read(split)["validation"]
    methods = BASIC + PROJECT + ABLATE + COMPOSE
    scores = {}
    times = {}
    attribution = {}
    for seed in SEEDS:
        scores[str(seed)] = cohort(root, names, seed, methods, MAIN)
        runs = {}
        schedule = None
        for key in BASIC[1:] + PROJECT:
            home = root / f"runs/{seed}/{key}"
            plan = np.load(home / "plan.npy")
            if schedule is None:
                schedule = plan
            else:
                np.testing.assert_array_equal(plan, schedule)
            assert len(plan) == 2650
            np.testing.assert_array_equal(np.bincount(plan[:, 0], minlength=265), np.full(265, 10))
            cfg = read(home / "config.json")
            runs[key] = dict(
                **read(home / "complete.json"),
                initial=cfg["warm"],
                motion=cfg["input"],
                projection=cfg["project"],
                rgb=cfg["rgb"],
                visibility=cfg["coverage"],
                parameters=cfg["params"],
            )
        times[str(seed)] = runs
        attribution[str(seed)] = {
            q: factor(root, seed, q) for q in ("camera-visible", "camera-ray", "ray-both")
        }
    return dict(
        id="route3-angular-rgb-2026-12-23",
        revision="8ea2dad",
        names=names,
        protocol=documentation(root, split),
        table=scores,
        runs=times,
        attribution=attribution,
        findings=[
            "联合监督在两个种子的远焦可恢复区均超过同预算二维前投和单帧候选，包括两种初始化，但未超过原跨帧高斯。保留旧权重。",
            "按同一张光圈图交换投影前后层，相对只加光线颜色，后层改善被前层增损抵消。按中心还原约束实际换层后仍未超过原版。",
            "静态训练中 Query 的取色与主投影方式都有影响。这组消融不证明任意三维高斯都优于二维核，也不等价于实拍视频增益。",
        ],
        notes=[
            "Single-frame and 2D controls use matched initialization; separate native initializations also reported.",
            "Relative coverage was introduced after inspecting the absolute-coverage results and is an exploratory control.",
            "This is a static network. Motion results and checkpoints are separate.",
            "Two-network diagnostics: keep original front, import 'both' rear fully (all) or by original opacity squared (under/color/depth/shape). Other donors use the same squared weight. camera_rear uses the camera front and full both rear. Feasible color projection and layer order retained.",
        ],
        paths=[
            "outputs/route3-angular-rgb-2026-12-23/",
            "angular/index.html",
            "lens-rays/index.html",
            "scripts/route3_ff_query/angular_train.py",
            "scripts/route3_ff_query/angular_compose.py",
        ],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--split", type=Path, required=True)
    cli.add_argument("--record", type=Path)
    args = cli.parse_args()
    publish(summary(args.root, args.split), args.record)
