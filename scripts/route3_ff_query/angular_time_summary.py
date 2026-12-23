"""Endpoint sensitivity of learned surfaces, development only.

Pool endpoints within each scene before bootstrap resampling. Keep all
reconstructed inputs, including the outlier from the SAM prompt change.
"""

import argparse
from pathlib import Path

import numpy as np

from .static_width_summary import publish
from .stats import compare_sse, db, read

PAIRS = (
    ("ray_color", "original"),
    ("ray_color", "ray"),
    ("ray_color", "camera"),
    ("both", "original"),
    ("both", "tent"),
    ("both", "single"),
    ("box_all", "both"),
    ("box_rays", "both"),
    ("ray_color", "reader_only"),
    ("reader_only", "original"),
    ("ray_color", "ray_push"),
    ("ray_color", "ray_single"),
    ("both", "axial_disk"),
    ("both", "axial_zero"),
)
FIELDS = (
    ("near", "full"),
    ("near", "edge"),
    ("far", "weighted"),
    ("far", "full"),
    ("far", "edge"),
    ("near2", "full"),
    ("far2", "full"),
)


def load(folder, names):
    return [[read(folder / f"{k}_f{j:03}.json") for j in (1, 60)] for k in names]


def collect(args):
    names = read(args.split)["validation"]
    if len(set(names)) != 30:
        raise ValueError("Expected all internal scenes")
    index_214 = next(i for i, name in enumerate(names) if name.startswith("training-214-"))
    source = load(args.root / "first/scores", names)
    for k, entries in zip(names, source, strict=True):
        if not all(t["scene"] == k for t in entries) or [t["frame"] for t in entries] != [1, 60]:
            raise ValueError(k)
    repeats = {}
    for group in args.more:
        supplement = load(args.root / group / "scores", names)
        diff = 0.0
        for a, b in zip(source, supplement, strict=True):
            for m, n in zip(a, b, strict=True):
                if m["scene"] != n["scene"] or m["frame"] != n["frame"] or m["actors"] != n["actors"]:
                    raise ValueError("Different inputs")
                for tag in m["scores"]:
                    for name, part in n["scores"][tag].items():
                        if name not in m["scores"][tag]:
                            m["scores"][tag][name] = part
                        else:
                            for f, d in part.items():
                                np.testing.assert_allclose(
                                    d, m["scores"][tag][name][f], rtol=2.0e-4, atol=1.0e-6
                                )
                                diff = max(diff, abs(d[1] - m["scores"][tag][name][f][1]))
        repeats[group] = diff
    audit = np.array([[r["actors"] for r in pair] for pair in source])
    all_data = {}
    for s in ("1217", "17"):
        options = [k.removeprefix(s + "_") for k in source[0][0]["scores"]["far"] if k.startswith(s + "_")]
        diffs = np.abs([[r["archive_db_difference"][s] for r in pair] for pair in source])
        matrices = {}
        for name in options:
            mats = {}
            for tag, key in FIELDS:
                mats[tag + "_" + key] = np.array(
                    [[v["scores"][tag][s + "_" + name][key] for v in pair] for pair in source]
                )
            matrices[name] = mats
        scores = {
            k: {name: db(*v.sum((0, 1))) for name, v in groups.items()} for k, groups in matrices.items()
        }
        effects = {}
        for a, b in PAIRS:
            if a not in options or b not in options:
                continue
            values = {}
            for field in matrices[a]:
                eff = compare_sse(matrices[a][field].sum(1), matrices[b][field].sum(1))
                values[field] = eff
            effects[a + "-" + b] = values
        sensitivity = {}
        for skip in (["203", "214"], ["030"], ["030", "203", "214"]):
            keep = np.array([k.split("-")[1] not in skip for k in names])
            sensitivity["omit_" + "_".join(skip)] = {
                name: compare_sse(values[keep].sum(1), matrices["original"][name][keep].sum(1))
                for name, values in matrices["ray_color"].items()
            }
        all_data[s] = dict(
            results=scores,
            paired=effects,
            sensitivity=sensitivity,
            drift=dict(
                median=np.median(diffs),
                p95=np.percentile(diffs, 95),
                peak=diffs.max(),
                peak_scene=names[np.unravel_index(diffs.argmax(), diffs.shape)[0]],
            ),
            scenes={
                k: [
                    [
                        db(*values[tag].sum(1)[i])
                        for tag in ("near_full", "near_edge", "far_weighted", "far_full")
                    ]
                    for i in range(len(names))
                ]
                for k, values in matrices.items()
            },
        )
    return dict(
        id="route3-camera-endpoints-2026-12-24",
        protocol=dict(
            source="B training split, 30 internal development sequences. t=1 and 60 paired. No release test sequences.",
            data="8 adjacent VDA frames for SAM2.1 single depth click. Separate 13-frame VDA window for four RAFT neighbors. Original f/1.4 and f/2 references, identical predicted inputs across arms.",
            inference="Predicted sensor feature and source bank before image-quality evaluation; original physical focus commands shared.",
            recovery="Transferred observation images and optical references. Original endpoint inputs and banks were missing. Recreate with the frozen model versions. Paired comparisons use only current render versus current render.",
            strata="Post-hoc omission of flagged calibration inputs 203 and 214 and/or high-error example 030. Full results retained.",
            image_wh=[512, 512],
            cameras=60,
            independent=False,
            order=names,
            scene_fields=["near_full", "near_edge", "far_weighted", "far_full"],
            bootstrap="Group two frames by scene. 10000 draws, 1220.",
        ),
        replay_check=repeats,
        scoring=all_data,
        masks=dict(
            median_iou=np.median(audit, axis=(0, 1)).tolist(),
            drop_gt_01=int((abs(audit[:, :, 0] - audit[:, :, 1]) > 0.1).sum()),
            flagged_214_t1=audit[index_214, 0].tolist(),
        ),
        zero_per_arm=60,
        flags=[
            "Run log: training-203 wide-window VDA calibration MAE differed from the historical metadata by 0.606 byte units. Frame IDs and model commit agree.",
            "training-214 f001 covers a vase fragment after SAM2.1 is repeated. Report both all scenes and paired results excluding the two flagged scenes.",
            "The endpoint improvement of the weighted-color model over original on far recoverable content is positive for both seeds. Its paired confidence intervals include zero.",
        ],
        paths=["outputs/route3-pupil-coverage-2026-12-23/time/", "scripts/route3_ff_query/angular_time.py"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("split", "root"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--more", nargs="*", default=[])
    p.add_argument("--record", type=Path)
    cfg = p.parse_args()
    publish(collect(cfg), cfg.record)
