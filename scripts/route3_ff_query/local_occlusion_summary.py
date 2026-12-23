"""Compare global fallback replacement with a spatial intervention in camera space."""

import argparse
import json
from pathlib import Path

import numpy as np

from .edge_cross_summary import experiment
from .motion_variants import PRIORS
from .stats import read
from .surface_summary import once, rounded

ARMS = ("general", "union", "supplement")


def gather(args):
    root = args.out
    details = experiment(root, "join", ARMS)
    study = {}
    for domain in ("real", "synth", "dynamic"):
        source = root / "native/join" if domain == "dynamic" else root / "join" / domain
        markers = sorted(source.glob("*/" + ("done.json" if domain == "dynamic" else "ready.json")))
        records = [read(f) for f in markers]
        assert all(r["reference_max"] <= 1 for r in records)
        result = {}
        for p in PRIORS:
            counts = [len(v["comparisons"][p]) for v in records]
            agg = {}
            for k in ("union", "supplement"):
                samples = [
                    val
                    for v in records
                    for item in v["comparisons"][p]
                    for val in item["distances"][k].values()
                ]
                agg[k] = {
                    name: int(sum(m[name] for m in samples))
                    for name in ("n", "exterior", "sum", "vs_general_outside")
                }
            mixed = np.asarray([0 < t < 25 for t in counts])
            block = details["results"][p]
            if domain == "real":
                data = {
                    "VEPI": {key: d["vepi"] for key, d in block["real"].items()},
                    "boundary_change": {key: d["residual"] for key, d in block["real"].items()},
                }
            elif domain == "synth":
                data = {"psnr": {key: d["clip_psnr"] for key, d in block["prior_set"].items()}}
            else:
                data = {m: section["by_clip"] for m, section in block["dynamic"].items()}
            restricted = {}
            for metric, row in data.items():
                assert len(row["base"]) == len(mixed)
                restricted[metric] = {
                    tag: float(np.mean((np.asarray(row[tag]) - row["base"]) * mixed)) for tag in ARMS
                }
            result[p] = dict(
                exterior=agg,
                clips_with_both=int((np.array(counts) > 0).sum()),
                intermittent=int(mixed.sum()),
                diagnostic_change_if_only_intermittent=restricted,
            )
        study[domain] = result
    shots = read(root / "film/summary.json")
    seq = read(root / "time/summary.json")
    assert len(shots["rows"]) == 49 and shots["pin"] == 0 and max(t["replay_max"] for t in shots["rows"]) == 0
    drift = sum(r["general_to_union_far_sum"] for r in shots["rows"])
    assert drift == 0
    one = shots["rows"][26]
    return dict(
        id="route3-local-occlusion-2026-12-23",
        parent="ac76232",
        question="Does detecting a motion-specific occluder require discarding the general near layer elsewhere?",
        camera=dict(
            controls=[1280, 720],
            output=[1024, 576],
            pupil=32,
            clip_length=25,
            priors=PRIORS,
            real_strength=16,
            calibrated_fence_clip=49,
        ),
        protocol=dict(
            base="Frozen original with general fallback if no line is found",
            general="Whenever the clip supports the general layer, use that layer even if a motion occluder appears.",
            union="Retain all three sheets of the motion estimate within the selected occluder and a 3 px collar. Other Gaussians use the general estimate.",
            supplement="Also keep motion columns within the tracked subject and its 32 px neighborhood.",
            none="49-frame diagnostic: drop the fallback on inactive frames. Keep the old motion result on detected frames.",
            interventions="No mask or geometry changes on clips with the fallback disabled. Restore frozen earlier edge treatment and repeated-post overlay. Expose the same center colors at zero aperture.",
            exposure="Post-hoc splitting on branch presence is an explanation, not a precommitted selection policy.",
            delta_units="Per clip, mean of PSNR in dB or mean VEPI on 25 frames. Exterior defined by Euclidean distance >48 pixels from an active column.",
        ),
        transfer=details,
        activation=study,
        causal=dict(
            frames=49,
            active=shots["motion"],
            pin=shots["pin"],
            max_baseline_rgb8=0,
            outside_total_abs=drift,
            frame27_motion_area=one["near"],
            frame27_far_samples=one["far"],
            frame27_abs=one["compared"]["union"]["sum"],
            frame27_abs_outside=one["compared"]["union"]["far_sum"],
            flow=seq,
        ),
        conclusions=[
            "同帧切换通用近层确实能改变远处树叶。局部接管后，49 帧例中距运动区域超过 48 像素的位置与通用近层逐像素一致。",
            "通用近层在 24 段动态样例上占优，在旧 48 段拉焦中会削弱已有前杆。局部接管需保护主体附近，观察到的收益未覆盖全部数据。",
            "不对原版做整帧替换。旧拉焦组中同时启用两头的片段均是持续触发，不能用该组验证仅针对间歇切换的规则。",
        ],
        artifacts=dict(
            root="outputs/" + root.name,
            film="/switches/index.html",
            script="scripts/route3_ff_query/local_occlusion_bench.py",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--record", type=Path, required=True)
    cfg = p.parse_args()
    data = json.dumps(rounded(gather(cfg)), allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n"
    if len(data.encode()) > 300000:
        raise ValueError("Only commit the aggregates")
    once(cfg.record, data)
    print("Bytes", len(data.encode()))
