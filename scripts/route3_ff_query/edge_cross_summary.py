"""Condense changes on genuine and spurious depth steps, plus transfer checks."""

import argparse
import json
from pathlib import Path

import numpy as np

from .motion_variants import PRIORS
from .signed_report import pair, paired_transfer
from .stats import read
from .surface_summary import once, rounded

LENSES = ("hold", "pull")
FIELDS = ("full", "clip_db", "pole", "intersection", "exchange", "body", "back")


def experiment(root, name, arms):
    source = root / "native" / name
    table = read(source / "scores/summary.json")
    deployment = paired_transfer(root, name, arms)
    out = {}
    for p, row in table.items():
        by_lens = {}
        for lens in LENSES:
            agg = {}
            values = {}
            for k in ("base", *arms):
                for g in ("all", "swap", "stagger", "behind"):
                    d = row[g][lens][k]
                    agg.setdefault(g, {})[k] = {z: d[z] for z in FIELDS}
                values[k] = [c[lens][k]["clip_db"] for code, c in sorted(row["clips"].items())]
                np.testing.assert_allclose(np.mean(values[k]), agg["all"][k]["clip_db"])
            by_lens[lens] = dict(
                aggregate=agg, paired={k: pair(values[k], values["base"]) for k in arms}, by_clip=values
            )
        old = {}
        real = {}
        old_scores = [read(root / (name + "-scores") / "synth" / f"take-{j:02}.json") for j in range(48)]
        real_scores = [read(f) for f in sorted((root / (name + "-scores") / "real").glob("*.json"))]
        for k in ("base", *arms):
            frame = deployment[p][k]
            old[k] = dict(
                mean=frame["all"],
                front=frame["front"],
                other=frame["other"],
                clip_psnr=[
                    v[arms[0] if k == "base" else k][p]["before" if k == "base" else "after"]["mean"]["PSNR"]
                    for v in old_scores
                ],
            )
            real[k] = dict(
                mean=frame["real"],
                vepi=[v[p][k]["VEPI_public_mp4"] for v in real_scores],
                residual=[v[p][k]["boundary_change"] for v in real_scores],
            )
        out[p] = dict(dynamic=by_lens, prior_set=old, real=real)
    counts = {}
    for key, n in (("dynamic", 24), ("real", 50), ("synth", 48)):
        path = source if key == "dynamic" else root / name / key
        markers = sorted(path.glob("*/done.json" if key == "dynamic" else "*/ready.json"))
        data = [read(m) for m in markers]
        assert len(data) == n and max(z["pin_max"] for z in data) <= 1
        assert all(tuple(z["arms"]) == tuple(arms) and z["frames"] == 25 for z in data)
        counts[key] = dict(
            clips=[z["clip"] for z in data],
            pin_max=max(z["pin_max"] for z in data),
            pin_checks=sum(z.get("pin_checks", z.get("checks", 0)) for z in data),
            changed={
                p: {
                    k: [sum(f["changes"][p][k] > 0 for f in data), sum(f["changes"][p][k] for f in data)]
                    for k in arms
                }
                for p in PRIORS
            },
        )
    return dict(results=out, counts=counts)


def audit(args):
    root = args.out
    metrics = experiment(root, "bracket", ("net", "review", "motion", "shared"))
    d = read(root / "shared/summary.json")
    convergence = read(root / "cards/plan.json")
    assert len(convergence["rows"]) == 80
    scores = [x for r in convergence["rows"] for x in r["stability"]]
    t = read(root / "time/summary.json")
    film = read(root / "film/summary.json")
    data = read(root / "bracket-shared-position.json")
    assert max(row["max_drift"] for row in film["details"]) == 0
    shifts = {}
    for p, examples in data["results"].items():
        entry = {}
        for k, s in [
            ("all", list(examples.values())),
            ("take-34", [examples["take-34"]]),
            ("except_34", [v for key, v in examples.items() if key != "take-34"]),
        ]:
            a = np.asarray(s).sum(axis=0)
            entry[k] = dict(
                outside=float(a[:, 0, 1].sum() / a[:, :, 1].sum()),
                delta_sse=(a[:, :, 3] - a[:, :, 2]).tolist(),
            )
        shifts[p] = entry
    survey = {}
    for group in ("real", "dynamic", "synth"):
        rows = [read(f) for f in (root / "survey" / group).glob("*.json")]
        assert len(rows) == len(metrics["counts"][group]["clips"])
        for p in PRIORS:
            for k in rows[0][p]:
                a = np.array([r[p][k] for r in rows])
                survey.setdefault(group, {})[p + "-" + k] = dict(
                    n=len(a), total=a.sum((0, 1)).tolist(), over100=(a.sum(1) >= 100).sum(0).tolist()
                )
    return dict(
        id="route3-signed-edges-2026-12-23",
        parent="ac76232",
        protocol=dict(
            rationale="Measured relative disparities span the selected subject plane at untracked material steps. Compare split, verification, spatial evidence extension and motion confirmation with frozen weights.",
            arms={
                "net": "geometric candidate with soft learned alpha",
                "review": "verify at each step",
                "shared": "extend along compatible connected edges",
                "motion": "require existing motion confirmation too",
            },
            real_clips="50x25 fixed K16 + separate 49-frame calibrated DP2-L example; no optical truth for real data",
            dynamic="24x25, hold and pull",
            prior_set="48x25 earlier pulls",
            pupil=32,
            reference=256,
            evaluation="Development, separate RGB priors. No independent test cases. Counts store [changed clips, changed frames].",
            cards="160 held texture assets for the step network. Same 80 pairs as the earlier near/far study. New focus settings straddle the two surfaces. Masks only used for scoring.",
            card_sensor=[144, 144],
            card_reference=512,
            signed_fractions=convergence["fractions"],
            seed=convergence["seed"],
        ),
        cards=d,
        reference_convergence_db=10 * np.log10(1 / np.mean(scores)),
        strength_survey=dict(
            fields=["eligible exterior", "both plateaus across transition", "also within 1 px of focus"],
            groups=survey,
        ),
        transfer=metrics,
        position=dict(
            meaning="Each row is a nominal lens phase (near, pull, far). Columns are the part of the canvas more than 32 px from any other modeled object and its complement. Positive SSE is worse.",
            by_prior=shifts,
        ),
        probe=read(root / "pilot/summary.json"),
        real_example=dict(active=film["active"], **t),
        conclusions=[
            "仅在双侧都失焦的场景诊断中有明确价值。三维高斯与同一分层的二维核接近，未显示独立优势。",
            "在错位、半透明轮廓和已知背景上，双层比只给过渡像素指定一侧深度更准确。神经审核能减少假台阶上的误触发。",
            "49 帧实拍中，跨焦层修正减少了叶尖周围的细暗线。相邻帧变化是原片配准诊断，不能替代光学参考。",
            "动态跟焦小幅提升，拉焦略降。旧 48 段在单深度照片背景上退步。保留默认算法，继续追查近层切换这一上游原因。",
        ],
        files=dict(
            summary="outputs/" + root.name + "/汇总.md",
            snapshot="/cross-steps/index.html",
            film="/through/index.html",
            program="scripts/route3_ff_query/edge_cross_bench.py",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--record", required=True, type=Path)
    args = cli.parse_args()
    payload = (
        json.dumps(rounded(audit(args)), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if len(payload.encode()) > 300000:
        raise ValueError("Keep large details in outputs")
    once(args.record, payload)
    print("bytes", len(payload.encode()))
