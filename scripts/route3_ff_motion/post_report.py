"""Compact fixed-focus near-response summary, using only aggregate or clip-level data."""

import argparse
import json

import numpy as np
from route3_ff_atb import ROOT

from route3_ff_motion.camera_report import tidy
from route3_ff_motion.post_factors import DEST
from route3_ff_motion.post_train import CONDITIONS, directory
from route3_ff_motion.rack_report import pool


def read(name):
    return json.loads((DEST / name).read_text())


def learned():
    fit = {}
    for tag in ["original", "normalized", "supervised"]:
        root = directory(tag)
        log = {}
        for method in CONDITIONS:
            row = json.loads((root / method / "fit.json").read_text())
            log[method] = {k: v for k, v in row.items() if k != "history"}
        a = json.loads((root / "trained-details.json").read_text())
        assert len(a["samples"]) == 364
        counts = {}
        for ratio in (0.0, 0.5, 0.85):
            m = np.array(a["metrics"]["bar"])[[z["ratio"] == ratio and z["near"] for z in a["samples"]]]
            assert len(m) == 91
            counts[ratio] = {}
            for k in CONDITIONS:
                value = 10 * np.log10(m[:, 1] / m[:, 1 + a["columns"].index(k)])
                counts[ratio][k] = dict(
                    median_db=np.median(value), win=(value > 1.0e-4).sum(), loss=(value < -1.0e-4).sum()
                )
        fit[tag] = dict(setup=log, pooled=json.loads((root / "trained.json").read_text())["dev"], paired=counts)
    return fit


def combine(samples, arms):
    result = {}
    keys = samples[0]["keys"]
    assert all(x["keys"] == keys for x in samples)
    for area in ("full", "edge", "near_edge", "over_subject", "over_far"):
        scores = {}
        for label, method in arms.items():
            i = keys.index(method)
            idx = [0, i + 1, len(keys) + 1, len(keys) + i + 2]
            rows = [np.take(y[area], idx) for x in samples for y in x["details"]]
            scores[label] = pool(rows)
        result[area] = scores
    return result


def clip_set():
    items = {k.stem: read(k.relative_to(DEST)) for k in sorted((DEST / "clips").glob("*.json"))}
    assert len(items) == 7
    poles = [item for item in items.values() if "near_edge" in item["metrics"]]
    plain = [
        "S32",
        "ATB",
        "normalized_spatial",
        "normalized_angular",
        "supervised_spatial",
        "supervised_angular",
    ]
    results = {"sharp": combine(poles, dict(zip(plain, plain, strict=True)))}
    clips = {k: dict(n=x["n"], metrics=x["metrics"]) for k, x in items.items()}
    for r in (50, 85):
        rows = []
        for p in sorted((DEST / "video").glob(f"pre{r}-??.json")):
            item = read(p.relative_to(DEST))
            rows.append(item)
            clips[p.stem] = dict(n=item["n"], gate=item["gate"], metrics=item["metrics"])
        assert len(rows) == 4
        choices = {k: "auto_" + k if "_" in k else k for k in plain}
        results[str(r)] = combine(rows, dict(input="input", **choices, given_variance="given_variance"))
    return dict(pooled=results, by_clip=clips)


def collect():
    x = read("decomposition.json")
    temporal = {k: v for k, v in x["comparisons"].items() if k in x["attribution"]}
    temporal.update(read("aligned.json")["scores"])
    pulse = read("sensitivity.json")
    entry = read("entry/entry.json")
    assert entry["direct"]["equal_cached"] and entry["swan"]["equal_prior"]
    for value in entry.values():
        checked = value.pop("checked")
        if checked:
            assert not np.any(checked)
            value.update(checked_count=len(checked), worst_pixel=0)
    return tidy(
        dict(
            base="6cbb548",
            date="2026-12-17",
            config=dict(
                task="Reduce extra flicker from foreground occlusions using RGB, track and relative depth at fixed focus.",
                phase="Same development subjects, 717 train and 91 dev in AM-2k. No independent test scenes or additional user-review clips.",
                inputs="Local virtual camera, f/1.4, split K32. Real post 720p registered, full tests 576p. Paired crops scored in the center 96x96. Pre-blurred inputs rerun SAM2 and VDA.",
                network="Current, input, base, centre/rim-weighted pupil averages with shared nonnegative weights. Spatial replaces both pupil candidates by the base and zeroes angular variation. Main R3 and auto gate frozen.",
                variants=[
                    "original unnormalized",
                    "normalized last hidden features",
                    "supervised normalized with vertex loss",
                ],
                training="Two crops/subject. Seed 171230, 2400 steps, batch 24, fixed EMA. GPU generator uses matched ray coordinates in front and behind. No true aperture ratio, layers or reference at inference.",
                controls="ATB W4 overlap2 decoder2 strength16. Given variance uses source ratio as privileged information to multiply the aperture by sqrt(1-ratio^2).",
                metrics="Pooled RGB PSNR dB, mean absolute change of the residual x255. Real values are diagnostics; report output-only and added luma separately. Pulse region chosen after viewing.",
                hardware="RTX 5090. Entry time excludes interpreter startup. Cached libby runs also write PNG. Memory is render-stage reserved.",
                tests="106 unittest cases passed. Chromium at 360 and 1300 CSS px.",
            ),
            post=dict(
                factors=x["factors"],
                signed_attribution=x["attribution"],
                registered=temporal,
                sensitivity=pulse,
            ),
            controls=read("optical-check.json"),
            crop_ablation=learned(),
            video=clip_set(),
            entry=entry,
            conclusions=[
                "固定跟焦绿柱的局部亮跳受左侧输入颜色影响。候选能减轻该现象，仍高于 ATB。",
                "两种直接损失训练均退回原算法。候选监督的光圈版对四段清晰输入杆边均有正收益。一般场景和默认设置不变。",
                "输入半径接近目标时，原片可同时优于 ATB 和当前固定强度算法。需要单独评估估计已有光圈的可行性。",
            ],
            references=[
                "https://perso.liris.cnrs.fr/nicolas.bonneel/consistency/",
                "https://arxiv.org/abs/2611.39933",
                "https://arxiv.org/abs/2606.31959",
            ],
            artifacts=dict(
                root=str(DEST.relative_to(ROOT)),
                report="汇总.md",
                review="OPPO-fixed-post.html",
                figure="OPPO-fixed-post.png",
                film="OPPO-fixed-post.mp4",
                weights="OPPO-fixed-heads.zip",
                raw="exchange-*.npz, trained-details.json, clips/, video/, entry/",
            ),
        )
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--record", action="store_true")
    args = a.parse_args()
    v = collect()
    for k, m in v["video"]["pooled"].items():
        print(k, m["full"], m["near_edge"])
    output = (json.dumps(v, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()
    assert len(output) <= 300000 and str(ROOT).encode() not in output
    print(len(output))
    if args.record:
        for k in ("report", "review", "figure", "film", "weights"):
            assert (DEST / v["artifacts"][k]).is_file()
        with (ROOT / "03_实验记录/records" / (DEST.name + ".json")).open("xb") as f:
            f.write(output)
