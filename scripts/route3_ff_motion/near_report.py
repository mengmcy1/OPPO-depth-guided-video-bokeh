"""Combine the matched foreground loss experiments. Keep per-frame diagnostic tensors off Git."""

import argparse
import json

import numpy as np

from route3_ff_motion.camera_report import ROOT, tidy
from route3_ff_motion.rack_atb import OUT, POLE, REAL
from route3_ff_motion.rack_report import pool

DEST = OUT.parent / "route3-ff-balance-2026-12-17"
SETS = ("sequence", "thin", "slant", "behind")
ZONES = ("near_edge", "over_subject", "over_far", "elsewhere", "full")
AB = {
    "score": ["old", "free", "balanced", "linked"],
    "counter": ["old", "balanced", "empty", "rear"],
    "local": ["old", "balanced", "witness", "thin"],
}


def read(name):
    return json.loads((DEST / name).read_text())


def pooled(rows, k, zone):
    columns = rows[0]["keys"]
    i = 1 + columns.index(k)
    d = 1 + len(columns)
    return pool([np.take(f["error"][zone], [0, i, d, d + i]) for x in rows for f in x["frames"]])


def reduce_group(folder, group):
    ids = [group + "-" + c[-2:] for c in POLE]
    rows = [read(folder + "/" + name + ".json") for name in ids]
    keys = AB[folder]
    assert all(x["keys"] == keys and len(x["frames"]) == 11 for x in rows)
    detail = {
        c: {zone: x["scores"][zone] for zone in ("near_edge", "full")} for c, x in zip(ids, rows, strict=True)
    }
    coverage = {}
    for k in keys:
        counts = [np.asarray(f["coverage"][k], float) for x in rows for f in x["frames"]]
        region = {}
        if folder != "score":
            for band in ("exposed", "mixed", "occluded"):
                areas = [f["location"][band] for x in rows for f in x["frames"]]
                total = sum(r["n"] for r in areas)
                region[band] = {"n": total, "rate": sum(r[k] for r in areas) / total if total else None}
        coverage[k] = dict(
            on_strip=np.mean([r[0] for r in counts]),
            outside_strip=np.mean([r[1] for r in counts]),
            radius_mae=None if group == "behind" else np.mean([r[2] for r in counts]),
            location=region,
        )
    return dict(
        pooled={z: {k: pooled(rows, k, z) for k in keys} for z in ZONES},
        coverage=coverage,
        clips=detail,
        zero_max=max(f["zero"] for x in rows for f in x["frames"]),
    )


def real(folder):
    result = {}
    for code in REAL:
        data = read(folder + "/" + code + ".json")
        assert data["keys"] == AB[folder]
        values = {}
        for k in data["keys"]:
            x = data["metrics"][k]
            values[k] = dict(
                temporal=x["temporal"],
                core=x["core"],
                outside=x["far"],
                active=np.mean([f[k][0] for f in data["changes"]]),
                pinhole_max=max(f[k][1] for f in data["changes"]),
            )
        result[code] = dict(n=data["n"], used_by_auto=data["automatic"], values=values)
    return result


def report():
    from route3_ff_motion.near_summary import dual, one_order, photometric

    fit = {
        k: {t: x for t, x in read(f"{k}/fit.json").items() if t not in ("history", "training_columns")}
        for k in ("balanced", "empty", "rear")
    }
    score = {s: {name: reduce_group(s, name) for name in SETS} for s in AB}
    clips = {s: real(s) for s in AB}
    for k in ("old", "balanced"):
        for group in SETS:
            a, b = score["score"][group], score["counter"][group]
            for name in ZONES:
                np.testing.assert_allclose(
                    a["pooled"][name][k], score["local"][group]["pooled"][name][k], rtol=0, atol=0.0001
                )
            for zone in ZONES:
                np.testing.assert_allclose(a["pooled"][zone][k], b["pooled"][zone][k], rtol=0, atol=0.0001)
            for code in a["clips"]:
                for zone in a["clips"][code]:
                    np.testing.assert_allclose(
                        a["clips"][code][zone][k], b["clips"][code][zone][k], rtol=0, atol=0.0001
                    )
        for code in REAL:
            a, b = clips["score"][code]["values"][k], clips["counter"][code]["values"][k]
            for name in a:
                np.testing.assert_allclose(
                    a[name], clips["local"][code]["values"][k][name], rtol=0, atol=0.00001
                )
            for metric in a:
                np.testing.assert_allclose(a[metric], b[metric], rtol=0, atol=0.00001)
    return tidy(
        dict(
            base="8ae9a2c",
            date="2026-12-17",
            config=dict(
                source_split="Same unoccluded 717 training and 91 dev foregrounds. Patches 2151 / 273.",
                arms=AB,
                keys=dict(
                    old="registered near layer",
                    free="missing-depth model, base weight .08",
                    balanced="same as free, base weight 1",
                    linked="balanced only in gap-connected regions",
                    empty="balanced plus matched no-occluder binary loss",
                    rear="balanced plus matched rear-order negative or no strip for moving background",
                    witness="connected component with positive disparity in a gap between two tracked pixels",
                    thin="witness plus insufficient interior thickness for a whole subject-focus blur disk",
                    tracked="thin with strict adjacent IoU>0.5 and three consecutive supported frames; median thin weight over track",
                ),
                seeds=dict(optimization=171227, positive=171228, negative=171229),
                negatives="Identical RGB, mask and disparity source before placing the occluder. Static-plate order swap uses transmittance 1-alpha and a relative depth fraction uniform on [0.2,0.8]. Negative binary loss coefficient .10. No second render loss.",
                schedule="All methods use 11 frames/clip, pull 2 to 10, 8 px at 720p, 32 lens locations at 576p. Four matched scenes reused in four configurations; no independent test set.",
                areas="PSNR dB and temporal residual MAE x255, pooled. Outside = >24 px from strip. Ground-truth alpha only used to score at inference.",
                coverage="Mean per frame over strip alpha >0.75 and outside <0.01. Behind is a false near activation. Exposed = underlying subject alpha <0.02, hidden >0.98. Same-strip PR uses fully exposed paired negative and the same position on its positive.",
                real="Forced three layers, optical-flow compensated original-relative change. No real GT. The auto gate is kept fixed and is only on in libby.",
                development="No extra DAVIS or independent 30-scene data; all comparison scores are for development.",
            ),
            fit=fit,
            validation=read("counter/validation.json"),
            ranking=read("counter/coverage-pr.json"),
            intervention=read("counter/intervention.json"),
            controlled=score,
            trajectory=one_order(),
            mixed=dual(),
            depth_order=read("mixed/order-check.json"),
            static_signal=photometric(),
            cli=read("entry/entry.json"),
            references=[
                "https://arxiv.org/abs/2311.04212",
                "https://arxiv.org/abs/2404.16035",
                "https://openaccess.thecvf.com/content_CVPR_2020/papers/Zhan_Self-Supervised_Scene_De-Occlusion_CVPR_2020_paper.pdf",
                "https://openaccess.thecvf.com/content/CVPR2025/papers/Yang_MatAnyone_Stable_Video_Matting_with_Consistent_Memory_Propagation_CVPR_2025_paper.pdf",
            ],
            conclusions=[
                "保留原自动版。可选 tracked 仅在原自动条件通过后使用。用同一薄层的相邻重叠关联决定是否修正，当前帧预测所有颜色。",
                "提高背景基础权重有益。额外去杆与换层训练降低了误报，也损失了弱信号召回，均未接入。",
                "原四段细杆的杆边与时序改善。双杆合成前杆合并提高，但后杆仍低于 ATB。没有证明真实隔栏闪烁改善，较宽杆有反例。",
                "静止颜色条件在无杆案例上有误报。当前方法缺少对快速移动薄物体及后杆深度的可靠观测。",
            ],
            real=clips,
            artifacts=dict(
                root=str(DEST.relative_to(ROOT)),
                review="OPPO-layer-order.html",
                sequence_review="OPPO-twin-bars.html",
                video="OPPO-twin-bars.mp4",
                release="OPPO-tracked-heads.zip",
                report="汇总.md",
                details=[
                    "score",
                    "counter",
                    "local",
                    "trajectory",
                    "mixed",
                    "entry",
                    "evidence",
                    "counter/histograms.npz",
                ],
                checkpoints=["balanced/net.pt", "empty/net.pt", "rear/net.pt"],
            ),
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    result = report()
    for key, value in result["ranking"]["summary"].items():
        print(key, "matched strip AP", round(value["same_strip"]["ap"], 5))
    for folder, rows in result["controlled"].items():
        print(folder, AB[folder])
        for group, row in rows.items():
            print(
                group,
                np.round(
                    [[row["pooled"][name][k][0] for k in AB[folder]] for name in ("near_edge", "full")], 3
                ),
            )
    if args.record:
        target = ROOT / "03_实验记录" / "records" / (DEST.name + ".json")
        blob = (json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()
        assert len(blob) < 300000 and str(ROOT).encode() not in blob
        assert (DEST / result["artifacts"]["review"]).exists()
        with target.open("xb") as f:
            f.write(blob)
        print("written bytes", len(blob))


if __name__ == "__main__":
    main()
