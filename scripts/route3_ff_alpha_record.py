"""Combine held-out coverage tests, real frame diagnostics, paired scores and cost reports."""

import json
from pathlib import Path

import cv2
import numpy as np
from route3_ff_alpha_data import ROOT, RUN, put
from route3_ff_edge_report import SCENES, measure
from route3_ff_edge_review import EDGE, WINDOWS


def read(p):
    return json.loads((RUN / p).read_text())


def controls():
    result = {}
    direct = read("rim-summary.json")
    for code, index, number, *_ in SCENES:
        key = f"{code}{number}"
        start, stop, _ = WINDOWS[code][index]
        prev = None
        steps = []
        outer = []
        for n in range(start, stop + 1):
            file = Path(code) / f"{n:02}.npz"
            data = dict(np.load(EDGE / file))
            for name in ["binary", "crops", "supplement"]:
                with np.load(RUN / name / file) as more:
                    if "base_check" in more:
                        assert more["base_check"] < 0.001 and more["zero_mae"] == 0
                    data.update(more)
            step, prev = measure(data, code, n, prev)
            steps.append(step)
            ring = (data["distance"] <= -3) & (data["distance"] >= -8)
            y = {
                k: cv2.cvtColor(data[k].astype("f"), cv2.COLOR_RGB2GRAY)[ring]
                for k in ["learned", "binary", "hq"]
            }
            outer.append(
                [
                    data["alpha"][ring].mean(),
                    abs(y["learned"] - y["hq"]).mean(),
                    abs(y["binary"] - y["hq"]).mean(),
                    abs(y["learned"] - y["binary"]).mean(),
                ]
            )
        metrics = {
            k: {
                item: float(np.mean([row[k][item] for row in steps if item in row[k]])) for item in steps[-1][k]
            }
            for k in ["binary", "learned", "guard", "blur", "hq", "atb"]
        }
        for k in ["learned", "blur", "hq", "atb"]:
            for item in metrics[k]:
                np.testing.assert_allclose(metrics[k][item], direct[key][k][item])
        metrics["outside_3_to_8px"] = dict(
            zip(
                ["mean_alpha", "learned_vs_hq", "binary_vs_hq", "learned_vs_binary"],
                np.mean(outer, axis=0).astype(float).tolist(),
            )
        )
        result[key] = metrics
    return result


def main():
    stages = {
        name: read("cost/" + name + ".json")
        for name in ["track", "vda", "da3", "geometry", "atb", "C", "hq", "alpha", "C720", "hq720"]
    }
    costs = {}
    for method in ["atb", "C", "hq", "alpha", "C720", "hq720"]:
        use = ["track"]
        if method != "atb":
            use += ["da3", "geometry"]
        if not method.startswith("C"):
            use.append("vda")
        use.append(method)
        costs[method] = {
            "stages": use,
            "staged_s": sum(stages[k]["elapsed_s"] for k in use),
            "allocated_gib": max(stages[k]["allocated"] for k in use),
            "reserved_gib": max(stages[k]["reserved"] for k in use),
            "given_inputs_s": stages[method]["ready_s"],
        }
    details = read("paired-details.json")
    assert len(details["unpaired"]) == 26
    record = {
        "base": "71be9a6",
        "device": "RTX 5090 (32 GiB), CUDA_VISIBLE_DEVICES=0",
        "date": "2026-12-16",
        "data": "Animal images from A manifest train (717) and dev (91), disjoint original IDs. AM-2k, Li et al. Bridging Composite and Real: Towards End-to-end Deep Image Matting. https://arxiv.org/abs/2010.16188 . One positive point from maximum internal distance. SAM2.1 Large, best predicted score, no val contour prompt. Replace low-overlap training guides only. No independent test.",
        "guides": read("guides/summary.json"),
        "train": read("fit/fit.json"),
        "training": "112px crops, L1 + 0.4 L2 + 0.35 gradient L1. 40% synthetic motion exposure, random length 2-15 px. Signed-distance residual on RGB, local estimated colours and coarse guide. Final checkpoint, no clip tuning.",
        "validation": "Per-image MAE then mean, 8px guide band. Motion = synthetic 10px line blur with same guide. Colour uses prior solver on two assigned depths, not full pipeline.",
        "dev": read("dev/summary.json"),
        "real": "Prespecified 22 local frames. 720p before codec, ATB bicubic. +/-2px track band, 4-16px interior. Metric definitions as route3-ff-rim-2026-12-16. Supplemental guard post hoc. Three control configurations plus the earlier original. K96 unchanged. 4 closed-pupil and 4 baseline checks per configuration, 0 error at displayed precision.",
        "rim": controls(),
        "paired_development": read("paired.json"),
        "pairing": "Common cases from v3 evaluation-v3 and 2026-11-30 any2bokeh-native. 74 of 87 per aperture (14 development scenes). P focussing, different adapters, no SAM or learned alpha. ATB uses P1 fitted against reference and 60 frames. Pooled display RGB PSNR, 64x64 AlexNet LPIPS weighted by region, full RGB SSIM 11x11 Gaussian sigma1.5 valid mean. v3 full renders archived at f/1.4 only.",
        "real_appearance": read("real.json"),
        "same_25": read("cost/common25.json"),
        "edge_metric": "Author Sobel-magnitude correlation in 5x5 dilated DAVIS mask. Common 1024x576 grid. 4 sequences averaged equally; high-frequency ratios use interior and distant background. Not the official MP4 benchmark. The 25-frame measurement uses unencoded results from serial cost run and identically configured ATB memory replay.",
        "cost_scope": "One 25-frame blackswan clip, RGB720 input, staged serial runs. given_inputs_s = trigger processing with depth or caches available and model initialized, ending at CPU RGB. staged_s includes per-stage initialization and intermediate IO but not process startup or final video encoding. No throughput claims beyond this clip. Peaks by stage, never added.",
        "cost": costs,
        "stages": stages,
        "memory_probe": read("cost/atb-memory.json"),
        "history": "2026-09-30 PPT pp. 6–7, original W8/D8 stride4 RTX PRO 6000. 38.47 GiB sampled vs 34.29 allocated. 2026-10-16 table version pp. 6–9, RTX 4090 D 42.14 GiB sampled. Skip-divide experiment independent of W4/D2.",
        "decision": "Subjective review prefers the previous 3DGS+VDA image. Visible transparent rim, negative temporal cases and added cost. Keep original demo and C defaults. Do not deploy learned variant or guard. Coverage predictor retained for research.",
        "artifacts": {
            "root": str(RUN.relative_to(ROOT)),
            "review": "review/index.html",
            "weights": "fit/alpha.pt",
            "paired": "paired-details.json",
            "summary": "汇总.md",
        },
    }
    path = ROOT / "03_实验记录/records" / f"{RUN.name}.json"
    assert len(json.dumps(record, indent=2, ensure_ascii=False).encode()) < 300000
    put(path, record)
    print(path.stat().st_size, "bytes")
    for name, row in record["rim"].items():
        print(
            name,
            round(row["learned"]["temporal"], 3),
            round(row["guard"]["temporal"], 3),
            round(row["outside_3_to_8px"]["mean_alpha"], 4),
        )


if __name__ == "__main__":
    main()
