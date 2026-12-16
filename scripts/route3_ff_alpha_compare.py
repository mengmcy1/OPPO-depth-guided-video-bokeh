"""Re-pair data rather than comparing run averages with different valid cases."""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from route3_ff_alpha_data import ROOT, RUN, put
from route3_ff_atb_review import SIZES, common, frames

FF = ROOT / "outputs/route3-feedforward-2026-12-16/evaluation-v3"
SUPPORT = ROOT / "outputs/route3-v2data-ffgs-baselines-camfix-2026-11-30/optical-support"


def pool(rows, key):
    n = sum(row[key]["pixels"] for row in rows)
    s = sum(row[key]["sse"] for row in rows)
    return float(10 * np.log10(3 * n / s))


def full_ssim(x, y):
    def mean(t):
        return cv2.GaussianBlur(t, (11, 11), 1.5)[5:-5, 5:-5]

    x, y = x.astype("f"), y.astype("f")
    a, b = mean(x), mean(y)
    return float(
        np.mean(
            (2 * a * b + 0.01**2)
            * (2 * (mean(x * y) - a * b) + 0.03**2)
            / ((a * a + b * b + 0.01**2) * (mean(x * x) + mean(y * y) - a * a - b * b + 0.03**2))
        )
    )


@torch.inference_mode()
def paired(archive):
    from route3_ldr_u1r import model
    from route3_upper_bound_evaluate import score

    os.environ.setdefault("TORCH_HOME", str(ROOT.parent / ".cache/torch"))
    metric = model()
    torch.set_num_threads(2)
    atb = {
        (r["scene"], r["case"]): r["metrics"]
        for r in json.loads((archive / "scores.json").read_text())["rows"]
        if r["method"] == "any2bokeh-native" and r["mode"] == "P"
    }
    data = []
    missing = []
    for p in sorted(FF.glob("development-*/*/report.json")):
        meta = json.loads(p.read_text())
        name = meta["name"]
        with np.load(SUPPORT / name / (p.parent.name + ".npz")) as support:
            for c in meta["scores"]:
                if c["variant"] != "layers" or c["mode"] != "P":
                    continue
                cid = c["key"]
                if (name, cid) not in atb:
                    missing.append([name, cid])
                    continue
                other = atb[name, cid]
                regions = c["scores"]
                assert other.keys() == regions.keys()
                masks = {k: support[f"{cid}/{k}"] for k in regions}
                truth = support[f"{cid}/truth"]
                if c["stop"] == 1.4:
                    rgb = np.load(p.parent / (cid + "-layers.npy"))
                    with np.load(
                        archive / "predictions/any2bokeh-native" / name / (p.parent.name + ".npz")
                    ) as a:
                        baseline = a[cid + "/P"]
                    res = score(rgb, truth, masks, metric)
                    for k in masks:
                        np.testing.assert_allclose(res[k]["sse"], regions[k]["sse"], rtol=2.0e-5)
                        regions[k]["patch_lpips"] = res[k]["patch_lpips"]
                    for arr, values in [(baseline, other), (rgb, regions)]:
                        values["full_image"]["ssim"] = full_ssim(arr, truth)
                        np.testing.assert_allclose(
                            np.square(arr.astype("float64") - truth).sum(),
                            values["full_image"]["sse"],
                            rtol=2.0e-5,
                        )
                for key, v in regions.items():
                    assert v["pixels"] == other[key]["pixels"] == int(masks[key].sum())
                    if v["pixels"] > 0:
                        data.append(
                            {
                                "id": name,
                                "case": cid,
                                "stop": c["stop"],
                                "region": key,
                                "v3": v,
                                "atb": other[key],
                            }
                        )
    totals = {}
    for stop in [1.4, 2.0]:
        for region in ["near_in_focus", "far_recoverable", "boundary_2px", "full_image"]:
            rows = [r for r in data if r["region"] == region and r["stop"] == stop]
            names = sorted({r["id"] for r in rows})
            deltas = []
            for name in names:
                take = [r for r in rows if r["id"] == name]
                deltas.append(pool(take, "v3") - pool(take, "atb"))
            item = {
                "v3": pool(rows, "v3"),
                "atb": pool(rows, "atb"),
                "n": len(rows),
                "scenes": len(names),
                "win": int((np.array(deltas) > 0).sum()),
                "median": float(np.median(deltas)),
            }
            if stop == 1.4:
                for m in ["v3", "atb"]:
                    item[m + "_lpips"] = float(
                        np.average([r[m]["patch_lpips"] for r in rows], weights=[r[m]["pixels"] for r in rows])
                    )
                    if region == "full_image":
                        item[m + "_ssim"] = float(np.mean([r[m]["ssim"] for r in rows]))
            totals[f"{stop}/{region}"] = item
            print(stop, region, item, flush=True)
    put(RUN / "paired-details.json", {"observations": data, "unpaired": missing})
    put(RUN / "paired.json", totals)


def real():
    """Author edge metric on common decoded frames. This is not the full DAVIS ranking."""
    from evaluate_davis_vepi import author_module
    from route3_ff_alpha_cost import WORK
    from route3_ff_atb import OUT
    from route3_ff_atb_report import residual
    from route3_ff_flicker import zones

    author = author_module(json.loads((ROOT / "configs/davis-eval-v2.json").read_text()))
    folder = ROOT / "data/raw/DAVIS-2017/DAVIS/Annotations/Full-Resolution"

    def frame_scores(code, j, row):
        name = "blackswan" if code == "swan" else code
        with Image.open(folder / name / f"{j - 1:05}.png") as f:
            mask = (np.array(f) > 0).astype("uint8") * 255
        mask = cv2.resize(mask, (1024, 576), interpolation=cv2.INTER_LINEAR) > 127
        assert mask.any()
        m = cv2.dilate(mask.astype("uint8"), np.ones((5, 5), "uint8"))
        z = zones(mask, code)
        reference = row["raw"]
        em = author.edge_map(reference[:, :, ::-1])
        r = residual(reference)
        ans = {}
        for key, rgb in row.items():
            if key == "raw":
                continue
            hp = residual(rgb)
            ans[key] = {
                "vepi": float(author.correlation(em, author.edge_map(rgb[:, :, ::-1]), m)),
                "bg_texture": float(hp[z["distant"]].mean() / r[z["distant"]].mean()),
                "fg_texture": float(hp[z["core"]].mean() / r[z["core"]].mean()),
            }
        return ans

    def averages(data):
        return {k: {m: float(np.mean([r[k][m] for r in data])) for m in data[0][k]} for k in data[0]}

    clips = {}
    for code, n in SIZES.items():
        cap = cv2.VideoCapture(str(OUT.parent / "route3-ff-pupil-2026-12-16" / code / "bokeh.mp4"))
        rows = []
        for j, row in frames(code, ["raw", "atb", "C", "vda"]):
            ok, bgr = cap.read()
            assert ok
            row["hq"] = bgr[:, :, ::-1]
            rows.append(frame_scores(code, j, common(row)))
        assert len(rows) == n
        cap.release()
        clips[code] = rows
        print(code, averages(rows), flush=True)
    put(RUN / "real-each.json", clips)
    put(RUN / "real.json", {k: averages(rows) for k, rows in clips.items()})
    if (WORK / "atb-d2-rgb.npy").is_file():
        same = {}
        for m in ["atb-d2", "C", "hq", "alpha"]:
            same[m] = np.load(WORK / (m + "-rgb.npy"), mmap_mode="r")
        shared = []
        for j in range(25):
            bgr = cv2.imread(str(OUT / "swan/input" / f"{j + 1:05}.png"))
            values = {m: y[j] for m, y in same.items()}
            values["raw"] = cv2.resize(bgr, (1024, 576), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            shared.append(frame_scores("swan", j + 1, values))
        put(WORK / "common25.json", averages(shared))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    cv2.setNumThreads(1)
    a = parser.parse_args()
    if a.archive:
        paired(a.archive)
    else:
        real()
