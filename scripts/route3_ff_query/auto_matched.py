"""Cross the renderer and prior with no externally supplied click on the 48 clips.

Each front end recomputes segmentation prompts, masks, focus and guided
disparity from the corresponding input-only prior. The shared ATB lens
controls are materialized only after checking the original rack metadata.
"""

import argparse
import time

import cv2
import numpy as np
from route3_ff_optics.data import dump

from .automatic import controls
from .inputs import DEST
from .more_inputs import MORE, codes, prompt_stem
from .reliability import interaction
from .stats import db, paired, read, video_rows, video_summary, with_extra_flow
from .tables import numeric, write_csv

PRIORS = ("vda", "dpL")
METHODS = {
    name: {p: pattern.format(p) for p in PRIORS}
    for name, pattern in [
        ("ATB", "ATB-cluster-{}"),
        ("rack", "cluster-{}-rack"),
        ("query", "cluster-{}-query"),
    ]
}
POINT = {
    "ATB": {"vda": "ATB-vda", "dpL": "ATB-dpL"},
    "rack": {"vda": "auto", "dpL": "point-dpL-rack"},
    "query": {"vda": "mv", "dpL": "point-dpL-query"},
}


def export(prior, keys):
    start = time.monotonic()
    for i, key in enumerate(keys, 1):
        root = MORE / key
        current, *_ = controls(root, prior, True, clustered=True, save_control=True)
        archived = read(root / f"cluster-{prior}.json")
        for k, v in current.items():
            if archived[k] != v:
                raise ValueError((key, k, "Lens or subject drift"))
        if i % 8 == 0 or i == len(keys):
            print("cameras", prior, i, round(time.monotonic() - start, 2), flush=True)


def assess_prompts(name, p):
    root = MORE / name
    key = prompt_stem(p)
    mask = np.load(root / (key + ".npy"), mmap_mode="r")
    info = read(root / (key + ".json"))
    metadata = read(root / f"cluster-{p}.json")
    external = read(root / f"ATB-cluster-{p}.json")
    if (
        metadata["focus"] != external["focus"]
        or external["k"] != 16
        or metadata["prompt"] != key
        or metadata["prior"] != p
    ):
        raise ValueError((name, p))
    with np.load(root / f"camera-cluster-{p}.npz") as controls:
        np.testing.assert_array_equal(metadata["focus"], controls["focus"])
    gt = np.unpackbits(np.load(root / "masks.npy"), axis=2).astype(bool)
    if mask.shape != gt.shape or mask.shape != (25, 720, 1280):
        raise ValueError("Masks differ in time or space")
    iou = (mask & gt).sum((1, 2)) / np.maximum(1, (mask | gt).sum((1, 2)))
    with np.load(root / f"camera-{p}.npz") as z:
        original = z["focus"]
    # The normalized rack coordinates are prescribed and identical. The
    # estimated input disparity and guides can still differ substantially.
    np.testing.assert_allclose(original, metadata["focus"], rtol=0, atol=1e-6)
    return {
        "IoU": float(iou.mean()),
        "lost": len(info["lost"]),
        "points": len(info["points"]),
        "first": info["points"][0],
        "blocker": metadata["blocker"],
    }


def attribution(rows):
    """Quantify whether method differences arise near the silhouette or in the background."""
    from src.ff_disparity import RADIUS

    regions = ("core", "contour", "background")
    output = {}
    data = []
    for p in PRIORS:
        predicted = rows[METHODS["query"][p]]
        for title in ("ATB", "rack"):
            reference = rows[METHODS[title][p]]
            contributions = []
            values = []
            for name in codes():
                a, b = predicted[name], reference[name]
                difference = float(a["mean"]["PSNR"] - b["mean"]["PSNR"])
                values.append(difference)
                parts = [a["sse"][s][1] - b["sse"][s][1] for s in regions]
                total = a["sse"]["full"][1] - b["sse"]["full"][1]
                np.testing.assert_allclose(sum(parts), total, rtol=1e-5, atol=0.002)
                contributions.append(parts)
                data.append([name, p, title, difference, *parts, total])
            delta = np.array(contributions)
            table = {}
            for label, mask in [
                ("all", np.ones(len(delta), bool)),
                ("gain", np.asarray(values) > 0),
                ("loss", np.asarray(values) <= 0),
            ]:
                table[label] = {
                    "n": int(mask.sum()),
                    **dict(zip(regions, delta[mask].sum(0).tolist(), strict=True)),
                }
            output[p + "-" + title] = table
    write_csv(
        "automatic-sse.csv",
        [
            "片段",
            "先验",
            "对照",
            "Query 片段 PSNR 增量",
            "主体内部 SSE 增量",
            "轮廓带 SSE 增量",
            "外部 SSE 增量",
            "全图 SSE 增量",
        ],
        data,
    )
    examples = {}
    for name, frame in (("take-29", 3), ("take-33", 23)):
        folder = MORE / name
        track = np.unpackbits(np.load(folder / "masks.npy", mmap_mode="r")[frame - 1], axis=1).astype(bool)
        with np.load(folder / "camera-cluster-vda.npz") as params:
            r = np.abs(params["q"][frame - 1].astype(np.float32) / 255 - params["focus"][frame - 1]) * (
                RADIUS * 0.8
            )
        radius = cv2.resize(r, (1024, 576), interpolation=cv2.INTER_AREA)
        from src.ff_alpha import distance

        ext = cv2.resize((distance(track) < -8).astype("f"), (1024, 576), interpolation=cv2.INTER_AREA)
        v = next(row for row in data if row[:3] == [name, "vda", "ATB"])
        examples[name] = {
            "frame": frame,
            "background_radius_p10_p50_p90": np.percentile(radius[ext > 0.999], [10, 50, 90]).tolist(),
            "psnr": v[3],
            "delta_sse": v[4:],
            "iou": assess_prompts(name, "vda")["IoU"],
        }
    return {"groups": output, "examples": examples}


def measures():
    clips = codes()
    rows = with_extra_flow(video_rows(["more", "large", "large-ATB", "clustered", "auto-shared"]))
    arms = [m for t in (METHODS, POINT) for a in t.values() for m in a.values()]
    assert len(set(arms)) == 12
    terms = {}
    data = []
    for key in clips:
        meta = {p: assess_prompts(key, p) for p in PRIORS}
        terms[key] = meta
        for title, arm in METHODS.items():
            for p in PRIORS:
                r = rows[arm[p]][key]
                x = r["mean"]
                assert len(r["frame_mse"]) == 25 and len(r["pair_fd"]) == 24
                data.append(
                    [
                        key,
                        title,
                        p,
                        meta[p]["points"],
                        meta[p]["lost"],
                        numeric(meta[p]["IoU"]),
                        meta[p]["blocker"],
                        *[numeric(x[m]) for m in ("PSNR", "SSIM", "LPIPS", "RM", "FD")],
                        numeric(db(*r["sse"]["boundary"])),
                        numeric(db(*r["sse"]["noncut_boundary"])),
                    ]
                )
    write_csv(
        "automatic-matched.csv",
        [
            "片段",
            "渲染器",
            "先验",
            "自动正点数",
            "空帧数",
            "主体交并比",
            "启用近处遮挡层",
            "PSNR",
            "SSIM",
            "LPIPS",
            "RM",
            "FD",
            "轮廓",
            "排除裁边的轮廓",
        ],
        data,
    )
    pairs = []
    for p in PRIORS:
        for a, b in (("query", "ATB"), ("rack", "ATB"), ("query", "rack")):
            pairs.append((METHODS[a][p], METHODS[b][p]))
        for method in METHODS:
            pairs.append((METHODS[method][p], POINT[method][p]))
    for method in METHODS:
        pairs.append((METHODS[method]["dpL"], METHODS[method]["vda"]))
    data = {k: rows[k] for k in arms}
    quality = video_summary(data, comparisons=pairs)
    prompts = {}
    for p in PRIORS:
        observations = [r[p] for r in terms.values()]
        iou = np.array([r["IoU"] for r in observations])
        prompts[p] = {
            "n": len(iou),
            "mean": float(iou.mean()),
            "median": float(np.median(iou)),
            "lost": sum(r["lost"] for r in observations),
            "under_0.1": int((iou < 0.1).sum()),
            "blocker": sum(r["blocker"] for r in observations),
        }
    prompts["same_primary"] = sum(r["dpL"]["first"] == r["vda"]["first"] for r in terms.values())
    prompts["pair"] = paired(
        [r["dpL"]["IoU"] for r in terms.values()], [r["vda"]["IoU"] for r in terms.values()], bootstrap=True
    )
    out = {
        "scores": quality,
        "interaction": interaction(rows, METHODS, clips),
        "tracking": prompts,
        "attribution": attribution(rows),
    }
    dump(DEST / "statistics/auto-shared.json", out)
    print(prompts)
    for title, v in quality["metrics"].items():
        print(title, v["mean"], v["pooled"]["boundary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=["cameras", "stats"])
    p.add_argument("--prior", choices=PRIORS)
    p.add_argument("--clips", nargs="+")
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.job == "cameras":
        for prior in [args.prior] if args.prior else PRIORS:
            export(prior, args.clips or codes())
    else:
        measures()
