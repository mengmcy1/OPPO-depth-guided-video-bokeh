"""Evaluate on predicted and annotated contours separately, including texture reappearance.

All frozen videos are generated before evaluation. Labels are never input
to the renderer. The exterior echo diagnostic measures the component of
a change aligned with high frequency detail removed by A; it is not ground truth.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import cv2
import numpy as np
from evaluate_davis_vepi import author_module
from PIL import Image
from route3_ff_atb import OUT, ROOT, origin, put
from route3_ff_atb_review import SIZES

from route3_ff_motion.cache import CODES, RUN
from route3_ff_motion.new import COUNT, NEW, POINTS
from route3_ff_motion.probe import lum
from route3_ff_motion.scores import average, full_measure
from src.ff_alpha import distance
from src.ff_motion import byte, srgb


def load_images(code, j, folders, atb=True):
    path = (NEW if code in POINTS else OUT) / code
    with np.load(RUN / f"cache/{code}/{j:03}.npz") as a:
        d = {k: a[k].astype("f") for k in ("distance", "free")}
        d.update(raw=a["raw"], base=byte(srgb(a["base"].astype("f"))))
    methods = {"base": d["base"]}
    source = {}
    if atb:
        src = cv2.imread(str(path / f"atb/{j:05}.png"))
        assert src.shape == (576, 1024, 3)
        source["atb"] = src[:, :, ::-1]
        methods["atb"] = cv2.resize(src, (1280, 720), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
    for f in folders:
        with np.load(RUN / f / code / f"{j:03}.npz") as v:
            for k in v.files:
                if k in methods:
                    raise ValueError(k)
                methods[k] = v[k]
    return d, methods, source


def check_annotation(code, j):
    name = "blackswan" if code == "swan" else code
    path = ROOT / "data/raw/DAVIS-2017/DAVIS/Annotations/Full-Resolution" / name / f"{j - 1:05}.png"
    with Image.open(path) as f:
        raw = np.array(f)
    union = (raw > 0) & (raw < 255)
    assert union.any() and union.ndim == 2
    gt = cv2.resize(union.astype("uint8"), (1280, 720), interpolation=cv2.INTER_NEAREST_EXACT) > 0
    vepi = cv2.resize(union.astype("uint8") * 255, (1024, 576), interpolation=cv2.INTER_LINEAR)
    return gt, cv2.dilate(vepi, np.ones((5, 5), "uint8")) > 127


def check_single(code, author, folders, tag, atb):
    count = COUNT if code in POINTS else SIZES[code]
    dest = RUN / tag
    path = dest / f"{code}.json"
    if path.exists():
        return json.loads(path.read_text())["summary"]
    rows = []
    prev = None
    prev_track = None
    for j in range(1, count + 1):
        d, methods, archive = load_images(code, j, folders, atb)
        truth, support = check_annotation(code, j)
        manual = distance(truth)
        track = d["distance"] > 0
        raw = d["raw"]
        ref = lum(raw)

        def detail(g):
            return g - cv2.blur(g, (5, 5))

        A = detail(lum(d["base"]))
        raw_minus = detail(ref) - A
        uncertain = (manual <= -2) & (manual >= -12) & (d["distance"] < 0) & (abs(d["free"]) > 2)
        key = raw_minus[uncertain]
        echo_denom = float(np.dot(key, key))
        ref_edge = author.edge_map(cv2.resize(raw[:, :, ::-1], (1024, 576), interpolation=cv2.INTER_AREA))
        band = abs(manual) <= 2
        retro = abs(d["distance"]) <= 2
        flow = None
        if j > 1:
            flowroot = NEW if code in POINTS else origin(code).parent
            with np.load(flowroot / f"flow-{code}/{j - 1:02d}.npz") as v:
                flow = v["p"], v["valid"]
        # For time comparisons use all previous annotated contour pixels with reliable flow.
        metrics, now = full_measure(raw, manual, methods, prev, flow)
        for k, y in methods.items():
            resized = archive[k] if k in archive else cv2.resize(y, (1024, 576), interpolation=cv2.INTER_AREA)
            metrics[k]["vepi"] = float(
                author.correlation(ref_edge, author.edge_map(resized[:, :, ::-1]), support)
            )
            recover = (detail(lum(y)) - A)[uncertain]
            metrics[k]["echo_num"] = float(np.dot(key, recover))
            metrics[k]["echo_gray_gt10"] = int(
                ((abs(recover) > 10) & (recover * key > 0) & (abs(key) > 10)).sum()
            )
            if j > 1:
                p, valid = flow
                s = prev_track & valid
                delta = prev[1][k] - cv2.remap(now[1][k], p, None, cv2.INTER_LINEAR)
                if s.any():
                    metrics[k]["track_temporal"] = float(abs(delta[s]).mean())
        prev = now
        prev_track = retro
        rows.append(
            {
                "j": j,
                "joint": int((truth & track).sum()),
                "either": int((truth | track).sum()),
                "edge": int(band.sum()),
                "echo_den": echo_denom,
                "near_background": int(uncertain.sum()),
                "scores": metrics,
            }
        )
    out = average([r["scores"] for r in rows])
    for k, v in out.items():
        v["echo"] = sum(r["scores"][k]["echo_num"] for r in rows) / max(1.0, sum(r["echo_den"] for r in rows))
        v["reintroduced_per_10k"] = (
            1.0e4
            * sum(r["scores"][k]["echo_gray_gt10"] for r in rows)
            / max(1, sum(r["near_background"] for r in rows))
        )
        del v["echo_num"], v["echo_gray_gt10"]
    summary = {
        "n": count,
        "iou": float(np.mean([r["joint"] / r["either"] for r in rows])),
        "outer": sum(r["near_background"] for r in rows),
        "metrics": out,
    }
    put(path, {"summary": summary, "rows": rows})
    print(
        code,
        "IoU",
        round(summary["iou"], 3),
        [(k, round(v["temporal"], 3), round(v["echo"], 3)) for k, v in out.items()],
        flush=True,
    )
    return summary


def main(tag, folders, extra, atb):
    cv2.setNumThreads(1)
    author = author_module(json.loads((ROOT / "configs/davis-eval-v2.json").read_text()))
    (RUN / tag).mkdir(exist_ok=True)
    evaluate = partial(check_single, author=author, folders=folders, tag=tag, atb=atb)
    codes = list(POINTS) if extra else CODES
    with ThreadPoolExecutor(3) as pool:
        stats = dict(zip(codes, pool.map(evaluate, codes), strict=True))
    put(
        RUN / tag / "summary.json", {"clips": stats, "average": average([d["metrics"] for d in stats.values()])}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--without-atb", action="store_true")
    a = parser.parse_args()
    main(a.tag, a.folders, a.extra, not a.without_atb)
