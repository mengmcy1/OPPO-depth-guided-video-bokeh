"""Match the subjective blur scale of ATB once on the original 50 clips.

No annotation or image quality score can affect patch selection or the
calibration. The resulting gain is fixed when evaluating the other clips.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_disparity import RADIUS
from src.ff_video_io import dump

from .extra_defocus import earlier
from .extra_radius import TIMES, bank, equivalent, zones
from .motion_variants import PRIORS
from .stats import read
from .subject_review import support


def distribution(templates, images, which):
    if not which.any():
        return {}
    out = {}
    for method, img in images.items():
        stats = equivalent(templates, img)
        out[method] = {k: stats[k][which].tolist() for k in ("radius", "correlation", "residual")}
    return out


def regions(source, track, q, anchor):
    signed = (
        cv2.resize(q.astype("f") / 255.0, (1024, 576), interpolation=cv2.INTER_LINEAR) - float(anchor)
    ) * (RADIUS * 0.8)
    mask = support(track)
    interior, level = zones(source, signed, mask, np.zeros_like(mask))
    return interior["exterior"] & (level <= -3.0), level


def raw_rgb(source, k, j):
    file = source / f"eval/{k}/rgb/{j:05}.jpg"
    bgr = cv2.imread(str(file))
    if bgr is None:
        raise OSError(file)
    return cv2.resize(bgr, (1024, 576), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]


def collect(rows):
    if not rows:
        return None
    keys = list(rows[0]["fit"])
    size = sum(len(r["prior"]) for r in rows)
    record = {
        tag: {
            field: float(np.median([x for r in rows for x in r["fit"][tag][field]]))
            for field in ("radius", "correlation", "residual")
        }
        for tag in keys
    }
    return dict(
        n=size,
        frames=len(rows),
        estimate=record,
        prior=float(np.median([v for r in rows for v in r["prior"]])),
    )


def analyze(job):
    args, k = job
    cv2.setNumThreads(1)
    dest = args.out / f"calibration/{k}.json"
    if dest.exists():
        return read(dest)["summary"]
    anchors = {p: earlier(args, k, p) for p in PRIORS}
    rows = {p: [] for p in PRIORS}
    for j in TIMES:
        raw = raw_rgb(args.source, k, j)
        templates = bank(raw)
        for p, (track, q, a, images) in anchors.items():
            selected, level = regions(raw, track[j], q[j], a[j])
            if selected.any():
                base, atb = images(j)
                fit = distribution(templates, {"base": base, "atb": atb}, selected)
                rows[p].append({"index": j, "prior": level[selected].tolist(), "fit": fit})
    summary = {p: collect(rows[p]) for p in PRIORS}
    dump(dest, dict(code=k, summary=summary, rows=rows))
    print(k, {p: (summary[p] or {}).get("n", 0) for p in PRIORS}, flush=True)
    return summary


def calibration(summary, metric="radius"):
    relevant = {
        k: v["estimate"] for k, v in summary.items() if v is not None and v["estimate"]["base"][metric] > 0
    }
    ratio = {k: v["atb"][metric] / v["base"][metric] for k, v in relevant.items()}
    if not ratio:
        raise ValueError("Empty scale calibration")
    gain = float(np.median(list(ratio.values())))
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("Invalid estimate")
    return dict(gain=gain, n=len(ratio), ratio=ratio, missing=sorted(set(summary) - set(relevant)))


def run(args):
    keys = sorted(read(args.guard))
    if len(keys) != 50:
        raise ValueError("Require 50 original videos")
    with ProcessPoolExecutor(args.workers) as ex:
        rows = dict(zip(keys, ex.map(analyze, [(args, k) for k in keys]), strict=True))
    decision = {}
    for p in PRIORS:
        values = {k: r[p] for k, r in rows.items()}
        decision[p] = dict(main=calibration(values), alternative=calibration(values, "correlation"))
        r = decision[p]["main"]
        print(p, r["n"], r["gain"], r["missing"], decision[p]["alternative"]["gain"], flush=True)
    f = args.out / "calibration.json"
    if f.exists():
        assert decision == read(f)
    else:
        dump(f, decision)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for f in ("source", "data", "guard", "real", "visibility", "poles", "out", "earlier", "baseline"):
        cli.add_argument("--" + f, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    run(cli.parse_args())
