"""Held-out evaluation of nominal versus globally rescaled pupil size.

Score both settings against ATB at the same pixels. Calibration itself did
not use the semantic annotations. Keep separate measurements for predicted
far background and the earlier protocol excluding the annotation union.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_disparity import RADIUS
from src.ff_video_io import dump

from .extra_defocus import extension
from .extra_metrics import score_arrays, unique_stacks
from .extra_radius import TIMES, bank, equivalent, zones
from .motion_variants import PRIORS, frame_path
from .radius_calibrate import collect, raw_rgb, regions
from .radius_replay import gains
from .stats import read
from .subject_review import support

KEYS = ("base", "paired", "base_gain", "paired_gain", "atb")


def frame(args, k, p, j, load, *, group="extra"):
    base, atb = load(j)
    file = frame_path(args.readers / ("reader/" + group), k, p, j)
    if file.is_file():
        with np.load(file) as f:
            paired = base + f["paired"]
    else:
        paired = base
    outputs = "render" if group == "extra" else "examples"
    with np.load(frame_path(args.out / outputs, k, p, j)) as g:
        return dict(
            base=base, paired=paired, base_gain=base + g["base"], paired_gain=paired + g["paired"], atb=atb
        )


def measure(args, k, p, track, q, a, j, row):
    home = args.root / "source"
    raw = raw_rgb(home, k, j)
    use, value = regions(raw, track[j], q[j], a[j])
    lab = cv2.imread(str(home / f"eval/{k}/mask/{j:05}.png"), 0)
    if lab is None:
        raise ValueError((k, j))
    labels = support(lab > 127)
    d = (cv2.resize(q[j].astype("f") / 255.0, (1024, 576), interpolation=cv2.INTER_LINEAR) - a[j]) * (
        RADIUS * 0.8
    )
    zones_now, _ = zones(raw, d, support(track[j]), labels)
    zones_now["far_predicted"] = use
    tmpl = bank(raw)
    fits = {name: equivalent(tmpl, image) for name, image in row.items()}
    stats = {}
    for tag, hits in zones_now.items():
        if not hits.any():
            continue
        fit = {
            name: {z: fields[z][hits].tolist() for z in ("radius", "correlation", "residual")}
            for name, fields in fits.items()
        }
        stats[tag] = dict(index=j, prior=value[hits].tolist(), fit=fit)
    return stats


def process(job):
    args, k, p = job
    cv2.setNumThreads(1)
    marker = args.out / f"render/{k}/ready.json"
    if args.available and not marker.is_file():
        return
    meta = read(marker)
    if meta["checked"] != 100 or meta["pinhole_max"] != 0 or meta["gain"] != gains(args.out):
        raise ValueError(k)
    dst = args.out / f"scores/{p}/{k}.json"
    audit = args.out / f"measurement/{p}/{k}.json"
    if dst.exists() and audit.exists():
        return
    tr, q, a, load = extension(args, k, p)
    rows = {tag: [] for tag in ("base_gain", "paired_gain")}
    checks = []
    for j in range(25):
        values = frame(args, k, p, j, load)
        for name in rows:
            rows[name].append(values[name])
        if j in TIMES and not audit.exists():
            checks.append(measure(args, k, p, tr, q, a, j, values))
    if not audit.exists():
        summary = {
            zone: collect([t[zone] for t in checks if zone in t])
            for zone in ("tracked", "untracked", "exterior", "far_predicted")
        }
        earlier = read(args.root / f"radius/extra/{k}.json")["rows"][p]
        for zone in ("tracked", "untracked", "exterior"):
            old = [r for r in earlier if r["zone"] == zone]
            new = [t[zone] for t in checks if zone in t]
            if len(old) != len(new):
                raise ValueError("Reference patches differ")
            for previous, now in zip(old, new, strict=True):
                if now["index"] != previous["frame"]:
                    raise ValueError("Frame order")
                np.testing.assert_array_equal(now["prior"], previous["prior"])
                for branch in ("atb", "base"):
                    for field in ("radius", "correlation"):
                        np.testing.assert_array_equal(now["fit"][branch][field], previous[branch][field])
        dump(audit, dict(clip=k, prior=p, summary=summary, samples=checks))
    if not dst.is_file():
        unique, mapping = unique_stacks(rows)
        score_arrays(args, p, k, dst, unique, mapping, a)
    print(k, p, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "root", "readers", "vepi-repo"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--available", action="store_true")
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    clips = [r["code"] for r in read(args.root / "controls/plan.json")]
    assert len(set(clips)) == 40
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(process, [(args, k, p) for k in clips for p in PRIORS]))
