"""Preselected replication on the remaining clips from the archived sRGB proxy."""

import argparse
import time
import traceback

import cv2
import numpy as np
import torch
from route3_ff_ppt_metrics import ARCHIVE, SCENES, read, write
from route3_ff_video import ROOT, clip_ranges, letters

RUN = ROOT / "outputs/route3-ff-control-expansion-2026-12-16"
STRENGTHS = (4, 8, 16, 32)
MIDDLE = 12


def schedule():
    entries = read(ARCHIVE / "config.json")["scenes"]
    assert len(entries) == len({e["id"] for e in entries}) == 200
    seen = {o["source_id"] for row in entries if row["id"] in SCENES for o in row["objects"]}
    bg = {r["background_source_id"] for r in entries if r["id"] in SCENES}
    result = []
    for k in STRENGTHS:
        rows = [e for e in entries if e["K"] == k and e["id"] not in SCENES]
        for i, e in enumerate(rows):
            result.append(
                {
                    "name": e["id"],
                    "strength": k,
                    "video": i < 4,
                    "fg_overlap": bool({o["source_id"] for o in e["objects"]} & seen),
                    "bg_overlap": e["background_source_id"] in bg,
                }
            )
    assert len(result) == 196 and sum(r["video"] for r in result) == 16
    return sorted(result, key=lambda r: (not r["video"], r["name"]))


def prepare():
    from depth_anything_3.api import DepthAnything3
    from route3_v2data_prior_da3 import run_mode

    plan = schedule()
    if not (RUN / "plan.json").is_file():
        write(RUN / "plan.json", plan)
    assert read(RUN / "plan.json") == plan
    start = time.monotonic()
    net = DepthAnything3.from_pretrained(str(ROOT / "models/DA3NESTED-GIANT-LARGE-1.1")).eval().cuda()
    errors = []
    for i, task in enumerate(plan):
        name = task["name"]
        folder = RUN / name
        if (folder / "prior.json").exists():
            continue
        folder.mkdir(exist_ok=True)
        try:
            inputs = folder / "inputs"
            inputs.mkdir(exist_ok=True)
            info = read(ARCHIVE / name / "pred_any2bokeh/input_check.json")
            assert (info["scene"], info["frames"], info["K"]) == (name, 25, task["strength"])
            parts = []
            for a, b in clip_ranges(25, 11):
                if not task["video"] and not a <= MIDDLE < b:
                    continue
                images = []
                for frame in range(a, b):
                    x, roi = letters(cv2.imread(str(ARCHIVE / name / f"rgb/{frame:05d}.png")))
                    assert tuple(roi) == (0, 112, 512, 288)
                    images.append(x)
                pred, stats = run_mode(net, "estimated", list(range(b - a)), images, None, None, 392)
                np.savez(inputs / f"prior-{a:06}.npz", **pred, rgb=np.stack(images))
                parts.append(dict(start=a, end=b, **stats))
            write(folder / "prior.json", parts)
        except (RuntimeError, ValueError, OSError) as exc:
            errors.append([name, str(exc)])
            traceback.print_exc()
            if len(errors) >= 3 and len({x[1] for x in errors[-3:]}) == 1:
                raise
        if i % 10 == 0:
            print("prior", i + 1, name, len(errors), round(time.monotonic() - start, 2), flush=True)
    write(RUN / "priors.json", {"errors": errors, "seconds": time.monotonic() - start})
    print("prior finished", len(errors), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare"])
    opt = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        prepare()
