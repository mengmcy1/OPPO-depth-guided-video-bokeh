"""Synthetic measurements only. Never imported by the video tracker."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.ff_video_io import dump

from .motion_variants import PRIORS, frame_path
from .overall_rod_audit import location
from .stats import read


def audit(args, plan):
    code = plan["code"]
    results = []
    for p in PRIORS:
        src = args.root / "observations/synth"
        with np.load(args.root / args.selection / "synth" / code / (p + ".npz")) as z:
            values = {k: np.unpackbits(z[k], axis=-1) for k in z.files}
        for j in range(25):
            with np.load(frame_path(src, code, p, j)) as z:
                alpha = z["alpha"]
            front = plan["kind"] == "front"
            if front:
                areas = [location(plan, j, k) for k in range(2)]
            info = {}
            for key, x in values.items():
                im = cv2.dilate(x[j], np.ones((7, 7), "uint8")) * alpha
                count = int((im > 127).sum())
                info[key] = dict(
                    active=count, core=[float(im[zone].mean() / 255.0) for zone in areas] if front else []
                )
                if key == "base":
                    with np.load(frame_path(args.archive / "sequence", code, p, j)) as z:
                        assert cv2.absdiff(z["motion_gs_alpha"], im).max() <= 1
            results.append(dict(code=code, prior=p, kind=plan["kind"], j=j + 1, values=info))
    return results


def summarize(rows):
    s = {}
    for p in PRIORS:
        positive = [r for r in rows if r["prior"] == p and r["kind"] == "front"]
        negative = [r for r in rows if r["prior"] == p and r["kind"] != "front"]
        assert len(positive) == 300 and len(negative) == 900
        data = {}
        for key in positive[0]["values"]:
            x = np.stack([t["values"][key]["core"] for t in positive]).reshape(12, 25, 2)
            n = np.array([t["values"][key]["active"] for t in negative])
            data[key] = dict(
                rod_events=int((x < 0.25).sum()),
                weak_frames=int((x < 0.25).any(-1).sum()),
                mean=float(x.mean()),
                step_over_05=int((abs(np.diff(x, axis=1)) > 0.5).sum()),
                negative_frames=int((n > 0).sum()),
                negative_pixels=int(n.sum()),
                negative_clips=int((n.reshape(-1, 25) > 0).any(1).sum()),
            )
        s[p] = data
    return s


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("plan", "archive", "root", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--selection", default="select")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    rows = []
    for entry in read(args.plan):
        rows.extend(audit(args, entry))
    metrics = summarize(rows)
    dump(args.out / "clips.json", rows)
    dump(args.out / "summary.json", metrics)
    print(metrics)
