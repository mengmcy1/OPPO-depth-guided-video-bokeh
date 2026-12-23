"""Measure surface order on known post cores. Never imported by reconstruction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_video_io import dump

from .more_inputs import prompt_stem
from .motion_variants import PRIORS, frame_path
from .order_scene import COUNT, motion
from .stats import read


def analyze(job):
    args, row, p = job
    code = row["code"]
    target = args.out / "order" / (args.tag or args.name) / code / (p + ".json")
    if target.is_file():
        return
    cv2.setNumThreads(1)
    fold = args.dev / "dev" / code
    q = np.load(fold / (p + ".npy"), mmap_mode="r")
    mask = np.load(fold / (prompt_stem(p) + ".npy"), mmap_mode="r")
    anchors = np.array([np.mean(q[j][mask[j]]) for j in range(COUNT)])
    amounts = motion(row, torch.arange(COUNT).float() - 12)[1].numpy()
    if args.evidence is not None:
        with np.load(args.evidence / code / (p + ".npz")) as f:
            cues = f["y"].astype("f")
    sample = []
    for j, d in enumerate(amounts):
        if row["dz"] and j == 12:
            continue
        with np.load(fold / f"truth/{j + 1:02}.npz") as z:
            pin = z["pin"]
        with np.load(frame_path(args.out / "native" / args.name, code, p, j)) as z:
            nf, fg, md, nz, mz = z["field"].astype("f") / 255
        mass = nf + (1 - nf) * md
        prob = nf / mass.clip(1e-5)
        if args.evidence is not None:
            # Explicitly score the context module alone on exactly the
            # old detected support. This is not a rerender or a fusion score.
            vals = cv2.resize(cues[j].transpose(1, 2, 0), (1024, 576), interpolation=cv2.INTER_LINEAR)
            prob = 1.0 / (1.0 + np.exp(-np.clip(vals[..., 1], -48.0, 48.0)))
            nz, mz = vals[..., 2] / 1.6, vals[..., 3] / 1.6
        prior = cv2.resize(q[j].astype("f"), (1024, 576), interpolation=cv2.INTER_AREA)
        for k, post in enumerate(row["posts"]):
            delta = post["depth"] / d - 1.0
            y = np.arange(576)
            center = (
                0.8 * (640 + post["x"] + (j - 12) * row["pan"] - post["slope"] * ((y + 0.5) / 0.8 - 360))
                - 0.5
            )
            x = np.rint(center[:, None] + np.linspace(-0.26, 0.26, 5) * 0.8 * post["width"]).astype("i")
            yy = np.broadcast_to(y[:, None], x.shape)
            front = delta > 0
            visible = pin[yy, x, 1 if front else 2] > 210
            if not visible.any():
                continue
            index = (yy[visible], x[visible])
            g = prior[index] - anchors[j]
            a = mass[index]
            ok = a >= 0.5
            sign = prob[index] > 0.5
            local = pin[yy, x, 4]
            take = np.sign(delta)
            logit = prob[index] - 0.5
            lead = nz[index] * 1.6
            fall = mz[index] * 1.6
            # Include both spatially varying and surface-constant sign diagnostics.
            sample.append(
                dict(
                    j=j + 1,
                    k=k,
                    truth=float(delta),
                    positive=bool(front),
                    contact=float(local.mean() / 255),
                    samples=len(g),
                    found=int(ok.sum()),
                    detected=float(ok.mean()),
                    coverage=float(a.mean()),
                    guide_median=float(np.median(g)),
                    guide=int((g * take > 0).sum()),
                    guide_correct=int(((g * take > 0) & ok).sum()),
                    correct=int(((sign == front) & ok).sum()),
                    confidence=float(np.mean(logit * a)),
                    all_correct=int((sign == front).sum()),
                    disparity_error=float(np.sum(abs(np.where(sign, lead, -fall) - delta) * ok)),
                    lead=float(np.median(lead)),
                    fall=float(np.median(fall)),
                )
            )
    dump(target, dict(code=code, kind=row["kind"], prior=p, sample=sample))


def aggregate(rows):
    def group(rows):
        total = lambda k: sum(r[k] for r in rows)
        n = total("samples")
        mass = total("found")
        return dict(
            count=len(rows),
            pixels=n,
            detected=mass / n,
            guide=total("guide") / n,
            correct=total("correct") / max(mass, 1),
            joint=total("correct") / n,
            guide_on_support=total("guide_correct") / max(mass, 1),
            component=sum(r["found"] for r in rows if r["confidence"] * r["truth"] > 0) / max(mass, 1),
            guide_component=sum(r["found"] for r in rows if r["guide_median"] * r["truth"] > 0)
            / max(mass, 1),
            depth_mae=total("disparity_error") / max(mass, 1),
        )

    return {
        "all": group(rows),
        "front": group([r for r in rows if r["positive"]]),
        "behind": group([r for r in rows if not r["positive"]]),
        "contact": group([r for r in rows if r["contact"] > 0.07]),
        "no_contact": group([r for r in rows if r["contact"] < 0.005]),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--dev", required=True, type=Path)
    cli.add_argument("--name", default="joint")
    cli.add_argument("--tag")
    cli.add_argument("--evidence", type=Path)
    args = cli.parse_args()
    if args.evidence is not None and not args.tag:
        cli.error("Use a distinct tag for context readouts")
    plan = read(args.dev / "plan.json")
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(analyze, [(args, row, p) for row in plan for p in PRIORS]))
    root = args.out / "order" / (args.tag or args.name)
    result = {}
    for p in PRIORS:
        result[p] = aggregate([v for row in plan for v in read(root / row["code"] / (p + ".json"))["sample"]])
        print(p, result[p]["all"])
    if not (root / "summary.json").exists():
        dump(root / "summary.json", result)
