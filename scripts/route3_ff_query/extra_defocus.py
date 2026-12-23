"""Lossless edge diagnostics in common input-disparity bands.

This is not a replacement for the published whole-annotation VEPI.
Use the inferred camera, never the observed quality, to define the same
regions for both methods. The screen-space radius is the fixed 1x
calibration of this project. The ATB model may realize different blur.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from src.ff_disparity import RADIUS as STRENGTH
from src.ff_video_io import dump
from src.ff_video_priors import focus_curve

from .extra_render import controls
from .motion_variants import PRIORS, frame_path
from .overall_real import comparison_frame, control, version_frames
from .stats import read
from .subject_objects import correlation, edge, mask


def earlier(args, code, p):
    # Only three camera changes in the original 50. Keep the remaining
    # results exactly and use the paired ATB re-render in changed cases.
    key = args.earlier
    legacy = SimpleNamespace(
        source=args.source,
        data=args.data,
        guard=args.guard,
        real=args.real,
        visibility=args.visibility,
        poles=args.poles,
        out=args.baseline,
    )
    _, track, q, anchor = control(legacy, code, p)
    decision = read(key / "veto-subject/choice.json")[code]
    new = decision["previous"] != decision["use_expanded"]
    if new:
        current = np.load(args.data / f"davis/controls/{code}/cluster.npy")
        attach = read(key / "links/first.json")[code]["co_motion"]
        if attach:
            current |= track
        track = current
        anchor = focus_curve(q, track)
        np.testing.assert_array_equal(read(key / f"atb-control/real/{code}/ready.json")["focus"][p], anchor)

    def frames(j):
        im = version_frames(legacy, code, p, j)["latest"]
        if not new:
            return im, comparison_frame(legacy, code, p, j)
        source = "linked" if attach else "tracking"
        with np.load(frame_path(key / f"{source}/real", code, p, j)) as f:
            candidate = im + f["both"]
        with np.load(frame_path(key / "atb-control/real", code, p, j)) as f:
            return candidate, im + f["matched"]

    return track, q, anchor, frames


def extension(args, k, p):
    d = args.root
    (_, track, q, anchor), _ = controls(d, k, p)

    def frames(j):
        with np.load(d / f"render/{p}/{k}/{j:05}.npz") as f:
            base = f["base"]
        return base, cv2.imread(str(d / f"atb/{p}/{k}/{j:05}.png"))[:, :, ::-1]

    return track, q, anchor, frames


def evaluate(job):
    args, collection, k, p = job
    cv2.setNumThreads(1)
    dest = args.root / f"defocus/{collection}/{p}/{k}.json"
    if dest.exists():
        return
    if collection == "original":
        data = args.source
        tr, q, a, frames = earlier(args, k, p)
    else:
        if args.available and any(
            not (args.root / f"{key}/{p}/{k}/record.json").exists() for key in ("atb", "render")
        ):
            return
        data = args.root / "source"
        tr, q, a, frames = extension(args, k, p)
    base = data / "eval" / k
    rec = []
    for j in range(25):
        raw = cv2.resize(
            cv2.imread(str(base / f"rgb/{j:05}.jpg")), (1024, 576), interpolation=cv2.INTER_LINEAR
        )
        valid = mask(cv2.imread(str(base / f"mask/{j:05}.png"), 0) > 127)
        tracked = mask(tr[j])
        radius = abs(
            cv2.resize(q[j].astype("d") / 255.0, (1024, 576), interpolation=cv2.INTER_LINEAR) - a[j]
        ) * (0.8 * STRENGTH)
        zones = dict(
            all=valid,
            tracked=tracked & valid,
            other=~tracked & valid,
            within=valid & (radius <= 1.0),
            middle=valid & (radius > 1.0) & (radius <= 3.0),
            far=valid & (radius > 3.0),
        )
        ref = edge(raw[:, :, ::-1])
        surfaces = frames(j)
        gradients = [edge(x) for x in surfaces]
        values = {}
        for z, t in zones.items():
            if int(t.sum()) < 64:
                continue
            values[z] = [int(t.sum()), *[float(correlation(ref, e, t)) for e in gradients]]
        rec.append(values)
    summary = {}
    for z in zones:
        if not any(z in x for x in rec):
            continue
        v = np.array([x[z] for x in rec if z in x])
        summary[z] = dict(
            frames=len(v),
            observations=int(v[:, 0].sum()),
            base=float(v[:, 1].mean()),
            atb=float(v[:, 2].mean()),
        )
    if "all" not in summary or summary["all"]["frames"] != 25:
        raise ValueError(("Incomplete annotated extent", k))
    dump(dest, dict(clip=k, prior=p, collection=collection, summary=summary, details=rec))
    print(k, p, collection, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for tag in ("source", "data", "guard", "real", "visibility", "poles", "baseline", "earlier", "root"):
        cli.add_argument("--" + tag, type=Path, required=True)
    cli.add_argument("--available", action="store_true")
    cli.add_argument("--workers", type=int, default=4)
    opt = cli.parse_args()
    cases = [("extra", r["code"]) for r in read(opt.root / "controls/plan.json")]
    cases.extend(("original", k) for k in sorted(read(opt.guard)))
    with ProcessPoolExecutor(opt.workers) as pool:
        list(pool.map(evaluate, [(opt, s, k, p) for s, k in cases for p in PRIORS]))
