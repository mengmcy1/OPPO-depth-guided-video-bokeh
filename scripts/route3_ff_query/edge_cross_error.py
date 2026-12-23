"""Post hoc source-position attribution on the 48 older, layered clips.

Read the known compositor geometry for scoring only. The distant canvas
is a single-depth photograph even where the depicted objects appear 3D.
The 32-pixel collar is intentionally wider than the nominal rendered
displacement and shutter travel of the non-canvas layers.
"""

import time
from pathlib import Path

import cv2
import numpy as np

from src.ff_video_io import dump

from .continuity_inputs import parser
from .continuity_render import reference
from .more import extra
from .motion_variants import PRIORS, frame_path
from .stats import read


def zones(args, row):
    name = row["code"]
    foreground = np.unpackbits(np.load(args.data / f"more/{name}/masks.npy"), axis=2).astype("uint8")
    secondary = None
    if row["kind"] in ("front", "middle"):
        secondary = extra(row, args.assets)[:, :, 3]
    for j, mask in enumerate(foreground):
        h, w = mask.shape
        if secondary is not None:
            dx, dy = (j - 12) * np.array(row["extra_velocity"])
            other = cv2.warpAffine(secondary, np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]]), (w, h)) > 0
            mask = mask | other
        core = cv2.resize(mask, (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT)
        near = cv2.dilate(core, np.ones((65, 65), "uint8"))
        yield near == 0


def gather(row, code, p, args):
    title = args.out / args.render / "synth"
    target = np.load(args.data / f"more/{code}/target.npy", mmap_mode="r")
    totals = np.zeros((3, 2, 6), np.float64)
    for j, area in enumerate(zones(args, row)):
        path = frame_path(title, code, p, j)
        if not path.exists():
            continue
        with np.load(path) as z:
            delta = z[args.arm]
        if not delta.any():
            continue
        a = reference(args, code, p, j)
        b = a + delta
        err = [((v.astype("f") - target[j]) / 255.0).astype("d") ** 2 for v in (a, b)]
        s, t = [v.mean(2) for v in err]
        diff = t - s
        changed = delta.any(2)
        lens = 0 if row["t"][j] == 0 else 2 if row["t"][j] == 1 else 1
        for k, m in enumerate((area, ~area)):
            totals[lens, k] += [
                m.sum(),
                (m & changed).sum(),
                s[m].sum(),
                t[m].sum(),
                diff[m].clip(min=0).sum(),
                (-diff[m]).clip(min=0).sum(),
            ]
    return totals


def evaluate(args):
    cv2.setNumThreads(1)
    begin = time.monotonic()
    report = {p: {} for p in PRIORS}
    for row in read(args.plan):
        code = row["code"]
        info = read(args.out / args.render / "synth" / code / "ready.json")
        for p in PRIORS:
            if not info["changes"][p][args.arm]:
                continue
            v = gather(row, code, p, args)
            score = read(args.out / (args.render + "-scores") / "synth" / (code + ".json"))[args.arm][p]
            delta = np.subtract(score["after"]["frame_mse"], score["before"]["frame_mse"])
            np.testing.assert_allclose(
                (v[:, :, 3] - v[:, :, 2]).sum(), delta.sum() * (1024 * 576), rtol=0.002, atol=0.12
            )
            report[p][code] = v.tolist()
        print(code, round(time.monotonic() - begin, 1), flush=True)
    for p, d in report.items():
        a = np.asarray(list(d.values())).sum(0)
        print(p, "n", len(d), "SSE change by lens x zone", a[:, :, 3] - a[:, :, 2], flush=True)
    values = dict(
        arm=args.arm,
        lenses=["near", "pull", "far"],
        areas=["canvas", "within32"],
        fields=[
            "n_affected_frames",
            "n_changed",
            "sse_old_affected_frames",
            "sse_new_affected_frames",
            "increase",
            "decrease",
        ],
        results=report,
    )
    dest = args.out / f"{args.render}-{args.arm}-position.json"
    if dest.exists():
        assert read(dest) == values
    else:
        dump(dest, values)


if __name__ == "__main__":
    cli = parser()
    for k in ("plan", "assets", "poles"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--render", default="bracket")
    cli.add_argument("--arm", default="shared")
    args = cli.parse_args()
    if args.series != "synth":
        cli.error("Only applies to the flat-canvas suite")
    evaluate(args)
