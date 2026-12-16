"""Reproduce the CPU replay comparisons or the GPU crop/culling spot checks.

Input directories are the original 25-frame dancer runs and the real-clip
geometry caches. Existing results are read-only. Use --output to verify in
a separate directory, and --gpu for the independent culling comparison.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import OUT, origin, put
from route3_ff_video import from_cache

from route3_ff_motion.movie_render import RUN, WEIGHTS
from route3_ff_motion.new import NEW, POINTS
from route3_ff_motion.render import Render
from src.ff_subject import distance_at, pair


@torch.inference_mode()
def culling(dest):
    net = Render(
        RUN / "kernel",
        dict(**WEIGHTS, shutter=RUN / "shutter/plates/fit/net.pt"),
        ("adaptive", "base"),
        device_controls=True,
    )
    rows = []
    for code, j in [
        ("dog", 34),
        ("dog", 24),
        ("swan", 16),
        ("libby", 27),
        ("goat", 18),
        ("horse", 13),
        *[(c, 13) for c in POINTS],
    ]:
        if code == "horse":
            root = case = RUN / "horse"
        elif code in POINTS:
            root = case = NEW / code
        else:
            root, case = origin(code), OUT / code
        m = np.load(root / "track.npz")["masks"]
        idx = j - 1
        with np.load(case / "input/controls.npz") as d:
            q = d["q"][idx].astype("f") / 255
            fd = float(d["focus"][idx])
        src = cv2.imread(str(case / f"input/{j:05}.png"))
        _, small, f = next(b for b in from_cache(root, len(m)) if b[0] == idx)
        inputs = (src, small, f, m[idx], q, fd)
        options = {"adjacent": pair(m, idx, distance_at(m))}
        pred = []
        for port, prune in [(False, False), (True, False), (True, True)]:
            net.device_controls, net.prune = port, prune
            pred.append(net(*inputs, **options))
        errors = {}
        for k in pred[0]:
            for name, i in [("gpu", 0), ("prune", 2)]:
                delta = abs(pred[1][k].astype("f") - pred[i][k])
                errors[name + k] = [float(delta.mean()), int(delta.max()), int((delta > 1).sum())]
        print(code, j, errors["gpuadaptive"], errors["pruneadaptive"], flush=True)
        rows.append({"clip": code, "frame": j, **errors})
    put(dest / "prune-check.json", rows)


def replay(dest):
    p = RUN
    a = p / "dance-fixed"
    b = p / "whole/dance-twirl"
    for filename, k in [("track.npz", "masks"), ("input/controls.npz", "q"), ("input/controls.npz", "focus")]:
        v = np.load(a / filename)[k]
        w = np.load(b / filename)[k]
        print(filename, k, np.count_nonzero(v != w), np.max(abs(v.astype("f") - w.astype("f"))))
        np.testing.assert_array_equal(v, w)
    rows = []
    exact = []
    for i in range(25):
        src = cv2.imread(str(a / f"input/{i + 1:05}.png"))[:, :, ::-1]
        f, g, h = [
            cv2.imread(str(p / (n + f"/frames/{i + 1:05}.png")))[:, :, ::-1]
            for n in ["dance-fixed", "dance-fixed-2", "dance-fixed-inf"]
        ]
        ref = np.load(b / f"joint-vda/{i:03}.npz")["adaptive"]
        same = cv2.imread(str(p / f"dance-reproduction/frames/{i + 1:05}.png"))[:, :, ::-1]
        err = abs(same.astype("f") - ref)
        exact.append([err.mean(), err.max(), (err > 1).sum()])
        mask = np.load(a / "track.npz")["masks"][i]
        z = abs(h.astype("f") - src)
        e = abs(f.astype("f") - ref)
        rows.append(
            [
                e.mean(),
                e.max(),
                (e > 1).sum(),
                z.max(),
                abs(f.astype("f") - src)[~mask].mean(),
                abs(g.astype("f") - src)[~mask].mean(),
            ]
        )
    s = np.array(rows)
    out = {
        "n": 25,
        "replay_mae": s[:, 0].mean(),
        "replay_max": int(s[:, 1].max()),
        "over_one": int(s[:, 2].sum()),
        "zero_max": int(s[:, 3].max()),
        "outside_f14": s[:, 4].mean(),
        "outside_f2": s[:, 5].mean(),
    }
    print(out)
    put(dest / "cli-compare.json", out)
    e = np.array(exact)
    put(
        dest / "cli-reproduction.json",
        {"mae": float(e[:, 0].mean()), "max": int(e[:, 1].max()), "over_one": int(e[:, 2].sum())},
    )


def repeats(dest):
    p = RUN

    def compare(folder):
        values = {}
        for key in ["inputs/prior-*.npz", "gaussians/*.npz", "track.npz", "input/controls.npz"]:
            group = {}
            files = sorted((p / folder).glob(key))
            assert files
            for fn in files:
                target = p / "repeat-1" / fn.relative_to(p / folder)
                with np.load(fn) as x, np.load(target) as y:
                    for k in x.files:
                        if x[k].dtype.kind not in "fbiu":
                            continue
                        delta = np.abs(x[k].astype("f") - y[k].astype("f"))
                        row = group.setdefault(k, [0, 0])
                        row[0] = max(row[0], float(delta.max()))
                        row[1] += int(np.count_nonzero(delta))
            values[key] = group
        count = 0
        total = 0
        maximum = 0
        n = 0
        for i in range(1, 26):
            x, y = [cv2.imread(str(p / a / f"frames/{i:05}.png")) for a in (folder, "repeat-1")]
            d = abs(x.astype("i") - y.astype("i"))
            maximum = max(maximum, int(d.max()))
            count += int(np.count_nonzero(d))
            total += int(d.sum())
            n += d.size
        values["frame_pixels"] = {"values": n, "different": count, "mae": total / n, "max": maximum}
        return values

    report = {"independent_runs": compare("repeat-2"), "unseeded_vs_seeded": compare("dance-fixed")}
    print(report["independent_runs"])
    put(dest / "repeat-summary.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=RUN)
    p.add_argument("--gpu", action="store_true")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if args.gpu:
        culling(args.output)
    else:
        replay(args.output)
        repeats(args.output)
