"""Check colour accuracy of measurements against clean backgrounds after collection."""

import json
import math
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.movies import H, N, W, load_assets, shift
from route3_ff_motion.plate import tensor
from route3_ff_motion.render import restore
from route3_ff_motion.reveal import HOME, KEYS, RUN, SHAPE, TILTED, files, inputs
from src.aperture_renderer import linear_to_srgb
from src.ff_motion import byte, srgb
from src.ff_shutter import ShutterPlate


def ground_background(plan, canvas, i):
    velocity = np.asarray(plan.get("bg_velocity", [0.0, 0.0]))
    clean = shift(canvas, velocity, i - 5)[80 : 80 + H, 192 : 192 + W].copy()
    if np.linalg.norm(velocity) > 0:
        exposure = plan["fraction"]
        duration = max(np.linalg.norm(plan["velocity"]), np.linalg.norm(velocity)) * exposure
        count = max(9, 2 * math.ceil(duration * 0.7) + 1)
        clean = sum(shift(clean, velocity * exposure, (j + 0.5) / count - 0.5) for j in range(count)) / count
    return cv2.resize(byte(srgb(clean)), SHAPE, interpolation=cv2.INTER_AREA)


def bin_stats(d):
    names = ["pixels", "confident", "prior_l1", "neighbor_l1", "within5", "over25"]
    out = {}
    for k in {v for row in d for v in row}:
        a, b, p, q, r, s = np.sum([v[k] for v in d if k in v], 0)
        out[k] = dict(
            zip(
                names, [int(a), int(b), p / max(b, 1), q / max(b, 1), r / max(b, 1), s / max(b, 1)], strict=True
            )
        )
    return out


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    net = restore(ShutterPlate(), RUN / "shutter/plates/fit/net.pt")
    records = {}
    start = time.monotonic()
    for code in list(KEYS) + list(TILTED):
        folder = HOME / "inputs" / code
        assert (folder / "meta.json").exists()
        root = files(code)[0]
        plan = json.loads((root / "scene.json").read_text())
        _, canvas, pole = load_assets(plan)
        if pole is None:
            clear = np.ones(SHAPE[::-1], bool)
        else:
            clear = (
                cv2.resize(
                    cv2.dilate(pole[..., 3], np.ones((31, 31), "uint8")), SHAPE, interpolation=cv2.INTER_AREA
                )
                < 0.001
            )
        _masks, dist, raw = inputs(code)
        info = {}
        frames = []
        for i in range(N):
            c = np.load(folder / f"{i:03}.npy")
            source = raw(i)
            d = dist(i)
            _a, b, _pm = net(tensor(source) / 255, tensor(d))
            plate = linear_to_srgb(b)[0].permute(1, 2, 0).cpu().numpy() * 255
            with np.load(root / f"frames/{i:03}.npz") as data:
                alpha = cv2.resize(data["subject"].astype("f"), SHAPE, interpolation=cv2.INTER_AREA)
            truth = ground_background(plan, canvas, i)
            e = np.abs(truth.astype("f") - plate).mean(2)
            u = np.abs(truth.astype("f") - c[:, :, :3]).mean(2)
            occupied = alpha > 0.98
            valid = (abs(d) <= 12) & clear
            for kind, where in [
                ("all", valid),
                ("outer", valid & (alpha < 0.02)),
                ("mixed", valid & (alpha >= 0.02) & ~occupied),
                ("solid", valid & occupied),
            ]:
                taken = where & (c[:, :, 3] >= 128)
                row = [
                    int(where.sum()),
                    int(taken.sum()),
                    float(e[taken].sum(dtype="float64")),
                    float(u[taken].sum(dtype="float64")),
                    int((u[taken] <= 5).sum()),
                    int((u[taken] > 25).sum()),
                ]
                for tag in [kind, plan["kind"] + "-" + kind]:
                    info[tag] = [x + y for x, y in zip(info.get(tag, [0] * 6), row, strict=True)]
            frames.append(
                {
                    "frame": i,
                    "check_uncovered_l1": float(
                        np.mean(abs(source.astype("f") - truth)[(alpha < 1.0e-5) & clear])
                    ),
                }
            )
        print(code, bin_stats([info])["all"], round(time.monotonic() - start, 1), flush=True)
        records[code] = {"rows": info, "detail": frames}
    put(HOME / "color-check.json", records)
    summary = bin_stats([r["rows"] for r in records.values()])
    put(HOME / "color-summary.json", summary)
    print(summary["all"])


def real():
    """Registration residual outside annotations. No unobserved truth is inferred."""
    from concurrent.futures import ThreadPoolExecutor

    from route3_ff_motion.reveal import CODES, POINTS
    from route3_ff_motion.validation import check_annotation
    from src.ff_alpha import distance

    cv2.setNumThreads(1)

    def check(code):
        masks, dist, raw = inputs(code)
        stat = np.zeros((3, 6), "float64")
        for i in range(len(masks)):
            obs = np.load(HOME / "inputs" / code / f"{i:03}.npy")
            ann = distance(check_annotation(code, i + 1)[0])
            safe = (ann < -3) & (ann >= -12) & (dist(i) < -2)
            weight = obs[:, :, 3]
            diff = np.mean(cv2.absdiff(raw(i), obs[:, :, :3]), axis=2, dtype=np.float32)
            for k, limit in enumerate((1, 128, 230)):
                selected = safe & (weight >= limit)
                v = diff[selected]
                stat[k] += [
                    int(safe.sum()),
                    len(v),
                    v.sum(dtype="float64"),
                    (v < 5).sum(),
                    (v > 25).sum(),
                    (v > 50).sum(),
                ]
        print(code, stat[1].tolist(), flush=True)
        return stat.tolist()

    with ThreadPoolExecutor(3) as pool:
        codes = CODES + list(POINTS)
        result = dict(zip(codes, pool.map(check, codes), strict=True))
    put(HOME / "registration.json", result)


def trace():
    """Post-hoc colour error on the fixed middle comparison. No tuning input."""
    from route3_ff_motion.movie_inputs import MOVIE

    code = "sequence-05"
    i = 5
    root = MOVIE / code
    _, dist, _ = inputs(code)
    with np.load(root / "frames/005.npz") as data:
        ref = cv2.resize(data["ref"], SHAPE, interpolation=cv2.INTER_AREA)
        a = cv2.resize(data["subject"].astype("f"), SHAPE, interpolation=cv2.INTER_AREA)
    with np.load(root / "joint-vda-576/005.npz") as f:
        base = f["base"]
    arms = {"A": base}
    for folder, keys in [
        ("direct", ["copy"]),
        ("learned", ["temporal"]),
        ("longer", ["wide", "paired"]),
        ("protected", ["motion_gate", "recurrence"]),
    ]:
        with np.load(HOME / folder / code / "006.npz") as z:
            for k in keys:
                arms[k] = z[k]

    def l1(x, y):
        return np.abs(x.astype("f") - y).mean(-1)

    # Coordinates are from the prior clip-level median ATB comparison.
    loc = np.zeros_like(a, dtype=bool)
    loc[346:454, 437:629] = True
    x = arms["temporal"]
    issue = loc & (l1(x, base) > 6) & (l1(x, ref) - l1(base, ref) > 5) & (a < 0.02)
    result = {}
    for name, v in [("all", loc), ("visible_bg", loc & (a < 0.02)), ("failure_subset", issue)]:
        values = {k: float(l1(im, ref)[v].mean()) for k, im in arms.items()}
        coverage = {}
        for j in (1, 2, 3):
            w = np.load(HOME / ("inputs" if j == 1 else f"inputs{j}") / code / "005.npy")[:, :, 3]
            coverage[j] = {
                "outside_median": float(np.median(np.minimum(dist(i - j), dist(i + j))[v])),
                "nonzero": int((w[v] > 0).sum()),
                "confident": int((w[v] >= 128).sum()),
            }
        result[name] = {"n": int(v.sum()), "mae": values, "cover": coverage}
    put(HOME / "trace.json", result)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", nargs="?", choices=["colors", "real", "trace"], default="colors")
    mode = parser.parse_args().stage
    {"colors": run, "real": real, "trace": trace}[mode]()
