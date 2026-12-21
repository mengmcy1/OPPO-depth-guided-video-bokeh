"""Post-hoc inspection of real outer contours and a matched synthetic sanity check.

Real images have no optical reference. Local residuals are texture diagnostics,
not error or fidelity scores. Never send any of these masks to the models.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.ff_alpha import distance
from src.ff_video_io import dump

from .davis import shared_input
from .edge_review import CODES, open_trace, samples
from .stats import compare_sse, db, read


def zones(a, annotation, code, low=3, high=12):
    """Outside both boundaries. Boxes are relative to the predicted animal top."""
    x, y, left, top = a["box"]
    h, w = a["dist"].shape
    yy, xx = np.indices((h, w))
    dx, dy = xx + left - x, yy + top - y
    d = annotation[top:top + h, left:left + w]
    outer = (a["dist"] <= -low) & (a["dist"] >= -high) & (d <= -low)
    if code == "blackswan":
        return {
            "head": outer & (dy >= -18) & (dy < 35) & (dx >= -58) & (dx < 58),
            "water": outer & (dy >= 135) & (dy < 238) & (dx >= -42) & (dx < 100),
        }
    horn = outer & (dx >= -125) & (dx < -10) & (dy >= -17) & (dy <= 70)
    return {"horn": horn, "gap": horn & (dy >= 13) & (dy < 55) & (dx < -20)}


def residual(image, sigma):
    gray = cv2.cvtColor(image.astype("f"), cv2.COLOR_RGB2GRAY)
    return gray - cv2.GaussianBlur(gray, (0, 0), sigma)


def describe(a, m, fields):
    if not m.any():
        raise ValueError("Empty diagnostic support")
    raw = fields["raw"][m].astype("d")
    n = np.square(raw).sum()
    rise = m & (a["alpha1"] - a["alpha0"] > 0.03)
    signals = {
        "pixels": int(m.sum()), "rise_3pp": int(rise.sum()),
        "rise_positive_fit": int((rise & (a["fit"] > 0)).sum()),
        "rise_nonpositive_learned": int((rise & (a["learned"] <= 0)).sum()),
        "rise_no_inner_sample": int((rise & (a["support"] == 0)).sum()),
    }
    for key in ("alpha0", "alpha1", "alpha18"):
        signals[key] = float(a[key][m].mean())
    for key, field in fields.items():
        values = field[m]
        signals[key] = dict(mean_abs=float(abs(values).mean()), above5=int((abs(values) > 5).sum()),
                            projection=float(np.sum(values * raw) / n) if n else None)
    return signals


def video(rows):
    def series(k, attr):
        return np.array([r[k][attr] for r in rows])

    stats = {k: sum(r[k] for r in rows) for k in ("pixels", "rise_3pp", "rise_positive_fit",
             "rise_nonpositive_learned", "rise_no_inner_sample")}
    for k in ("alpha0", "alpha1", "alpha18"):
        stats[k] = np.mean([r[k] for r in rows])
    for k, item in rows[0].items():
        if not isinstance(item, dict):
            continue
        stats[k] = {
            "mean_abs": series(k, "mean_abs").mean(),
            "above5": int(series(k, "above5").sum()),
            "projection": series(k, "projection").mean(),
            "gt_off_frames": int((series(k, "mean_abs") > series("v0", "mean_abs")).sum()),
            "lt_on_frames": int((series(k, "mean_abs") < series("v15", "mean_abs")).sum()),
        }
    return stats


def trace(args, code):
    cases = defaultdict(list)
    checks = defaultdict(list)
    points = {}
    for j in range(1, 26):
        a = open_trace(args.root, code, j)
        label = cv2.imread(str(args.source / "eval" / code / "mask" / f"{j-1:05}.png"), 0)
        ref = distance(cv2.resize(label, (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 127)
        if j == 13:
            points = samples(code, a)
            for p in points.values():
                index = (p["y"] - p["t"], p["x"] - p["l"])
                p["label_distance"] = float(ref[p["y"], p["x"]])
                for key in ("radius0", "radius1", "candidate", "bg0", "bg1", "local_foreground"):
                    p[key] = a[key][index].tolist()
        names = ["raw"] + [f"v{i}" for i in range(19)]
        variants = ["v0", "v14", "v15", "v18"]
        if args.with_thin:
            _, _, left, top = a["box"]
            h, w = a["dist"].shape
            with np.load(args.root / "thin" / code / f"{j-1:05}.npz") as delta:
                for arm in ("depth", "witness"):
                    a[arm] = a["v15"] + delta[arm][top:top+h, left:left+w]
                    names.append(arm)
                    variants.append(arm)
                    if j == 13:
                        for point in points.values():
                            sample = a[arm][point["y"] - top, point["x"] - left]
                            point["rgb"][arm] = sample.tolist()
                            point["gray"][arm] = float(np.dot(sample, [.299, .587, .114]))
        fields = {k: residual(a[k], 1.15) for k in names}
        for key, mask in zones(a, ref, code).items():
            cases[key].append(describe(a, mask, fields))
        for lo, hi, sigma in [(4, 10, 1.15), (3, 12, .8), (3, 12, 1.75)]:
            for key, mask in zones(a, ref, code, lo, hi).items():
                checks[f"{key}/{lo}-{hi}/{sigma}"].append({
                    k: float(abs(residual(a[k], sigma)[mask]).mean())
                    for k in variants
                })
    return cases, dict(
        samples=points,
        frame13={k: r[12] for k, r in cases.items()},
        video={k: video(r) for k, r in cases.items()},
        sensitivity={k: {arm: float(np.mean([i[arm] for i in rows])) for arm in rows[0]}
                     for k, rows in checks.items()},
    )


def atb_detail(args, code):
    """Compare pre-encoding crops. A sharp boundary is not an optical ground truth."""
    folder = args.data / "davis"
    atb = folder / "renders/autoATB" / code
    prior = read(atb / "complete.json")
    tag, _, q, focus = shared_input(code, run=folder, guard=args.guard)
    np.testing.assert_array_equal(prior["focus"], focus)
    if tag != prior["track"] or prior["k"] != 16 or prior["camera"] != "rgb-vda":
        raise ValueError(code)
    rows = []
    for j in range(25):
        a = open_trace(args.root, code, j + 1)
        _, _, x, y = a["box"]
        h, w = a["dist"].shape
        crop = np.s_[y:y+h, x:x+w]
        image = cv2.imread(str(atb / f"{j:05}.png"))
        if image is None or image.shape != (576, 1024, 3):
            raise ValueError(code)
        alt = a["v18"]
        if code == "goat":
            with np.load(args.root / "thin" / code / f"{j:05}.npz") as z:
                alt = a["v15"] + z["depth"][crop]
        ref = cv2.imread(str(args.source / "eval" / code / "mask" / f"{j:05}.png"), 0)
        gt = distance(cv2.resize(ref, (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 127)
        name = "horn" if code == "goat" else "water"
        area = zones(a, gt, code)[name]
        yy, xx = np.indices(area.shape)
        strip = ((xx < 148) & (xx > 53) & (yy > 40) & (yy < 95) if code == "goat" else
                 (yy > 175) & (yy < 260) & (xx > 80))
        strip &= abs(a["dist"]) <= 1.5
        arms = dict(raw=a["raw"], atb=image[crop][:, :, ::-1], current=a["v15"], diagnostic=alt)
        rows.append({k: [float(abs(residual(pic, 1.15)[m]).mean()) for m in (area, strip)]
                     for k, pic in arms.items()})
        if j == 12:
            p = samples(code, a)[name]
            contrast = abs(q[j].astype("f") / 255 - focus[j])
            xy = (p["y"], p["x"])
            point = dict(rgb=image[xy][::-1].tolist(), focus=float(focus[j]),
                         difference=float(cv2.resize(contrast, (1024, 576), interpolation=cv2.INTER_LINEAR)[xy]))
    return dict(frame13=rows[12], point=point, mean={k: np.mean([r[k] for r in rows], 0).tolist() for k in arms},
                values=["outer mean absolute detail", "track-edge mean absolute detail"],
                condition={k: prior[k] for k in ("w", "decode", "overlap", "k", "revision", "track", "seed")})


def safety(root, arm="guard"):
    real = {k: read(root / k / "scores.json") for k in ("blackswan", "goat", "libby", "dog")}
    short = {k: {area: {arm: {m: data[m] for m in ("change", "texture")} for arm, data in arms.items()}
                 for area, arms in r["areas"].items()} for k, r in real.items()}
    synth = [read(root / f"take-{k:02}" / "scores.json") for k in range(48)]
    result = {}
    for p in ("vda", "dpL"):
        result[p] = {}
        for area in ("full", "boundary", "ob", "weighted"):
            table = {}
            for group, index in (("pooled", None), ("3", 0), ("13", 1), ("23", 2)):
                rows = [r[p]["total"] if index is None else r[p]["frames"][index] for r in synth]
                left, right = [np.asarray([r[k][area][:3] for r in rows]) for k in (arm, "on")]
                table[group] = {
                    arm + "_minus_on": compare_sse(left[:, :2], right[:, :2]),
                    arm: db(*left[:, :2].sum(0)), "on": db(*right[:, :2].sum(0)),
                    "ssim_delta": float((left[:, 2] - right[:, 2]).sum() / right[:, 0].sum()),
                }
            result[p][area] = table
    return dict(real=short, synthetic=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--with-thin", action="store_true")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--guard", type=Path, help="Original automatic track selection")
    args = parser.parse_args()
    if (args.data or args.guard) and not (args.data and args.guard and args.with_thin):
        parser.error("ATB crops require --data, --guard and --with-thin")
    cv2.setNumThreads(1)
    result = {}
    for code in CODES:
        frames, result[code] = trace(args, code)
        dump(args.out / (code + ".json"), frames)
    dump(args.out / "texture.json", result)
    dump(args.out / "guard.json", safety(args.root / "controls"))
    if args.with_thin:
        for setting in ("depth", "witness"):
            dump(args.out / (setting + ".json"), safety(args.root / "thin", setting))
        if args.data:
            dump(args.out / "atb.json", {k: atb_detail(args, k) for k in CODES})
