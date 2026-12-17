"""A held-out aperture and occlusion diagnostic on the registered DAVIS post.

No rendering parameter, mask or network weight is tuned on the three event
frames. The pre-existing analysis window is deliberately marked exploratory.
Profiles fit on five other frames are only measures of effective spread.
A straight strip with two possible hidden plates cannot establish real truth.
"""

import argparse
import json

import cv2
import numpy as np
from route3_ff_atb import ROOT, put

from route3_ff_motion.camera_report import tidy
from route3_ff_motion.input_aperture_eval import source
from route3_ff_motion.input_aperture_strength import key, locations
from src.ff_disparity import RADIUS
from src.ff_motion import byte, linear, srgb
from src.ff_strip_optics import strip_profile

DEST = ROOT / "outputs/route3-ff-post-optics-2026-12-17"
COLUMNS = ("raw", "ATB", "S32", "selected", "uniform", "dual", "single")
CONTROLS = (23, 24, 25, 29, 30)
EVENTS = (26, 27, 28)
STRIPS = (0.35, 0.5, 0.65)
CENTER = 94
BAND = slice(50, 75)
PATCH = slice(CENTER - 7, CENTER - 2)
Xs = np.arange(189) - CENTER
GRID = np.arange(181) / 10.0


def gray(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(float)


def cyan(rgb):
    x = rgb.astype("d")
    return (x[..., 1] + x[..., 2]) * 0.5 - x[..., 0]


def crossing(signal, level):
    n = len(signal)
    x = np.arange(n) - CENTER
    core = np.median(signal[abs(x) <= 3])
    edges = []
    for direction in (-1, 1):
        side = np.median(signal[(direction * x >= 21) & (direction * x <= 28)])
        threshold = side + level * (core - side)
        assert core > side + 20
        line = signal[CENTER + direction * np.arange(28)]
        k = int(np.where(line < threshold)[0][0])
        if k < 1:
            raise ValueError("Insufficient post support")
        t = (line[k - 1] - threshold) / (line[k - 1] - line[k])
        edges.append(direction * (k - 1 + t))
    return edges


def circular(rgb, r):
    """Independent two-dimensional raw blur, not an occlusion renderer."""
    if not r:
        return rgb.copy()
    d = int(np.ceil(r))
    grid = np.arange(-d, d + 1)[:, None] + (np.arange(12) - 5.5) / 12.0
    filt = (grid[:, None, :, None] ** 2 + grid[None, :, None, :] ** 2 <= r * r).mean((2, 3))
    value = cv2.filter2D(linear(rgb.astype("f") / 255.0), -1, filt / filt.sum())
    return byte(srgb(value))


def pulse(values):
    return float(values[27] - 0.5 * (values[26] + values[28]))


def measured(rgb):
    return float(gray(rgb[BAND, PATCH]).mean())


def event(values):
    return dict(levels=[values[i] for i in EVENTS], delta=pulse(values))


def bank(raw):
    curves = []
    levels = []
    for r in GRID:
        x = circular(raw, r)
        curves.append(cyan(x[BAND, CENTER - 26 : CENTER + 27]).mean(0))
        levels.append(measured(x))
    return np.asarray(curves), np.asarray(levels)


def profile_cost(curve, target):
    """Normalize out a constant chroma offset and a scalar contrast."""

    def normalized(x):
        x = x - x.mean(-1, keepdims=True)
        return x / np.maximum(1.0e-8, np.linalg.norm(x, axis=-1, keepdims=True))

    return ((normalized(curve) - normalized(target)) ** 2).sum(1)


def render_columns(items, scale=1.0):
    through = {k: {} for k in STRIPS}
    output = {k: {"left": {}, "right": {}} for k in STRIPS}
    for row in items:
        j = row["j"]
        rgb = row["raw"]
        plate = linear(rgb[BAND].astype("d") / 255.0)
        for frac in STRIPS:
            bounds = row["edges"][frac]
            _, old = strip_profile(plate, bounds, 0)
            for frame in old.values():
                np.testing.assert_array_equal(byte(srgb(frame)), rgb[BAND])
            radius = row["radius"] * scale
            t, new = strip_profile(plate, bounds, radius)
            through[frac][j] = dict(mean=float(t[PATCH].mean()), vector=t[PATCH].tolist())
            for name, frame in new.items():
                output[frac][name][j] = float(gray(byte(srgb(frame))[:, PATCH]).mean())
    return through, output


def two_dimensional(row, radius):
    """Check whether averaging vertical colour changes alters the strip result.

    For every target sample, evaluate 4096 positions on the aperture. Use
    nearest texels to match the piecewise-constant horizontal profile model.
    The assumed edges are continuous, the background remains in focus.
    """
    source = linear(row["raw"].astype("d") / 255.0)
    a, b = row["edges"][0.5]
    n = 4096
    t = np.arange(n) + 0.5
    angle = t * np.pi * (3 - np.sqrt(5))
    r = radius * np.sqrt(t / n)
    dx, dy = (r * np.cos(angle))[:, None, None], (r * np.sin(angle))[:, None, None]
    y = np.arange(BAND.start, BAND.stop)[None, :, None]
    x = Xs[PATCH][None, None, :]
    use = (x + dx >= a) & (x + dx < b)
    values = source[np.rint(y + dy).astype(int), np.rint(x + dx).astype(int) + CENTER]
    v = np.mean(use[..., None] * values, axis=0)
    w = 1 - use.mean(0)
    answers = {}
    for side, dist in (("left", a - Xs), ("right", Xs - b)):
        behind = np.median(source[BAND][:, (dist >= 5) & (dist < 10)], axis=1, keepdims=True)
        inside = (x[0] >= a) & (x[0] < b)
        bg = np.where(inside[..., None], behind, source[BAND, PATCH])
        out = v + bg * w[..., None]
        answers[side] = gray(byte(srgb(out))).mean()
    return w.mean(), answers


def side_stats(rgb, bounds):
    a, b = bounds[0.5]
    first = CENTER + round(a) + 2
    core = CENTER + round((a + b) / 2)
    band = gray(rgb[BAND])
    sig = cyan(rgb[BAND]).mean(0)
    x20 = crossing(sig, 0.2)[0]
    x80 = crossing(sig, 0.8)[0]
    return dict(inside=band[:, first : first + 5].mean(), center=band[:, core].mean(), width=x80 - x20)


def diagnostic(k, cache, *, save=False):
    _, q, f, m = source("libby")
    items = []
    for j, x, y, _ in locations():
        with np.load(key("libby", k, j)) as z:
            targets = {method: z[method] for method in COLUMNS}
        rgb = targets["raw"]
        c = cyan(rgb[BAND]).mean(0)
        bounds = {t: crossing(c, t) for t in STRIPS}
        a, b = bounds[0.5]
        core = (Xs >= a + 0.35 * (b - a)) & (Xs <= b - 0.35 * (b - a))
        profile = q[j - 1, y : y + 25, x - CENTER : x - CENTER + 189].astype("f") / 255
        tracked = m[j - 1, y : y + 25, x - CENTER : x - CENTER + 189]
        core_values = profile[:, core][~tracked[:, core]]
        if len(core_values) < 25:
            raise ValueError("Missing core")
        r = float(np.median(core_values) - f[j - 1]) * RADIUS * k / 16.0
        assert 0 < r < 15.0
        if j not in cache:
            cache[j] = (rgb, bank(rgb))
        np.testing.assert_array_equal(cache[j][0], rgb)
        curves, level = cache[j][1]
        costs = {
            method: profile_cost(curves, cyan(frame[BAND, CENTER - 26 : CENTER + 27]).mean(0))
            for method, frame in targets.items()
        }
        observed = {method: measured(frame) for method, frame in targets.items()}
        items.append(
            dict(
                j=j,
                raw=rgb,
                edges=bounds,
                radius=r,
                tracked=tracked[:, PATCH].mean(),
                costs=costs,
                levels=level,
                obs=observed,
                side={s: side_stats(y, bounds) for s, y in targets.items()},
            )
        )
    assert {r["j"] for r in items} == set(EVENTS + CONTROLS)
    methods = {}
    nominal = {a["j"]: float(np.interp(a["radius"], GRID, a["levels"])) for a in items}
    fixed = np.median([r["radius"] for r in items if r["j"] in CONTROLS])
    fixed_lev = {a["j"]: float(np.interp(fixed, GRID, a["levels"])) for a in items}
    through, output = render_columns(items)
    check = {r["j"]: two_dimensional(r, r["radius"]) for r in items if r["j"] in EVENTS}
    independent = dict(
        fraction=event({j: w[0] for j, w in check.items()}),
        **{side: event({j: w[1][side] for j, w in check.items()}) for side in ("left", "right")},
    )
    np.testing.assert_allclose(
        independent["fraction"]["levels"], [through[0.5][j]["mean"] for j in EVENTS], rtol=0, atol=0.001
    )
    for tag in COLUMNS:
        train = [r for r in items if r["j"] in CONTROLS]
        gain = np.arange(0.0, 1.801, 0.01)
        loss = np.mean(
            [np.interp(gain * r["radius"], GRID, r["costs"][tag], right=1.0e4) for r in train], axis=0
        )
        alpha = float(gain[np.argmin(loss)])
        fitted = {a["j"]: float(np.interp(alpha * a["radius"], GRID, a["levels"])) for a in items}
        obs = {a["j"]: a["obs"][tag] for a in items}
        empirical = {a["j"]: float(GRID[np.argmin(a["costs"][tag])]) for a in items}
        sensitivity = []
        for omit in CONTROLS:
            loss2 = np.mean(
                [
                    np.interp(gain * r["radius"], GRID, r["costs"][tag], right=1.0e4)
                    for r in train
                    if r["j"] != omit
                ],
                axis=0,
            )
            sensitivity.append(gain[np.argmin(loss2)])
        side = {
            field: event({a["j"]: a["side"][tag][field] for a in items})
            for field in ("inside", "center", "width")
        }
        methods[tag] = dict(
            observed=event(obs),
            gain=alpha,
            off_event_loss=loss.min(),
            other=side,
            leave_one_out_gain=[min(sensitivity), max(sensitivity)],
            predicted_by_disc=event(fitted),
            gap=pulse(obs) - pulse(fitted),
            heldout_disc_radius_27=alpha * next(x["radius"] for x in items if x["j"] == 27),
            fitted_disc_radius_27=empirical[27],
            raw_curve_minimum=empirical,
        )
    if save:
        small = [{k: x[k] for k in ("j", "radius", "edges", "tracked", "obs")} for x in items]
        put(
            DEST / f"registered-{k}.json",
            tidy(dict(frames=small, through=through, strip=output, methods=methods)),
        )
    return tidy(
        dict(
            k=k,
            independent=independent,
            source_radius=event({r["j"]: r["radius"] for r in items}),
            constant_radius=fixed,
            disc=event(nominal),
            disc_constant=event(fixed_lev),
            fraction={str(t): event({j: w["mean"] for j, w in d.items()}) for t, d in through.items()},
            sides={str(t): {side: event(z) for side, z in v.items()} for t, v in output.items()},
            methods={
                s: {field: v for field, v in d.items() if field != "raw_curve_minimum"}
                for s, d in methods.items()
            },
            limits={str(t): [x["edges"][t] for x in items if x["j"] in EVENTS] for t in STRIPS},
        )
    )


def compact(data):
    return dict(
        post_radius_27=data["source_radius"]["levels"][1],
        straight_strip_visibility_27={t: v["levels"][1] for t, v in data["fraction"].items()},
        analytic_pulse={t: {s: q["delta"] for s, q in v.items()} for t, v in data["sides"].items()},
        independent_pulse={k: data["independent"][k]["delta"] for k in ("left", "right")},
        fixed_aperture_raw_disc_pulse=data["disc_constant"]["delta"],
        variable_aperture_raw_disc_pulse=data["disc"]["delta"],
        methods={
            key: dict(
                delta=v["observed"]["delta"],
                edge_relative_delta=v["other"]["inside"]["delta"],
                center_delta=v["other"]["center"]["delta"],
                width20_80=v["other"]["width"]["levels"][1],
                heldout_scale=v["gain"],
                scale_without_one=v["leave_one_out_gain"],
                predicted_delta=v["predicted_by_disc"]["delta"],
                heldout_disc_radius_27=v["heldout_disc_radius_27"],
                fit_disc_radius_27=v["fitted_disc_radius_27"],
            )
            for key, v in data["methods"].items()
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    p.add_argument(
        "--record",
        action="store_true",
        help="Write a small diagnostic record after the figure and notes are available",
    )
    args = p.parse_args()
    cv2.setNumThreads(1)
    DEST.mkdir(exist_ok=True)
    shared = {}
    results = {}
    for k in [16, 32]:
        z = diagnostic(k, shared, save=args.save)
        if args.save:
            put(DEST / f"summary-{k}.json", z)
        results[str(k)] = compact(z)
        print(k, z["source_radius"], "at constant", z["constant_radius"], "raw", z["disc"], z["disc_constant"])
        print("2D", z["independent"])
        for t in STRIPS:
            a = str(t)
            print(
                a,
                np.round(z["limits"][a], 2).tolist(),
                np.round(z["fraction"][a]["levels"], 3),
                "pulse",
                np.round([s["delta"] for s in z["sides"][a].values()], 2),
            )
        for method, r in z["methods"].items():
            print(
                method,
                np.round(
                    [
                        r["observed"]["delta"],
                        r["gain"],
                        r["heldout_disc_radius_27"],
                        r["fitted_disc_radius_27"],
                        r["predicted_by_disc"]["delta"],
                        r["gap"],
                    ],
                    3,
                ),
            )

    if args.record:
        outputs = [
            str((DEST / f).relative_to(ROOT))
            for f in ("OPPO-pillar-optics.png", "汇总.md", "summary-16.json", "summary-32.json")
        ]
        assert all((ROOT / p).exists() for p in outputs)
        payload = dict(
            name=DEST.name,
            base="a6c3b61",
            source="DAVIS libby, registered native 720p crops, ATB enlarged from 576p.",
            reference="No real optical reference. Two counterfactual plates have identical zero aperture RGB.",
            study="Exploratory, no model changes. Center frame minus mean of immediate neighbors in 8-bit luma units.",
            controls=CONTROLS,
            held_out=EVENTS,
            patch="x=-7..-3 and y=0..24 relative to the stored post registration",
            assumptions="A straight opaque strip and an in-focus rear. Cyan score (G+B)/2-R with 35%, 50%, 65% crossings. 4096 spatial aperture samples as a check.",
            labels={
                "selected": "angular response",
                "S32": "original local32",
                "single": "angular + single",
                "dual": "angular + dual",
                "uniform": "angular + uniform compensation",
            },
            results=results,
            outputs=outputs,
            conclusion="The patch is near the left boundary. Larger defocus can expose a brighter hidden surface. Output width and hidden content confound pulse magnitude. Do not optimize this one number alone.",
        )
        path = ROOT / "03_实验记录/records" / (DEST.name + ".json")
        assert len(json.dumps(payload).encode()) < 300000
        put(path, payload)


if __name__ == "__main__":
    main()
