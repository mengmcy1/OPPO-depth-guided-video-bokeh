"""Optical ablation on three-layer development videos and observed untracked edges."""

import argparse
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.camera import Clip
from route3_ff_motion.camera_report import R3
from route3_ff_motion.movies import N, load_assets
from route3_ff_motion.rack_atb import CONTROL_RADIUS, REAL, path_specs
from route3_ff_motion.rack_probe import (
    BLOCKED,
    FLAT,
    HOME,
    SIZE,
    TILT,
    colors,
    controls,
    ground_truth,
    measure,
    method_inputs,
    pole_masks,
    resize,
    stats,
    zones,
)
from route3_ff_motion.rack_video import predict
from route3_ff_motion.render import restore
from route3_ff_motion.stability import read
from src.ff_alpha import distance
from src.ff_disparity import RADIUS
from src.ff_layer_visibility import ablate
from src.ff_rack import transport
from src.ff_shutter import ShutterPlate

DEST = HOME / "visibility"
ROIS = {
    "libby": (403, 58, 316, 168),
    "goat": (0, 308, 287, 178),
    "dog": (310, 139, 303, 183),
    "swan": (399, 7, 308, 164),
}
FRAMES = {"libby": [26, 27, 28], "goat": [1, 17, 33], "dog": [1, 31, 60], "swan": [1, 26, 50]}


def compare(scene, focus):
    views, pixels = ablate(scene, focus)
    original = transport(scene, focus)["forward"]
    difference = float((original - views["plain"]).abs().max())
    if not difference < 1.0e-4:
        raise ValueError(f"Unexpected discrepancy {difference}")
    return {k: colors(v) for k, v in views.items()}, {k: v.cpu().numpy() for k, v in pixels.items()}, difference


def put_panel(path, images, extras, bounds):
    x, y, w, h = bounds
    cut = np.s_[y : y + h, x : x + w]
    parts = [m[cut] for m in images]
    width = len(parts) // 2
    strip = np.vstack([np.hstack(parts[:width]), np.hstack(parts[width:])])
    if extras:
        row = [
            cv2.applyColorMap((np.clip(m[cut], 0, 1) * 255).astype("uint8"), cv2.COLORMAP_VIRIDIS)[:, :, ::-1]
            for m in extras
        ]
        strip = np.vstack((strip, np.hstack(row)))
    if not path.exists() and not cv2.imwrite(str(path), strip[:, :, ::-1]):
        raise OSError(path)


def diagnostics(views, raw, m, disparity, focus, weight):
    dist = distance(m)
    gray = lambda v: cv2.cvtColor(v, cv2.COLOR_RGB2GRAY).astype("f")

    def hf(x):
        a = gray(x)
        return np.abs(a - cv2.blur(a, (3, 3)))

    freq = hf(raw)
    # Exclude detector borders, where a displaced observation can legitimately leave the image.
    band = (dist < -24) & (np.abs(disparity - focus) * 0.8 * RADIUS >= 2.0)
    band[:20] = False
    band[-20:] = False
    band[:, :20] = False
    band[:, -20:] = False
    groups = {"all": band, "missing": band & (weight["hole"] > 0.05), "mixed": band & (weight["mixed"] > 0.05)}
    result = {}
    for name, v in views.items():
        excess = np.maximum(hf(v) - freq, 0)
        for label, support in groups.items():
            result.setdefault(label, {"n": int(support.sum())})[name] = float(excess[support].sum(dtype="d"))
    return result


def region_study(scene, focus, raw, mask, q, predictor):
    from src.ff_rack import observation
    from src.ff_rack_near import hypotheses

    bgr = torch.as_tensor(raw.copy(), device="cuda").float().permute(2, 0, 1)[None] / 255.0
    tracked = torch.as_tensor(mask, device="cuda").float()[None, None]
    s = torch.as_tensor((q - scene.anchor) * scene.strength, device="cuda")[None, None]
    source = observation(scene)
    base = transport(scene, focus)["forward"]
    views = {"plain": colors(base)}
    stats = {}
    err = 0.0
    for name, parts in hypotheses(scene, predictor, bgr, tracked, s):
        methods = ("forward",) if name == "net_alpha" else ("forward", "pull")
        result = transport(parts, focus, methods=methods)
        err = max(err, float((source - observation(parts)).abs().max()))
        views[name] = colors(result["forward"])
        if "pull" in result:
            views[name + "_pull"] = colors(result["pull"])
        stats[name] = parts.blocker.rgba[..., 3].cpu().numpy()
        stats[name + "_lead"] = parts.blocker.lead.cpu().numpy()
    assert err < 1.0e-5 and all(np.isfinite(v).all() for v in stats.values())
    return views, stats, err


def study_folder(near):
    return HOME / "blocker" if near is not None else DEST


def real(code, net, trial, near=None):
    root = study_folder(near) / ("sample" if trial else "real")
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{code}.json"
    if path.exists():
        return
    src, q, anchors, masks, focus, amount, _ = path_specs(code, "profile")
    results = []
    prev = last = None
    t0 = time.monotonic()
    for j in np.array(FRAMES[code]) - 1 if trial else range(len(q)):
        bgr = resize(cv2.imread(str(src / f"input/{j + 1:05}.png")))
        disparity = resize(q[j].astype("f") / 255)
        m = cv2.resize(masks[j].astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
        frame = predict(net, bgr, m, disparity, float(anchors[j]), 0.8 * RADIUS)
        raw = bgr[:, :, ::-1].copy()
        if near is None:
            views, weights, err = compare(frame, float(focus[j]))
        else:
            views, weights, err = region_study(frame, float(focus[j]), raw, m, disparity, near)
        if j + 1 in FRAMES[code]:
            if near is None:
                extras = [disparity, weights["hole"] * 2, weights["mixed"] * 2]
                sequence = [raw, views["plain"], views["pull"], views["near"], views["fill"], views["both"]]
            else:
                extras = [disparity, weights["threshold"], weights["net"]]
                sequence = [
                    raw,
                    views["plain"],
                    views["threshold"],
                    views["net"],
                    views["net_alpha"],
                    views["net_pull"],
                ]
            put_panel(
                root / f"{code}-{j + 1:02}.png",
                sequence,
                extras,
                ROIS[code],
            )
        if near is None:
            change = diagnostics(views, raw, m, disparity, focus[j], weights)
        else:
            change = {k: float(abs(v.astype("f") - views["plain"]).mean()) for k, v in views.items()}
            if not trial:
                from route3_ff_flicker import correspondence, luma

                from route3_ff_motion.scores import full_measure
                from route3_ff_motion.validation import check_annotation

                manual, _ = check_annotation(code, j + 1)
                manual = cv2.resize(manual.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
                lum = luma(raw)
                flow = None if last is None else correspondence(last, lum)
                score, prev = full_measure(raw, distance(manual), views, prev, flow)
                last = lum
                change["diagnostic"] = {
                    k: {m: v[m] for m in ("temporal", "core", "far", "broad_excess") if m in v}
                    for k, v in score.items()
                }
        x, y, w, h = ROIS[code]
        rates = {k: float(v[y : y + h, x : x + w].mean()) for k, v in weights.items()}
        results.append({"number": int(j + 1), "max_replay": err, "area": rates, "hf": change})
    put(path, dict(frames=results, time=time.monotonic() - t0))
    print(
        code,
        round(time.monotonic() - t0, 2),
        len(results),
        np.round(np.mean([list(k["area"].values()) for k in results], 0), 4),
        flush=True,
    )


def synth(code, net, mode, trial, near=None):
    root = study_folder(near) / (("pilot-" if trial else "") + mode)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{code}.json"
    if path.exists():
        return
    clip = Clip(code)
    row = read(clip.root / "scene.json")
    assets = load_assets(row)
    occ = assets[2]
    if mode == "profile":
        row["k"] = CONTROL_RADIUS
        _, q, anchors, _, curve, t, _ = path_specs(code, mode)
    else:
        anchors, _, curve, t, _ = controls(clip, row, mode)
    results = []
    old = None
    t0 = time.monotonic()
    groups = defaultdict(list)
    for j in [0, 5, 10] if trial else range(N):
        x, m, d, _ = method_inputs(clip, row, j, mode)
        if mode == "profile":
            d = resize(q[j].astype("f") / 255)
        bgr = resize(x)
        frame = predict(net, bgr, m, d, float(anchors[j]), clip.strength)
        if near is None:
            views, weights, err = compare(frame, float(curve[j]))
        else:
            views, weights, err = region_study(frame, float(curve[j]), bgr[:, :, ::-1], m, d, near)
        raw, truth, a = ground_truth(row, assets, j, t[j], behind=occ is not None)
        np.testing.assert_array_equal(raw, x[:, :, ::-1])
        # In the pole footprint use coverage *behind* the bar, not its occluded mask.
        masks = pole_masks(occ, a) if occ is not None else zones(a)
        scores, old = measure(views, truth, masks, old)
        groups["full"].append(scores)
        phase = "start" if t[j] == 0 else "end" if t[j] == 1 else "move"
        groups[phase].append(scores)
        near_edge = masks["near_edge" if occ is not None else "edge"]
        rates = {k: float((px * near_edge).sum() / near_edge.sum()) for k, px in weights.items()}
        if near is not None and occ is not None:
            valid = resize(occ[..., 3]) > 0.75
            for kind in ("threshold", "net", "net_alpha"):
                rates[kind + "_recall"] = float((weights[kind][valid] > 0.5).mean())
                rates[kind + "_radius_abs"] = float(
                    np.mean(np.abs(weights[kind + "_lead"][valid] - row["ro"] * 0.8))
                )
            rates["positive"] = float(((d[valid] - anchors[j]) * clip.strength > 1).mean())
            rates["tracked"] = float(m[valid].mean())
        if near is not None and occ is None:
            rates["false_positive"] = float((weights["net"] > 0.5).mean())
            rates["threshold_positive"] = float((weights["threshold"] > 0.5).mean())
        results.append(
            dict(frame=j + 1, phase=phase, focus=float(curve[j]), max_replay=err, sums=scores, region=rates)
        )
        if j in (0, 5, 10) and occ is not None:
            bounds = (int(0.8 * row["pole_x"]) - 82, 65, 164, 420)
            put_panel(
                root / f"{code}-{j + 1:02}.png",
                [truth, views["plain"], views["pull"], views["near"], views["fill"], views["both"]]
                if near is None
                else [
                    truth,
                    views["plain"],
                    views["threshold"],
                    views["net"],
                    views["net_alpha"],
                    views["net_pull"],
                ],
                [],
                bounds,
            )
    keys = list(views)
    metrics = {k: stats(v, keys) for k, v in groups.items()}
    if not trial and code in FLAT:
        ref = read(HOME / f"study/{mode}/{code}.json")
        for phase in groups:
            for area, v in metrics[phase].items():
                np.testing.assert_allclose(v["plain"], ref["scores"][phase][area]["plate"], atol=0.0001, rtol=0)
    put(path, dict(keys=keys, scores=metrics, frames=results, time=time.monotonic() - t0))
    print(
        code,
        mode,
        round(time.monotonic() - t0, 1),
        np.round([metrics["full"]["near_edge" if occ is not None else "edge"][k][0] for k in keys], 3),
        flush=True,
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("codes", nargs="*")
    p.add_argument("--trial", action="store_true")
    p.add_argument("--blocker", action="store_true")
    p.add_argument("--ordinary", action="store_true", help="Negative controls without an occluding bar")
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    net = restore(ShutterPlate(), R3 / "shutter/plates/fit/net.pt")
    near = None
    if args.blocker:
        from src.ff_near import NearLayer

        near = restore(NearLayer(), HOME.parent / "route3-ff-stability-2026-12-17/near/net.pt")
    if args.ordinary and not args.blocker:
        p.error("--ordinary requires --blocker")
    for code in args.codes or ([*FLAT, *TILT] if args.ordinary else [*REAL, *BLOCKED]):
        if code in REAL:
            real(code, net, args.trial, near)
        elif code in FLAT + TILT and args.ordinary:
            synth(code, net, "profile", args.trial, near)
        else:
            assert code in BLOCKED
            for mode in ("given", "profile"):
                synth(code, net, mode, args.trial, near)


if __name__ == "__main__":
    main()
