"""Separate thin-layer identity failure from radius failure in the frozen pull.

Compare the original head, the matched weak-guidance control, the additive
alternative, and using the latter only where original support was missing.
Truth-assisted radius and coverage swaps are labeled separately.
"""

import argparse
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.camera_report import R3
from route3_ff_motion.near_train import load, synth
from route3_ff_motion.rack_atb import CONTROL_RADIUS, OUT, POLE, path_specs
from route3_ff_motion.rack_video import NEAR_WEIGHTS, predict
from route3_ff_motion.render import restore
from route3_ff_motion.stability import read
from src.aperture_renderer import srgb_to_linear
from src.ff_disparity import RADIUS
from src.ff_near import NearLayer
from src.ff_rack import observation, transport
from src.ff_rack_near import block
from src.ff_shutter import ShutterPlate, feasible

FOLDER = OUT / "weak-study"


def networks():
    return {
        "old": restore(NearLayer(), NEAR_WEIGHTS),
        "weak": restore(NearLayer(), OUT / "weak/net.pt"),
        "free": restore(NearLayer(infer_missing=True), OUT / "free/net.pt"),
    }


def parts(models, image, mask, signed):
    items = {k: net(image, mask, signed) for k, net in models.items()}
    original, free = items["old"], items["free"]
    fraction = 1 - original.support
    a = torch.lerp(original.opacity, free.opacity, fraction)
    radius = torch.lerp(original.radius, free.radius, fraction)
    proposal = torch.lerp(original.sharp, free.sharp, fraction)
    bg, pm = feasible(srgb_to_linear(image), proposal, a)
    items["missing"] = original._replace(opacity=a, sharp=bg, premultiplied=pm, radius=radius)
    return items


def calibrate(models, weak):
    data = load("dev", "cuda")
    seed = 700019 if weak else 700017
    rng = torch.Generator("cuda").manual_seed(seed)
    scores = defaultdict(list)

    def count(v):
        return v.sum((1, 2, 3))

    for _ in range(40):
        raw, track, signed, alpha, _, _, _, radius = synth(data, rng, 32, weak=weak)
        truth = alpha > 0.5
        n = count(truth).float()
        depth = count(truth & (signed > 1)) / n.clamp_min(1.0)
        for k, answer in parts(models, raw, track, signed).items():
            mask = answer.opacity > 0.5
            recall = count(truth & mask) / n.clamp_min(1.0)
            iou = count(truth & mask) / count(truth | mask).clamp_min(1.0)
            mae = count(abs(answer.radius - radius) * truth) / n.clamp_min(1.0)
            rate = count(mask).float() / (truth.shape[-1] * truth.shape[-2])
            scores[k].append(torch.stack((n, depth, recall, iou, mae, rate), 1).cpu().numpy())
    summary = {}
    for k, data in scores.items():
        matrix = np.concatenate(data)
        n, valid = matrix[:, :2].T
        categories = {
            "absent": n == 0,
            "present": n > 0,
            "weak": (n > 0) & (valid < 0.25),
            "strong": (n > 0) & (valid >= 0.75),
        }
        row = {}
        for name, ok in categories.items():
            if not ok.any():
                continue
            row[name] = dict(n=int(ok.sum()), output_fraction=float(matrix[ok, 5].mean()))
            if name != "absent":
                row[name].update(
                    zip(("recall", "iou", "radius_mae"), matrix[ok, 2:5].mean(0).tolist(), strict=True)
                )
        summary[k] = row
    print("calibration", seed, summary, flush=True)
    return dict(seed=seed, n=1280, summary=summary)


def profile(code):
    from route3_ff_motion.movies import load_assets
    from route3_ff_motion.rack_stress import assets, inputs, specs

    if code in POLE:
        root, q, f, m, focus, t, _ = path_specs(code, "profile")
        row = read(root / "scene.json")
        row["k"] = CONTROL_RADIUS
        layers = load_assets(row)
        originals = (cv2.imread(str(root / f"input/{j + 1:05d}.png"))[:, :, ::-1] for j in range(len(q)))
    else:
        row, layers = assets(code)
        q, m, f, focus, t, _ = specs(code)
        originals = inputs(code)
    return originals, row, layers, q, m, f, focus, t


def evaluate(code, net, models, *, local=False, decoder=None, directory=None):
    from route3_ff_motion.rack_occlusion import put_panel
    from route3_ff_motion.rack_probe import (
        SIZE,
        colors,
        ground_truth,
        measure,
        pole_masks,
        resize,
        stats,
    )

    if (directory is None) != (decoder is None) or (local and decoder is not None):
        raise ValueError("New estimates require a separate output directory")
    output = directory or (OUT / "local-study" if local else FOLDER)
    output.mkdir(exist_ok=True)
    target = output / (code + ".json")
    if target.exists():
        return
    start = time.monotonic()
    originals, row, layers, q, m, f, focus, t = profile(code)
    height = layers[2].shape[0]
    gt = resize(layers[2][..., 3])
    valid = gt > 0.75
    active = torch.as_tensor(gt, device="cuda")[None, None]
    gt_radius = torch.full_like(active, row["ro"] * SIZE[1] / height)
    agg = []
    details = []
    prev = None
    for j, rgb in enumerate(originals):
        image = resize(rgb)
        raw = torch.as_tensor(image, device="cuda").permute(2, 0, 1)[None].float() / 255.0
        disparity = resize(q[j].astype("f") / 255)
        mask = cv2.resize(m[j].astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
        scene = predict(net, image[:, :, ::-1], mask, disparity, float(f[j]), 0.8 * RADIUS)
        radius = torch.as_tensor((disparity - scene.anchor) * scene.strength, device="cuda")[None, None]
        track = torch.as_tensor(mask, device="cuda").float()[None, None]
        estimates = (decoder or parts)(models, raw, track, radius)
        if local:
            from src.ff_rack_near import local_variants

            old = estimates["old"]
            estimates = {"old": old, **dict(local_variants(track, raw, old, estimates["free"]))}
        views = {}
        info = {}
        for k, v in estimates.items():
            a = v.opacity[0, 0].cpu().numpy()
            r = v.radius[0, 0].cpu().numpy()
            info[k] = [
                float((a[valid] > 0.5).mean()),
                float((a[gt < 0.01] > 0.5).mean()),
                None if row.get("rear_strip") else float(abs(r[valid] - row["ro"] * 0.8).mean()),
                float(r[valid].mean()),
            ]
        # All three reference interventions leave the underlying image estimate unchanged.
        old = estimates["old"]
        if code.startswith("thin") and not local and decoder is None:
            estimates.update(
                gt_opacity=old._replace(opacity=active),
                gt_radius=old._replace(radius=gt_radius),
                gt_both=old._replace(opacity=active, radius=gt_radius),
            )
        maximum = 0.0
        for k, v in estimates.items():
            state = block(scene, v.opacity, v.radius, inferred=v.sharp)
            maximum = max(maximum, float((observation(state) - observation(scene)).abs().max()))
            y = transport(state, float(focus[j]))["forward"]
            if not torch.isfinite(y).all():
                raise ValueError("Nonfinite image")
            views[k] = colors(y)
        assert maximum < 1.0e-5
        original, gold, behind = ground_truth(row, layers, j, t[j], behind=True)
        np.testing.assert_array_equal(rgb, original)
        regions = pole_masks(layers[2], behind)
        regions["elsewhere"] = resize(
            (cv2.dilate(layers[2][..., 3], np.ones((49, 49), "uint8")) < 0.01).astype("f")
        )
        record, prev = measure(views, gold, regions, prev)
        agg.append(record)
        values = dict(frame=j + 1, error=record, coverage=info, zero=maximum)
        if decoder is not None:
            # Reference masks are used only after all views have been formed.
            # Count strip pixels which are actually exposed in rear-order tests.
            subject = resize(behind)
            parts_ground_truth = {
                "exposed": valid & (subject < 0.02),
                "occluded": valid & (subject > 0.98),
                "mixed": valid & (subject >= 0.02) & (subject <= 0.98),
            }
            counts = {}
            for band, area in parts_ground_truth.items():
                counts[band] = {"n": int(area.sum())}
                for name, pred in estimates.items():
                    occ = pred.opacity[0, 0].cpu().numpy()
                    counts[band][name] = int(((occ > 0.5) & area).sum())
            assert sum(row["n"] for row in counts.values()) == valid.sum()
            values["location"] = counts
        details.append(values)
        if j == 5:
            bounds = (round(row["pole_x"] * 0.8) - 140, 124, 280, 328)
            put_panel(
                output / f"{code}.png",
                [image, gold, *views.values()]
                if local or decoder is not None
                else [image, gold, views["old"], views["weak"], views["free"], views["missing"]],
                [],
                bounds,
            )
    assert len(details) == 11
    values = stats(agg, list(views))
    before = read(OUT / ("blocker/profile" if code in POLE else "stress") / f"{code}.json")
    for zone in ("near_edge", "full", "over_subject", "over_far"):
        np.testing.assert_allclose(
            values[zone]["old"], before["scores"]["full"][zone]["net"], atol=0.0001, rtol=0
        )
    print(
        code,
        np.round([r[0] for r in values["near_edge"].values()], 3),
        round(time.monotonic() - start, 2),
        flush=True,
    )
    put(target, dict(keys=list(views), seconds=time.monotonic() - start, scores=values, frames=details))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codes", nargs="*")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    FOLDER.mkdir(exist_ok=True)
    nets = networks()
    if args.calibrate:
        put(
            FOLDER / "validation.json",
            {k: calibrate(nets, v) for k, v in (("standard", False), ("weak", True))},
        )
        return
    from route3_ff_motion.rack_stress import CASES

    net = restore(ShutterPlate(), R3 / "shutter/plates/fit/net.pt")
    available = [c for c in CASES if not c.startswith("behind")] + POLE
    for code in args.codes or available:
        if code not in available:
            raise ValueError("Expected a development clip with a foreground occluder")
        evaluate(code, net, nets, local=args.local)


if __name__ == "__main__":
    main()
