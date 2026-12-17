"""Re-use the earlier whole-shot gate and evaluate the two matched response heads."""

import time

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from route3_ff_flicker import correspondence, luma

from route3_ff_motion.camera import Clip
from route3_ff_motion.camera_report import tidy
from route3_ff_motion.movies import load_assets
from route3_ff_motion.near_probe import areas
from route3_ff_motion.post_factors import (
    COORDS,
    DEST,
    controls,
    crop,
    scores,
    simulator,
)
from route3_ff_motion.post_train import networks
from route3_ff_motion.rack_anchor import DEST as OLD
from route3_ff_motion.rack_anchor import cases
from route3_ff_motion.rack_atb import POLE
from route3_ff_motion.rack_probe import SIZE, measure, resize, stats, zones
from route3_ff_motion.scene import expose, shift
from route3_ff_motion.scores import average, full_measure
from route3_ff_motion.stability import encoded, read
from route3_ff_motion.validation import check_annotation
from src.ff_alpha import distance
from src.ff_aperture_response import ApertureStats, features
from src.ff_subject import distance_at, pair


def trained():
    return {tag + "_" + key: net for tag in ("normalized", "supervised") for key, net in networks(tag).items()}


def infer(model, heads, raw, mask, q, focus, adjacent, strength, *, stop=1.4):
    capture = ApertureStats()
    outputs, x = model(
        raw,
        None,
        None,
        mask,
        q,
        focus,
        adjacent=adjacent,
        strength=strength,
        samples=32,
        scheme="split",
        keep_float=True,
        keep_input=True,
        stop=stop,
        inspect_rays=capture,
    )
    y = outputs["adaptive"]
    responses = {"S32": encoded(y)}
    field = features(outputs, x, capture if capture.n else None)
    weight = {}
    for key, net in heads.items():
        output, values, gate = net(field, details=True)
        responses[key] = encoded(output)
        weight[key] = (values * gate)[0].permute(1, 2, 0).cpu().numpy()
    return responses, weight


def register(model, heads):
    if (DEST / "aligned.json").exists():
        return
    c = Clip("libby")
    frames = []
    bands = []
    for point in COORDS:
        j, x, y, _ = point
        data = c.frame(j - 1)
        exposures, weights = infer(model, heads, *data, c.strength)
        baseline = controls(c, point)
        baseline.update({k: crop(v, point) for k, v in exposures.items()})
        frames.append(baseline)
        if j == 27:
            pinhole, _ = infer(model, heads, *data, c.strength, stop=float("inf"))
            for v in pinhole.values():
                np.testing.assert_array_equal(v, data[0][:, :, ::-1])
        rs = np.s_[y - 50 : y + 135, x - 94 : x + 95]
        atb = cv2.imread(str(c.source / f"atb/{j:05d}.png"))
        atb = cv2.resize(atb, (1280, 720), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
        full = dict(raw=data[0][:, :, ::-1], ATB=atb, **exposures)
        with (DEST / f"local-{j:02}.npz").open("xb") as fp:
            np.savez_compressed(fp, **{k: v[rs] for k, v in full.items()})
        bands.append({k: crop(v, point).mean((0, 1)) for k, v in weights.items()})
    results = scores(frames)
    np.testing.assert_allclose(results["S32"]["selected"]["centre"]["changed"], 2.9145098, atol=1e-5)
    put(DEST / "aligned.json", tidy(dict(scores=results, weights=bands, pinhole=27)))
    for k in ["S32", *heads]:
        print(k, tidy(results[k]["selected"]["centre"]), flush=True)


def evaluate(code, model, heads):
    path = DEST / "clips" / (code + ".json")
    if path.exists():
        return
    clip = Clip(code)
    original = read(OLD / path.name)
    enabled, sizes = cases(clip)
    assert enabled and sizes == original["counts"]
    previous = None
    start = time.monotonic()
    logs = []
    mass = []
    if code in POLE:
        row = read(clip.root / "scene.json")
        fg, canvas, bar = load_assets(row)
        motion = np.asarray(row["velocity"])
    if not clip.synthetic:
        masks = np.stack(
            [cv2.resize(m.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0 for m in clip.masks]
        )
        distances = distance_at(masks)
        last = None
    for j in range(clip.n):
        raw, m, q, fd, adj = clip.frame(j)
        if not clip.synthetic:
            m, q, adj = masks[j], resize(q), pair(masks, j, distances)
        strength = clip.strength * (1 if clip.synthetic else 0.8)
        output, weights = infer(model, heads, raw, m, q, fd, adj, strength)
        output["ATB"] = cv2.imread(str(clip.source / f"atb/{j + 1:05}.png"))[:, :, ::-1].copy()
        mass.append({k: w.mean((0, 1)) for k, w in weights.items()})
        if clip.synthetic:
            with np.load(clip.root / f"frames/{j:03}.npz") as z:
                ref = resize(z["ref"])
                regions = zones(z["subject"].astype("f"))
            if code in POLE:
                obj = shift(fg, motion, j - 5)
                _, _, subject = expose(obj, canvas[80:800, 192:1472], motion * row["fraction"], (0, 0), 0)
                regions.update(
                    {
                        k: resize(v.astype("f"))
                        for k, v in areas(bar[..., 3], subject[..., 3]).items()
                        if k in {"near_edge", "over_subject", "over_far"}
                    }
                )
            items, previous = measure(output, ref, regions, previous)
        else:
            rgb = resize(raw)[:, :, ::-1]
            target, _ = check_annotation(code, j + 1)
            target = cv2.resize(target.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
            now = luma(rgb)
            flow = correspondence(last, now) if j else None
            items, previous = full_measure(rgb, distance(target), output, previous, flow)
            last = now
        logs.append(items)
    if clip.synthetic:
        metrics = stats(logs, list(output))
        for key in ["S32", "ATB"]:
            for zone in ["full", *(["near_edge"] if code in POLE else [])]:
                np.testing.assert_allclose(
                    metrics[zone][key], original["metrics"][zone][key], atol=1e-5, rtol=0
                )
        print(code, tidy(metrics.get("near_edge", metrics["full"])), flush=True)
    else:
        metrics = average(logs)
        for key in ["S32", "ATB"]:
            np.testing.assert_allclose(
                metrics[key]["temporal"], original["metrics"][key]["temporal"], atol=1e-5, rtol=0
            )
        print(code, [round(v["temporal"], 4) for v in metrics.values()], flush=True)
    put(
        path,
        dict(
            n=len(logs),
            seconds=time.monotonic() - start,
            keys=list(output),
            metrics=metrics,
            details=logs,
            weights=tidy(mass),
        ),
    )


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    (DEST / "clips").mkdir(exist_ok=True)
    model = simulator(("adaptive",))
    heads = trained()
    register(model, heads)
    active = [p.stem for p in sorted(OLD.glob("*.json")) if read(p).get("enabled")]
    assert len(active) == 7
    for k in active:
        evaluate(k, model, heads)


if __name__ == "__main__":
    main()
