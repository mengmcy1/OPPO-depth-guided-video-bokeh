"""A matched loss-only change for weakly observed foregrounds. No test scenes."""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from route3_ff_flicker import correspondence, luma

from route3_ff_motion.camera_report import R3
from route3_ff_motion.rack_atb import OUT, POLE, REAL, path_specs
from route3_ff_motion.rack_probe import SIZE, colors, resize
from route3_ff_motion.rack_scene import FOCUS, LEAVES
from route3_ff_motion.rack_stress import CASES
from route3_ff_motion.rack_video import predict
from route3_ff_motion.rack_weak import calibrate, evaluate, networks
from route3_ff_motion.render import restore
from route3_ff_motion.scores import average, full_measure
from route3_ff_motion.stability import read
from route3_ff_motion.validation import check_annotation
from src.ff_alpha import distance
from src.ff_disparity import RADIUS
from src.ff_near import NearLayer
from src.ff_rack import observation, transport
from src.ff_rack_near import block, local_variants, use_blocker
from src.ff_shutter import ShutterPlate

DEST = OUT.parent / "route3-ff-balance-2026-12-17"


def decision(nets, raw, track, radius, *, schedule=None):
    if set(nets) == {"old", "balanced"}:
        old, balanced = (nets[k](raw, track, radius) for k in ("old", "balanced"))
        scheduled = None
        if schedule is not None:
            history, j = schedule
            scheduled = history.region(j, balanced.opacity[0, 0].cpu().numpy())
        return dict(
            old=old,
            balanced=balanced,
            **dict(local_variants(track, raw, old, balanced, signed=radius, scheduled=scheduled)),
        )
    if "rear" in nets:
        return {k: nets[k](raw, track, radius) for k in ("old", "balanced", "empty", "rear")}
    names = ["old", "free", "balanced"]
    values = {k: nets[k](raw, track, radius) for k in names}
    values["linked"] = dict(local_variants(track, raw, values["old"], values["balanced"]))["component"]
    return values


def replay_calibration(nets, folder):
    dest = folder / "validation.json"
    if dest.exists():
        return
    baseline = read(OUT / "weak-study/validation.json")
    data = {}
    for name, weak in (("standard", False), ("weak", True)):
        result = calibrate(nets, weak)
        assert result["n"] == baseline[name]["n"] and result["seed"] == baseline[name]["seed"]
        for label, groups in baseline[name]["summary"].items():
            for cat, values in groups.items():
                for k, val in values.items():
                    np.testing.assert_allclose(result["summary"][label][cat][k], val, atol=1.0e-6, rtol=0)
        data[name] = result
    put(dest, data)


def real(code, plate, models, folder, *, decoder=decision):
    """Force each near layer for a paired diagnostic. Only use old annotations in scores."""
    dest = folder / f"{code}.json"
    if dest.exists():
        return
    root, q, anchor, m, focus, _, _ = path_specs(code, "profile")
    use, counts = use_blocker(q, m, anchor)
    original = read(OUT / f"blocker/real/{code}.json")
    old_libby = read(OUT / "layer-review/libby.json") if code == "libby" else None
    prev = last = None
    scores = []
    changes = []
    start = time.monotonic()
    for j in range(len(q)):
        bgr = resize(cv2.imread(str(root / f"input/{j + 1:05d}.png")))
        rgb = bgr[:, :, ::-1].copy()
        field = resize(q[j].astype("f") / 255)
        mask = cv2.resize(m[j].astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
        scene = predict(plate, bgr, mask, field, float(anchor[j]), RADIUS * 0.8)
        raw = torch.as_tensor(rgb, device="cuda").float().permute(2, 0, 1)[None] / 255
        signed = torch.as_tensor((field - scene.anchor) * scene.strength, device="cuda")[None, None]
        track = torch.as_tensor(mask, device="cuda").float()[None, None]
        values = decoder(models, raw, track, signed)
        images = {}
        report = {}
        for k, est in values.items():
            state = block(scene, est.opacity, est.radius, inferred=est.sharp)
            err = float((observation(state) - observation(scene)).abs().max())
            assert err < 1e-5
            images[k] = colors(transport(state, float(focus[j]))["forward"])
            report[k] = [float((est.opacity > 0.5).float().mean()), err]
        changes.append(report)
        label, _ = check_annotation(code, j + 1)
        mask = cv2.resize(label.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
        light = luma(rgb)
        flow = correspondence(last, light) if j else None
        record, prev = full_measure(rgb, distance(mask), images, prev, flow)
        last = light
        scores.append(record)
        if j:
            old = original["frames"][j]["hf"]["diagnostic"]["net"]
            np.testing.assert_allclose(record["old"]["temporal"], old["temporal"], atol=0.00001, rtol=0)
            if "free" in record and old_libby:
                np.testing.assert_allclose(
                    record["free"]["temporal"], old_libby["stats"][j]["free"]["temporal"], atol=0.00001, rtol=0
                )
        if old_libby and j + 1 in (26, 27, 28):
            for label, (x, y, w, h) in (("post", FOCUS), ("leaves", LEAVES)):
                stack = np.vstack([v[y : y + h, x : x + w] for v in [rgb, *images.values()]])
                path = folder / f"{label}-{j + 1:02d}.png"
                if not path.exists():
                    assert cv2.imwrite(str(path), stack[:, :, ::-1])
    metrics = average(scores)
    put(
        dest,
        dict(
            n=len(q),
            keys=list(images),
            automatic=use,
            counts=counts,
            metrics=metrics,
            changes=changes,
            frames=scores,
            seconds=time.monotonic() - start,
        ),
    )
    print(code, use, [round(x["temporal"], 4) for x in metrics.values()], flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codes", nargs="*")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paired", action="store_true")
    mode.add_argument("--local", action="store_true")
    parser.add_argument("--calibrate-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    folder = DEST / ("local" if args.local else "counter" if args.paired else "score")
    folder.mkdir(exist_ok=True)
    models = networks()
    models["balanced"] = restore(NearLayer(infer_missing=True), DEST / "balanced/net.pt")
    if args.paired:
        for k in ("empty", "rear"):
            models[k] = restore(NearLayer(infer_missing=True), DEST / k / "net.pt")
    if args.local:
        models = {k: models[k] for k in ("old", "balanced")}
    else:
        replay_calibration(models, folder)
    if args.calibrate_only:
        return
    plate = restore(ShutterPlate(), R3 / "shutter/plates/fit/net.pt")
    for code in args.codes or CASES + POLE + REAL:
        if code in REAL:
            real(code, plate, models, folder)
        elif code in CASES + POLE:
            evaluate(code, plate, models, decoder=decision, directory=folder)
        else:
            raise ValueError(code)


if __name__ == "__main__":
    main()
