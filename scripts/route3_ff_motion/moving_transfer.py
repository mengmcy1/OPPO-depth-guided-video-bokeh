"""Frozen digital shifts plus actual transfer to the same development cues."""

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.moving_eval import fields, models, summary, traces
from route3_ff_motion.moving_source import DEST
from route3_ff_motion.near_mixed import DEST as SOURCE
from route3_ff_motion.near_mixed import IDS, assets, inputs
from route3_ff_motion.rack_atb import POLE, REAL, path_specs
from route3_ff_motion.rack_probe import colors, ground_truth, measure, pole_masks, stats
from route3_ff_motion.rack_stress import CASES, specs
from route3_ff_motion.rack_video import predict
from route3_ff_motion.rack_weak import profile
from route3_ff_motion.stability import read
from src.ff_disparity import RADIUS
from src.ff_rack import transport

FOLDER = DEST / "transfer"


def get(code):
    if code in IDS:
        q, m, f, focus, t, decision = specs(code, folder=SOURCE)
        return list(inputs(code)), q, m, f, focus, t, decision["auto"]
    if code in REAL:
        root, q, f, m, focus, t, _ = path_specs(code, "profile")
        images = (cv2.imread(str(root / f"input/{j + 1:05d}.png"))[:, :, ::-1] for j in range(len(q)))
        return images, q, m, f, focus, t, read(SOURCE.parent / "local" / (code + ".json"))["automatic"]
    images, _, _, q, m, f, focus, t = profile(code)
    return list(images), q, m, f, focus, t, not code.startswith("behind")


def compare(code, trace, images, q, m, f, focus, t, nets):
    """Calculate the actual two exposures on a changed clip only."""
    if code in IDS:
        row, layers, rear = assets(code)
    else:
        _, row, layers, *_ = profile(code)
        rear = None
    plate, primary, correction = nets
    logs = []
    prev = None
    for j, img in enumerate(images):
        rgb, d, mask, _, _ = fields(img, q[j], m[j], f[j])
        estimates = {}
        for name in ("fixed", "aligned"):
            net = trace[name].predictor(j, primary, correction)
            scene = predict(plate, rgb[:, :, ::-1], mask, d, float(f[j]), 0.8 * RADIUS, blocker=net)
            estimates[name] = colors(transport(scene, float(focus[j]))["forward"])
        obs, gold, subject = ground_truth(row, layers, j, t[j], behind=True, back_strip=rear)
        np.testing.assert_array_equal(img, obs)
        zones = pole_masks(layers[-1], subject)
        if rear is not None:
            zones["rear"] = pole_masks(rear, subject)["over_far"]
        sums, prev = measure(estimates, gold, zones, prev)
        logs.append(sums)
    results = stats(logs, ["fixed", "aligned"])
    if code in IDS:
        ref = read(SOURCE / f"{code}.json")["scores"]["near_edge"]["tracked"]
    else:
        folder = SOURCE.parent / "trajectory"
        if (folder / f"{code}.json").exists():
            ref = read(folder / f"{code}.json")["scores"]["near_edge"]["tracked"]
        else:
            ref = read(SOURCE.parent / f"local/{code}.json")["scores"]["near_edge"]["old"]
    np.testing.assert_allclose(ref, results["near_edge"]["fixed"], atol=0.0001, rtol=0)
    return dict(scores=results, totals={k: np.sum([r[k] for r in logs], 0).tolist() for k in logs[0]})


def run(code, nets):
    target = FOLDER / (code + ".json")
    if target.exists():
        return
    images, q, m, f, focus, t, auto = get(code)
    shifts = code.startswith("thin")
    histories = traces(images, q, m, f, nets[2], digital=shifts)
    info = {k: summary(v) for k, v in histories.items()}
    fixed = histories["fixed"]
    aligned = histories["aligned"]
    if code in IDS:
        expected = read(SOURCE / f"{code}.json")["decision"]["tracks"]
    else:
        expected = read(SOURCE.parent / f"trajectory/{code}-track.json")
    for key in ("tracks", "used", "frames"):
        assert info["fixed"][key] == expected[key], (code, key)
    changes = []
    for j, ((a, areas), (b, other)) in enumerate(zip(fixed.labels, aligned.labels, strict=True)):
        np.testing.assert_array_equal(areas, other)
        marks = fixed.weights[a] != aligned.weights[b]
        if marks.any():
            changes.append(j + 1)
    print(code, auto, [x["frames"] for x in info.values()], len(changes), flush=True)
    result = dict(auto=auto, tracks=info, changes=changes)
    if auto and changes:
        if code in REAL:
            from route3_ff_motion.near_balance import decision, real

            counter = iter(range(len(q)))

            def decoder(models, raw, track, signed):
                return {
                    k: v
                    for k, v in decision(models, raw, track, signed, schedule=(aligned, next(counter))).items()
                    if k in ("old", "balanced", "thin", "tracked")
                }

            cine = FOLDER / "clips"
            cine.mkdir(exist_ok=True)
            real(code, nets[0], {"old": nets[1], "balanced": nets[2]}, cine, decoder=decoder)
            result["real"] = read(cine / f"{code}.json")["metrics"]
        else:
            result.update(compare(code, histories, images, q, m, f, focus, t, nets))
    put(target, result)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    FOLDER.mkdir(exist_ok=True)
    nets = models()
    for c in [*REAL, *CASES, *POLE, *IDS]:
        run(c, nets)


if __name__ == "__main__":
    main()
