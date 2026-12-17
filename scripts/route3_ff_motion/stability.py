"""Offline stability ablation. The post-selection DAVIS clips are excluded."""

import argparse
import json
import subprocess
import time
from collections import deque

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

from route3_ff_motion.camera_report import CODES, FOUR
from route3_ff_motion.camera_report import HOME as PREVIOUS
from route3_ff_motion.local_eval import evaluate_real, receive
from src.ff_temporal_optics import (
    gray_small,
    image_fields,
    mix,
    motion_pair,
    recombine,
    trajectory,
)

HOME = PREVIOUS.parent / "route3-ff-stability-2026-12-17"
ARMS = ("S32", "radius", "mixture", "both")


def read(path):
    return json.loads(path.read_text())


def encoded(image):
    return (image[0].permute(1, 2, 0) * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()


def inputs(clip):
    def one(j):
        picture = clip.frame(j)
        x, m, q, f, _ = picture
        return picture, gray_small(x, m.shape), image_fields(x, m, q, f, clip.strength)

    after = one(0)
    before = None
    forward = None
    for j in range(clip.n):
        current = after
        backward = forward
        if j + 1 < clip.n:
            after = one(j + 1)
            forward = motion_pair(current[1], after[1])
        path = None
        if 0 < j < clip.n - 1:
            path = trajectory(current[2], before[2], after[2], backward[::-1], forward)
        yield j, current[0], path
        before = current


def ablation(clip, renderer, stats):
    queue = deque(maxlen=3)
    head = renderer.heads["weights"]
    for j, (bgr, mask, q, fd, adj), path in inputs(clip):

        def one(disparity, bgr=bgr, mask=mask, fd=fd, adj=adj):
            images, x = renderer(
                bgr,
                None,
                None,
                mask,
                disparity,
                fd,
                adjacent=adj,
                strength=clip.strength,
                samples=32,
                scheme="split",
                keep_input=True,
                keep_float=True,
            )
            prob = head.coefficients(x).softmax(1)
            return images, x, prob

        base = one(q)
        if path is None:
            radius = base
            weight = delta = 0.0
        else:
            delta_map = path.delta[0, 0].cpu().numpy()
            new = (q + delta_map / clip.strength).clip(0, 1)
            np.testing.assert_array_equal(new[mask], q[mask])
            radius = one(new)
            weight = float(path.weight.mean())
            delta = float(np.abs(delta_map).mean())
        stats.append([weight, delta])
        queue.append((j, bgr[:, :, ::-1], path, base, radius))
        if path is None and not j:
            y = encoded(base[0]["adaptive"])
            np.testing.assert_array_equal(encoded(recombine(head, base, base[2])), y)
            yield j, bgr[:, :, ::-1], dict.fromkeys(ARMS, y)
        if j >= 2:
            left, centre, right = queue
            n, raw, way, _, _ = centre
            result = {}
            for idx, name, mixed in ((3, "S32", "mixture"), (4, "radius", "both")):
                state = centre[idx]
                result[name] = encoded(state[0]["adaptive"])
                probabilities = mix(state[2], left[idx][2], right[idx][2], way)
                result[mixed] = encoded(recombine(head, state, probabilities))
                if j == 2:
                    assert abs(float((probabilities.sum(1) - 1.0).abs().max())) < 2e-6
                    np.testing.assert_array_equal(encoded(recombine(head, state, state[2])), result[name])
            yield n, raw, {k: result[k] for k in ARMS}
    last = queue[-1]
    yield last[0], last[1], dict.fromkeys(ARMS, encoded(last[3][0]["adaptive"]))


def check(code):
    row = read(HOME / (code + ".json"))
    if code in CODES:
        last = read(PREVIOUS / "refitsyn" / (code + ".json"))
        for k in ("PSNR", "SSIM", "RM"):
            assert abs(last["mean"]["S32"][k] - row["mean"]["S32"][k]) < 1e-5
    else:
        last = read(PREVIOUS / "show" / (code + ".json"))
        assert last["n"] == row["n"]
        for k in ("temporal", "core", "far", "vepi"):
            assert abs(last["metrics"]["S32"][k] - row["metrics"]["S32"][k]) < 1e-6


@torch.inference_mode()
def run(codes):
    from route3_ff_motion.camera import NETS, Clip
    from route3_ff_motion.render import Render

    synthetic = all(c in CODES for c in codes)
    real = {p.stem for p in (PREVIOUS / "show").glob("*.json")} - {"head", "methods", "horse"}
    if not synthetic and not all(c in real and not c.endswith("-detail") for c in codes):
        raise ValueError("Choose clips from a single archived development set")
    weights = {**NETS, "weights": PREVIOUS / "matched/net.pt"}
    renderer = Render(
        HOME / "raster", weights, ("adaptive", "low", "projected"), device_controls=True, prune=True
    )
    proc = None
    jobs = [c for c in codes if not (HOME / (c + ".json")).exists()]
    if synthetic and jobs:
        proc = subprocess.Popen(
            [
                str(ROOT.parent / "envs/conda-magicbokeh/bin/python"),
                "-u",
                "-m",
                "route3_ff_motion.stability",
                "--receive",
            ],
            stdin=subprocess.PIPE,
        )
    start = time.monotonic()
    try:
        for code in jobs:
            clip = Clip(code)
            logs = []
            source = ablation(clip, renderer, logs)
            if synthetic:
                data = np.empty((clip.n, len(ARMS) + 1, 576, 1024, 3), np.uint8)
                for idx, (i, _, frames) in enumerate(source):
                    assert idx == i
                    with np.load(clip.root / f"frames/{i:03}.npz") as z:
                        data[i, 0] = cv2.resize(z["ref"], (1024, 576), interpolation=cv2.INTER_AREA)
                    for k, key in enumerate(ARMS):
                        data[i, k + 1] = frames[key]
                assert idx + 1 == clip.n == 11
                proc.stdin.write((json.dumps(code) + "\n").encode())
                proc.stdin.write(memoryview(data).cast("B"))
                proc.stdin.flush()
                print("Sent", code, round(time.monotonic() - start, 2), flush=True)
            else:
                scores = evaluate_real(clip, source, HOME)
                check(code)
                print(
                    code,
                    round(time.monotonic() - start, 2),
                    [round(scores[k]["temporal"], 5) for k in ARMS],
                    flush=True,
                )
            dest = HOME / (code + "-filter.json")
            if not dest.exists():
                put(dest, {"weight_abs_delta": logs})
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Scoring failed")
    for code in codes:
        check(code)
    print("Seconds", round(time.monotonic() - start, 1), "fallbacks", renderer.fast.fallbacks, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("codes", nargs="*")
    p.add_argument("--receive", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.receive:
        receive(HOME, ARMS)
    else:
        run(args.codes or FOUR)
