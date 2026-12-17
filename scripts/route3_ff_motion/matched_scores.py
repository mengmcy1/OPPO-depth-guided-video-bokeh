"""Matched-grid verification of the camera study. All metrics use the same predictions.

Synthetic clips share one perceptual/flow scoring batch. For real videos
measure both downsampled and native 576p renders without upscaling ATB.
Only scalar outputs are persisted. No reference data enters inference.
"""

import argparse
import json
import subprocess
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

from route3_ff_motion.camera_report import CODES, REAL
from route3_ff_motion.local_eval import generate, receive
from route3_ff_motion.stability import HOME, PREVIOUS, read

OUT = HOME / "common"
LABELS = ("ATB", "old", "M96", "S32")
PREDICTORS = ("ATB", "old", "L96", "S32")
SIZE = (1024, 576)


def down(im):
    return cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA)


@torch.inference_mode()
def real(clip, gs, author):
    from route3_ff_flicker import correspondence, luma

    from route3_ff_motion.scores import average, full_measure
    from route3_ff_motion.validation import check_annotation
    from src.ff_alpha import distance
    from src.ff_subject import distance_at, pair

    prev = prev_raw = None
    masks = np.stack(
        [cv2.resize(v.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0 for v in clip.masks]
    )
    dist = distance_at(masks)
    values = []
    for i in range(clip.n):
        x, mask, q, focus, adj = clip.frame(i)
        orig = down(x)
        obs = orig[:, :, ::-1]
        atb = cv2.imread(str(clip.source / f"atb/{i + 1:05d}.png"))
        assert atb.shape == orig.shape
        # Same normalized lens setting on the two grids, including the fixed focus.
        high = gs(
            x, None, None, mask, q, focus, adjacent=adj, strength=clip.strength, samples=32, scheme="split"
        )["adaptive"]
        native = gs(
            x,
            None,
            None,
            masks[i],
            down(q),
            focus,
            adjacent=pair(masks, i, dist),
            strength=0.8 * clip.strength,
            samples=32,
            scheme="split",
        )["adaptive"]
        choices = {
            "ATB": atb[:, :, ::-1],
            "old_down": down(clip.reference(i)),
            "S32_down": down(high),
            "S32_native": native,
        }
        # Measurements below operate on identical decoded video grids.
        gt, manual = check_annotation(clip.code, i + 1)
        gt = cv2.resize(gt.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
        y = luma(obs)
        flow = None if i == 0 else correspondence(prev_raw, y)
        stats, prev = full_measure(obs, distance(gt), choices, prev, flow)
        prev_raw = y
        reference = author.edge_map(orig)
        for name, frame in choices.items():
            stats[name]["vepi"] = float(
                author.correlation(reference, author.edge_map(frame[:, :, ::-1].copy()), manual)
            )
        values.append(stats)
    means = average(values)
    assert len(values) == clip.n
    for record, variant, label in [("films", "old", "old_down"), ("show", "S32", "S32_down")]:
        prior = read(PREVIOUS / record / (clip.code + ".json"))["metrics"][variant]["vepi"]
        np.testing.assert_allclose(prior, means[label]["vepi"], rtol=0, atol=1.0e-7)
    item = {"n": clip.n, "metrics": {k: {m: metrics[m] for m in REAL} for k, metrics in means.items()}}
    put(OUT / (clip.code + ".json"), item)
    print(clip.code, "temporal", [round(x["temporal"], 4) for x in means.values()], flush=True)


def compare_synthetic(code):
    result = read(OUT / (code + ".json"))
    for label, source in zip(LABELS, PREDICTORS, strict=True):
        directory = "scores" if label in ("ATB", "old") else "refitsyn"
        previous = read(PREVIOUS / directory / (code + ".json"))
        for metric in ("PSNR", "SSIM", "RM"):
            np.testing.assert_allclose(
                result["mean"][label][metric], previous["mean"][source][metric], rtol=0, atol=1e-5
            )
        a = 1 + list(result["mean"]).index(label)
        b = 1 + list(previous["mean"]).index(source)
        for zone, err in result["edge"].items():
            np.testing.assert_allclose(
                np.take(err, [0, a]), np.take(previous["edge"][zone], [0, b]), rtol=0, atol=1e-6
            )


@torch.inference_mode()
def main(codes):
    from route3_ff_motion.camera import NETS, Clip
    from route3_ff_motion.render import Render

    real_codes = {p.stem for p in (PREVIOUS / "show").glob("*.json") if not p.stem.endswith("-detail")}
    real_codes -= {"horse", "methods", "head"}
    assert len(real_codes) == 12
    synthetic = all(c in CODES for c in codes)
    if not codes or not (synthetic or set(codes).issubset(real_codes)):
        raise ValueError("Select one archived development group")
    OUT.mkdir(exist_ok=True)
    todo = [c for c in codes if not (OUT / (c + ".json")).exists()]
    if not todo:
        return
    gs = Render(
        HOME / "raster",
        {**NETS, "weights": PREVIOUS / "matched/net.pt"},
        ("adaptive",),
        compact=True,
        device_controls=True,
        prune=True,
    )
    start = time.monotonic()
    if synthetic:
        cmd = [
            str(ROOT.parent / "envs/conda-magicbokeh/bin/python"),
            "-u",
            "-m",
            "route3_ff_motion.matched_scores",
            "--receive",
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as child:
            with child.stdin:
                for code in todo:
                    clip = Clip(code)
                    batch = np.empty((clip.n, len(LABELS) + 1, *SIZE[::-1], 3), "uint8")
                    for j, (_, _, views) in enumerate(generate(clip, gs, None, PREDICTORS)):
                        with np.load(clip.root / f"frames/{j:03}.npz") as z:
                            batch[j, 0] = down(z["ref"])
                        for col, item in enumerate(PREDICTORS, 1):
                            batch[j, col] = views[item]
                    assert j + 1 == clip.n == 11
                    child.stdin.write((json.dumps(code) + "\n").encode())
                    child.stdin.write(memoryview(batch).cast("B"))
                    child.stdin.flush()
            if child.wait():
                raise subprocess.CalledProcessError(child.returncode, cmd)
        for code in codes:
            compare_synthetic(code)
    else:
        from evaluate_davis_vepi import author_module

        author = author_module(read(ROOT / "configs/davis-eval-v2.json"))
        for code in todo:
            real(Clip(code), gs, author)
    print(
        "seconds",
        round(time.monotonic() - start, 2),
        "fallbacks",
        gs.fast.fallbacks,
        "retries",
        gs.fast.dense_retries,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("codes", nargs="*")
    p.add_argument("--receive", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if args.receive:
        receive(OUT, LABELS)
    else:
        main(args.codes)
