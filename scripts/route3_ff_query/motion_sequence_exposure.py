"""Independent exposure and coverage audit of all frames in each focus pull.

No RGB image or per-pixel weight is written to disk. Rendering reads no labels.
Report delivered PSNR and an exposure-weighted version of the existing RM.
For each time pair, the latter uses the mean mass of the two sensor frames.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_motion.scene import manifest

from src.ff_video_io import dump

from .more import COUNT, Reference, sample_points
from .more_inputs import codes
from .motion_consistency import with_change
from .motion_identity import visibility
from .motion_replay import TIMES
from .motion_sequence import unpack
from .motion_variants import PRIORS, frame_path
from .occlusion_motion import render_mask
from .stats import read


def sample(array, ids):
    return array.reshape(-1, 3)[ids].astype("f") / 255


def exposure(pictures, ref, current, past):
    """Return mass, spatial SSE, pair mass and temporal absolute error sum per arm."""
    weight = current.ravel()
    ids = np.flatnonzero(weight)
    w = weight[ids].astype("d")
    target = sample(ref, ids)
    if past:
        last_w, last_ref, last_pictures = past
        temporal = 0.5 * (weight + last_w.ravel())
        both = np.flatnonzero(temporal)
        union = temporal[both].astype("d")
        delta = sample(ref, both) - sample(last_ref, both)
    result = {}
    for arm, image in pictures.items():
        sse = w @ np.square(sample(image, ids) - target).mean(1)
        pair_mass = rm = 0.0
        if past:
            change = sample(image, both) - sample(last_pictures[arm], both)
            rm = union @ np.abs(change - delta).mean(1)
            pair_mass = union.sum()
        result[arm] = [w.sum(), sse, pair_mass, rm]
    return result


def coverage(estimate, reference):
    positive = estimate > 127
    truth = reference > 0.5
    shared = positive & truth
    return [int(positive.sum()), int(truth.sum()), int(shared.sum()),
            float(np.abs(estimate.astype("f") / 255 - reference).sum(dtype="d"))]


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    library = manifest(args.assets / "data/processed/route3-v2data-2026-11-20/A/manifest.json")
    plan = {r["code"]: r for r in read(args.plan)}
    points = sample_points(256)
    start = time.monotonic()
    for code in args.clips:
        out = args.out / f"{code}.json"
        if out.exists():
            continue
        source = args.data / "more" / code
        ref = Reference(plan[code], root=args.assets, library=library)
        labels = np.load(source / "target.npy", "r")
        atb = {p: np.load(source / f"ATB-cluster-{p}.npy", "r") for p in PRIORS}
        with np.load(args.data / "occlusion/motion" / code / "exposure.npz") as z:
            control = z["seen"]
        with np.load(args.root / "time-cover/alpha" / (code + ".npz")) as z:
            alpha = z["after"]
        check = read(args.root / "matched-scores" / (code + ".json"))["scores"]
        past, frames = {}, []
        for j in range(COUNT):
            _, weight, _ = render_mask(ref, j, points, check=(j not in TIMES))
            if j in TIMES:
                np.testing.assert_allclose(weight, control[TIMES.index(j)], rtol=2e-4, atol=2e-5)
            truth = visibility(ref, j)[0] if ref.row["kind"] == "front" else None
            row = {}
            for i, p in enumerate(PRIORS):
                pictures, layers = unpack(frame_path(args.root / "sequence", code, p, j))
                pictures["stable"] = with_change(args.root / "time-cover", code, p, j, pictures["motion_gs"])
                pictures["ATB"] = atb[p][j]
                score = exposure(pictures, labels[j], weight, past.get(p))
                past[p] = weight, labels[j], pictures
                if j in TIMES:
                    expected = check[p][str(j + 1)]
                    for k, reference in (("off", "off"), ("on", "on"), ("motion_gs", "recovered"),
                                         ("motion_2d", "motion_2d_after")):
                        np.testing.assert_allclose(score[k][:2], expected[reference]["weighted"][:2],
                                                   rtol=2e-4, atol=2e-5)
                row[p] = dict(scores=score)
                if truth is not None:
                    layers["stable"] = alpha[i, j]
                    row[p]["mattes"] = {k: coverage(x, truth) for k, x in layers.items()}
            frames.append(row)
        dump(out, {"code": code, "kind": ref.row["kind"], "frames": frames, "rays": len(points)})
        print(code, round(time.monotonic() - start, 2), round(torch.cuda.max_memory_reserved()/2**30, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "data", "assets", "plan", "out"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--clips", nargs="+", default=codes(), choices=codes())
    run(parser.parse_args())
