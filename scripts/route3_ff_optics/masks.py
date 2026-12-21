"""Frozen SAM 2.1 at a depth-derived click. No scene or optical labels for prompts."""

import argparse
import sys
import time

import cv2
import numpy as np
import torch

from route3_ff_optics.data import DATA, OUT, ROOT, image, split, vda, windows

from src.ff_video_priors import click


def load_model():
    bundle = ROOT.parent / "ext-sam2-20261216"
    sys.path.extend((str(bundle / "sam2"), str(bundle / "deps")))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    net = build_sam2(
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        str(bundle / "sam2.1_hiera_large.pt"),
        device="cuda",
        apply_postprocessing=False,
    )
    return SAM2ImagePredictor(net)


@torch.inference_mode()
def run(endpoints=False):
    model = load_model()
    start = time.monotonic()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        selection = split()[1] if endpoints else [s for group in split() for s in group]
        jobs = [(s, k, f, t) for s in selection for k, f, t, _ in windows(s) if (t != 30) == endpoints]
        for i, (name, key, frames, target) in enumerate(jobs):
            path = OUT / "sam" / (key + ".npz")
            if path.exists():
                continue
            point = np.array([click(vda(key, frames)[frames.index(target)])], "f")
            model.set_image(image(DATA / "units/training" / name, target))
            masks, score, _ = model.predict(
                point_coords=point, point_labels=np.ones(1, "i"), multimask_output=True
            )
            choice = int(np.argmax(score))
            mask = masks[choice] > 0
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                np.savez_compressed(out, mask=mask, point=point, score=score)
            if i % 20 == 0 or i + 1 == len(jobs):
                print(
                    i + 1,
                    name,
                    point.tolist(),
                    float(mask.mean()),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--endpoints", action="store_true")
    run(p.parse_args().endpoints)
