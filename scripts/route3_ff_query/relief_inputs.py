"""Subject masks for the B scenes, standing in for a user who selects the whole actor.

The archived masks came from a depth-guided click and cover the wrong object, or
one part of the actor, in 17 of 30 held-out scenes. A single click also returns
parts (a tusk, a shoelace, one table leg). Prompt SAM 2.1 with the actor's box and
a few interior points. Where it still disagrees with the actor, mostly wire
frames, imitate tracking error on the label with the perturbation used for the
motion training crops. Labels define the selection only, never a depth or colour.
"""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_video_io import dump
from src.ff_video_models import ROOT as REPO
from src.ff_video_models import add_source, require_file


def predictor():
    bundle = Path(os.environ.get("SAM_BUNDLE", REPO.parent / "ext-sam2-20261216"))
    add_source(bundle / "sam2", "sam2", bundle / "deps")
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    weights = require_file(bundle / "sam2.1_hiera_large.pt")
    net = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", str(weights), device="cuda", apply_postprocessing=False)
    return SAM2ImagePredictor(net)


def prompts(actor, n=5):
    """The enclosing box and spread interior points of the chosen subject."""
    room = cv2.distanceTransform(np.pad(actor, 1).astype("uint8"), cv2.DIST_L2, 5)[1:-1, 1:-1]
    yy, xx = np.nonzero(actor)
    box = np.array([xx.min(), yy.min(), xx.max(), yy.max()], "f")
    points, reach = [], 0.22 * max(box[2] - box[0], box[3] - box[1], 16)
    grid_y, grid_x = np.mgrid[:512, :512]
    for _ in range(n):
        y0, x0 = np.unravel_index(room.argmax(), room.shape)
        if room[y0, x0] < 1:
            break
        points.append([x0, y0])
        room = np.where((grid_x - x0) ** 2 + (grid_y - y0) ** 2 < reach**2, 0, room)
    return np.array(points, "f"), box


def perturbed(actor, rng):
    """Same silhouette errors as the motion training crops: smoothing, threshold and shift."""
    k = int(rng.choice([1, 3, 5]))
    soft = cv2.blur(actor.astype("f"), (k, k)) > rng.uniform(0.3, 0.7)
    move = np.float32([[1, 0, rng.normal() * 0.6], [0, 1, rng.normal() * 0.6]])
    return cv2.warpAffine(soft.astype("f"), move, (512, 512)) > 0.5


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    sets = json.loads(args.split.read_text())
    names = sets["train"] + sets["validation"]
    net = predictor()
    masks, rows = np.zeros((len(names), 512, 512), bool), {}
    start = time.monotonic()
    for i, k in enumerate(names):
        root = args.batch / "batch" / k
        x = np.load(root / "x.npy", mmap_mode="r")
        actor = np.load(root / "labels.npy", mmap_mode="r")[:, :, 0] > 0.98
        points, box = prompts(actor)
        net.set_image(np.ascontiguousarray(x[:, :, :3]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            found, rank, _ = net.predict(points, np.ones(len(points)), box=box, multimask_output=True)
        old = np.asarray(x[:, :, 4]) > 128
        iou = lambda a: float((a & actor).sum() / max(1, (a | actor).sum()))  # noqa: E731
        # A user cannot pick the best of three candidates by its overlap with the label.
        m = found[int(np.argmax(rank))] > 0 if args.blind else max((f > 0 for f in found), key=iou)
        sam = iou(m)
        if sam < 0.85 and not args.raw:
            m = perturbed(actor, np.random.default_rng([1224, i]))
        masks[i] = m
        rows[k] = dict(sam=sam, simulated=sam < 0.85 and not args.raw, iou=iou(m), old=iou(old), area=float(m.mean()))
    np.save(args.out / "masks.npy", np.packbits(masks, axis=-1))
    dump(args.out / "masks.json", dict(names=names, rows=rows, seconds=time.monotonic() - start))
    for tag, part in (("train", sets["train"]), ("held out", sets["validation"])):
        a = np.array([[rows[k]["old"], rows[k]["iou"]] for k in part])
        print(tag, "median IoU old/new", np.median(a, 0).round(3), "IoU>=.5", (a >= 0.5).sum(0), "IoU>=.9", (a >= 0.9).sum(0), len(part), "simulated", sum(rows[k]["simulated"] for k in part))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("batch", "split", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--blind", action="store_true", help="take the candidate that SAM itself ranks first")
    p.add_argument("--raw", action="store_true", help="keep SAM's own mask where it misses thin parts")
    run(p.parse_args())
