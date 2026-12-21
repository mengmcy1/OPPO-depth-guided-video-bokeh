"""First-frame subject discovery using a frozen DINOv2-S backbone.

The methods in this module do not open the DAVIS focus, masks or scene labels.
The optional evaluation code is in davis_score.
"""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import cv2
import numpy as np
import torch
from route3_ff_optics.data import ROOT, dump

from src.ff_semantic_seed import object_cue, rank
from src.ff_video_priors import motion_seed

from .assets import add_source, require_file


def image_encoder(device, *, repo=None, checkpoint=None):
    add_source(repo or ROOT.parent / "dinov2-depthsplat-r13", "dinov2")
    weights = require_file(checkpoint or ROOT / "models/OVG-Net/dinov2_vits14_pretrain.pth")
    with patch.dict(os.environ, {"XFORMERS_DISABLED": "1"}):
        from dinov2.hub.backbones import dinov2_vits14

        net = dinov2_vits14(pretrained=False)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False).to(device)


def semantic_point(rgb, q, net, compare=False, *, multiple=False):
    if rgb.shape[:3] != q.shape or rgb.dtype != np.uint8:
        raise ValueError("RGB and predicted depth on the same grid are required")
    cue = object_cue(net, rgb[0])
    motion = None
    if len(rgb) >= 7:
        motion = motion_seed(rgb[:7, :, :, ::-1], q[:7], None, raw=True)
    result = rank(cue, q.shape[1:], q[0], motion, multiple=multiple)
    if not compare:
        return result
    from route3_ff_optics.masks import click

    old = click(q[0])
    init = old
    if len(q) >= 7:
        x, y = old
        init, _ = motion_seed(rgb[:7, :, :, ::-1], q[:7], np.full(7, q[0, y, x] / 255))
    return {
        "center": [q.shape[2] // 2, q.shape[1] // 2],
        "depth": old,
        "motion": init,
        "image": rank(cue, q.shape[1:]),
        "joint": result,
    }


def inputs(key, version):
    from .davis import RUN, SOURCE
    from .more_inputs import MORE

    if key.startswith("take-"):
        path = MORE / key
        rgb = [cv2.imread(str(path / "input" / f"{i:05}.png"))[:, :, ::-1] for i in range(1, 8)]
    else:
        path = RUN / "controls" / key
        rgb = [
            cv2.resize(
                cv2.imread(str(SOURCE / "eval" / key / "rgb" / f"{i:05}.jpg")),
                (1280, 720),
                interpolation=cv2.INTER_AREA,
            )[:, :, ::-1]
            for i in range(7)
        ]
    q = np.load(path / (version + ".npy"), mmap_mode="r")[:7]
    return np.stack(rgb), q


def generate(args):
    from .davis import RUN, names
    from .more_inputs import codes

    net = image_encoder(args.device)
    tic = time.monotonic()

    def run(k):
        output = RUN / "clicks" / args.prior / (k + ".json")
        if output.exists():
            return k
        x, q = inputs(k, args.prior)
        data = semantic_point(x, q, net, compare=True)
        dump(output, {"subject": data, "prior": args.prior, "clip": k})
        return k

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = args.cases or (names() if args.set == "davis" else codes())
        for j, k in enumerate(pool.map(run, jobs)):
            if j % 5 == 4:
                print(j + 1, k, round(time.monotonic() - tic, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("set", choices=["davis", "extra"])
    p.add_argument("prior", choices=["vda", "dp"])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--cases", nargs="+")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    generate(args)
