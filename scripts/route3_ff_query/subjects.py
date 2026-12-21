"""First-frame subject discovery using a frozen DINOv2-S backbone.

The methods in this module do not open the DAVIS focus, masks or scene labels.
The optional evaluation code is in davis_score.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from src.ff_semantic_seed import rank
from src.ff_video_io import dump
from src.ff_video_models import image_encoder
from src.ff_video_priors import click, motion_seed
from src.ff_video_subjects import semantic_prompt


def semantic_point(rgb, q, net, compare=False, *, multiple=False):
    result, cue = semantic_prompt(rgb, q, net, multiple=multiple)
    if not compare:
        return result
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
