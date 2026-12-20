"""A clean depth-prior swap, holding the point mask and optical controls fixed."""

import argparse
import time
from functools import partial

import cv2
import numpy as np
import torch
from route3_ff_optics.data import OUT, dump, split, vda
from route3_ff_optics.evaluate import audit, load_model, score
from route3_ff_optics.hidden import label, subset
from route3_ff_optics.train import Data, train

from src.ff_optical_gs import display, render_one
from src.ff_quadrature import pupil
from src.ff_video_priors import fuse

from .inputs import DEST
from .static import observation_diagnostics, overview


class Prior(Data):
    def __init__(self, name, observations="short", *, sensor):
        if observations != "short":
            raise ValueError("No temporal bank in a prior swap")
        super().__init__(name, observations)
        self.x = self.x[:, :, :5].copy()
        if sensor == "vda":
            return
        dp = np.load(DEST / "depthpro" / (name + ".npy"), mmap_mode="r")
        if sensor == "dp":
            q = dp[3]
        else:
            source = vda(name)
            np.testing.assert_array_equal(source[3], self.x[:, :, 3])
            q = fuse(source, dp, sensor)[3]
        self.x[:, :, 3] = q


def fit(sensor, seed):
    cfg = argparse.Namespace(
        arm="adaptive",
        dest=f"prior/{sensor}-{seed}/adaptive",
        steps=2650,
        size=128,
        samples=12,
        lr=0.00045,
        base="v2/ray",
        seed=seed,
        reg=1.0,
        observations="short",
        visibility=0.01,
        motion=False,
        bf16=False,
        sensor_prior=sensor,
    )
    train(cfg, dataset_class=partial(Prior, sensor=sensor), output_root=DEST)


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    suite = {}
    for key in args.arms:
        training, sensor = key.split(":")
        folder = OUT / "balanced" if training == "vda" else DEST / "prior" / f"{training}-{args.seed}"
        if training == "vda" and args.seed == 17:
            folder = OUT / "mild17"
        suite[key] = load_model(folder, "adaptive"), sensor
    dest = DEST / "static" / args.name
    dest.mkdir(parents=True)
    rows = []
    start = time.monotonic()
    for i, name in enumerate(split()[1]):
        gt, masks = label(name)
        values = {}
        for arm, (model, sensor) in suite.items():
            data = Prior(name, sensor=sensor)
            batch = data.crop()
            x, y, t, settings, b = batch
            scene = model(x)
            im = display(render_one(scene, settings, disk, "adaptive", chunk=8))
            a = scene.alpha[0, 0]
            d = a * scene.d[0, 0] + (1 - a) * scene.d[0, 1]
            zone = (y[3] > 0) & (y[1] > 0)
            dq = x[0, 3].float() / 255
            extra = {}
            for k, v in [("prior", dq), ("out", d)]:
                err = v * settings[0, 1] + b - y[1]
                extra[k + "_edge_coc_px"] = float(err[zone].abs().mean())
                extra[k + "_coc_px"] = float(err[y[1] > 0].abs().mean())
            diag = audit(scene, batch, "adaptive", disk)
            if diag["zero_byte_max"] != 0:
                raise ValueError((name, arm, "pinhole"))
            values[arm] = {
                **score(im, t, y),
                **extra,
                **diag,
                "observed": subset(im, t, masks),
                "backing": observation_diagnostics(scene, y, gt),
            }
        rows.append({"name": name, "meta": data.meta, "results": values})
        if (i + 1) % 5 == 0:
            print(i + 1, name, time.monotonic() - start, flush=True)
    summary = overview(rows)
    for k, v in summary.items():
        print(k, " ".join(f"{x:.4f}" for x in v.values()), flush=True)
    dump(
        dest / "scores.json",
        {"rows": rows, "summary": summary, "args": vars(args), "seconds": time.monotonic() - start},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--train", action="store_true")
    p.add_argument("--seed", type=int, default=1217)
    p.add_argument(
        "--arms", nargs="+", default=["vda:vda", "vda:dp", "vda:mix", "vda:aligned", "vda:detail"]
    )
    args = p.parse_args()
    if args.train:
        fit(args.name, args.seed)
    else:
        evaluate(args)
