"""Validate calibration, focus separation and sample stability on generated labels."""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_video_io import dump

from .order_scene import RES, SEED, Stage, byte, library, samples
from .stats import read


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    lib = library(args.assets)
    records = []
    for row in read(args.out / "plan.json")[:4]:
        stage = Stage(row, args.assets, lib)
        code = row["code"]
        source = args.out / "dev" / code
        for j in (4, 12, 20):
            x, _ = stage.sensor(j)
            inp = cv2.imread(str(source / "input" / f"{j + 1:05}.png"))[:, :, ::-1]
            np.testing.assert_array_equal(byte(x), inp)
            test = x.new_zeros((24, 3))
            test[:, 2] = (torch.arange(24, device=x.device) + 0.5) / 24 - 0.5
            test[:, :2] = samples(24)[:, :2]
            closed, weights = stage.render(j, test, radius=0)
            for k, img in closed.items():
                np.testing.assert_allclose(img.cpu().numpy(), x.cpu().numpy(), atol=2e-6)
                if weights[k][-1].abs().max() > 1e-6:
                    raise ValueError("Unexpected visibility change")
            compare, _ = stage.render(j, samples(512, seed=SEED + 1).cuda())
            with np.load(source / f"truth/{j + 1:02}.npz") as data:
                for k, img in compare.items():
                    diag = cv2.resize(byte(img), RES, interpolation=cv2.INTER_AREA)
                    err = (((diag.astype("f") - data[k]) / 255) ** 2).mean(2)
                    area = (data["pin"][..., 1:3].max(2) > 0).astype("f")
                    roi = cv2.dilate(area, np.ones((23, 23), "uint8"))
                    mse = float(err.mean())
                    db = lambda m: float(-10 * math.log10(max(1e-12, m)))
                    records.append(
                        dict(
                            code=code,
                            j=j + 1,
                            lens=k,
                            full=db(mse),
                            pole=db(float((err * roi).sum() / roi.sum())),
                        )
                    )
    summary = {
        k: dict(median=float(np.median([r[k] for r in records])), minimum=min(r[k] for r in records))
        for k in ("full", "pole")
    }
    dump(args.out / "stability.json", dict(summary=summary, clips=records))
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "assets"):
        cli.add_argument("--" + k, type=Path, required=True)
    run(cli.parse_args())
