"""Check background leakage and gradient consistency on fixed predictions."""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from route3_ff_atb_review import SIZES

from route3_ff_motion.cache import CODES, RUN, load
from route3_ff_motion.candidate import models
from route3_ff_motion.data import DATA, records
from route3_ff_motion.new import COUNT, POINTS
from src.ff_defocus import CHANNELS, guarded, pack, projected


def pixels(v):
    return (v.permute(0, 2, 3, 1) * 255 + 0.5).byte().cpu().numpy()


@torch.inference_mode()
def run(extra, dev, tag):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    nets = models(["weights", "rgb"])

    def outputs(x):
        control = projected(x[:, :3], x[:, 3:6], x[:, 12:13])
        weight = nets["weights"](x)
        return {
            "projected": control,
            "weights": weight,
            "rgb": nets["rgb"](x),
            "gated": guarded(x, weight, control=control),
            "low": guarded(x, weight, control=control, variant="low"),
        }

    if dev:
        i = 0
        for label in ["gated", "low"]:
            (DATA / label).mkdir()
        for d in records("dev"):
            y = outputs(pack(d, "cuda"))
            for k in ("gated", "low"):
                for j, f in enumerate(pixels(y[k])):
                    np.save(DATA / k / f"{i + j:04d}.npy", f)
            i += len(d["raw"])
        assert i == 364
        print("dev", i, flush=True)
    folder = RUN / tag
    folder.mkdir(exist_ok=True)
    t = time.monotonic()
    for code in list(POINTS) if extra else CODES:
        (folder / code).mkdir(exist_ok=True)
        for j in range(1, (COUNT if extra else SIZES[code]) + 1):
            target = folder / code / f"{j:03d}.npz"
            if target.exists():
                continue
            d = load(code, j)
            x = pack({k: d[k][None] for k in CHANNELS}, "cuda")
            y = outputs(x)
            pred = {k: pixels(v)[0] for k, v in y.items()}
            if not extra:
                with np.load(RUN / "heads" / code / f"{j:03}.npz") as check:
                    for k in ("weights", "rgb"):
                        np.testing.assert_array_equal(check[k], pred[k])
            temp = target.with_suffix(".tmp.npz")
            np.savez(temp, **pred)
            temp.replace(target)
        print(code, time.monotonic() - t, flush=True)
    put(folder / ("new.json" if extra else "old.json"), {"seconds": time.monotonic() - t})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--tag", default="guard")
    opt = parser.parse_args()
    run(opt.extra, opt.dev, opt.tag)
