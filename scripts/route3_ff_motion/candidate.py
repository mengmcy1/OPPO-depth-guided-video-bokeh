"""Fixed real-frame comparisons of frozen learned heads and projected gradients."""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from route3_ff_atb_review import SIZES

from route3_ff_motion.cache import CODES, RUN, load, previous
from route3_ff_motion.data import DATA
from route3_ff_motion.new import COUNT, POINTS
from src.ff_defocus import CHANNELS, DefocusHead, pack


def models(names):
    nets = {}
    for name in names:
        net = DefocusHead(name)
        net.load_state_dict(torch.load(DATA / name / "net.pt", map_location="cpu", weights_only=True))
        nets[name] = net.eval().to("cuda", memory_format=torch.channels_last)
    return nets


@torch.inference_mode()
def infer(d, nets):
    x = pack({k: d[k][None] for k in CHANNELS}, "cuda")
    result = {}
    for key, net in nets.items():
        y = net(x)
        assert torch.isfinite(y).all()
        result[key] = (y[0].permute(1, 2, 0) * 255 + 0.5).byte().cpu().numpy()
    return result


def render(extra):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    folder = RUN / "heads"
    folder.mkdir(exist_ok=True)
    nets = models(["weights", "rgb"])
    t = time.monotonic()
    n = 0
    for priority in (True, False):
        for code in list(POINTS) if extra else CODES:
            shortlist = set() if extra else previous(code)
            (folder / code).mkdir(exist_ok=True)
            ids = [j for j in range(1, (COUNT if extra else SIZES[code]) + 1) if (j in shortlist) == priority]
            for j in ids:
                target = folder / code / f"{j:03}.npz"
                if target.exists():
                    continue
                d = load(code, j)
                y = infer(d, nets)
                temp = target.with_suffix(".part.npz")
                np.savez(temp, **y)
                temp.replace(target)
                n += 1
            if ids:
                print(code, n, time.monotonic() - t, flush=True)
    put(folder / ("new.json" if extra else "original.json"), {"frames": n, "seconds": time.monotonic() - t})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extra", action="store_true")
    render(p.parse_args().extra)
