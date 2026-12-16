"""Compare known layer depths and actual predicted VDA with identical cameras and tracks."""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_alpha_data import RUN as ALPHA
from route3_ff_atb import put
from route3_ff_controlled import RADIUS
from route3_ff_expand import read
from route3_ff_video import from_cache

from route3_ff_motion.cache import RUN
from route3_ff_motion.movie_inputs import KEYS, MOVIE, N
from route3_ff_motion.render import Render

WEIGHTS = {"alpha": ALPHA / "fit/alpha.pt", **{k: RUN / f"shutter/{k}/net.pt" for k in ("rgb", "weights")}}
TYPES = ("base", "plain", "projected", "weights", "rgb", "gated", "low")


def run(mode, selection):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model = Render(RUN / "kernel", WEIGHTS, TYPES)
    start = time.monotonic()
    summaries = []
    for name in selection:
        root = MOVIE / name
        path = root / mode
        if (path / "audit-controls.json").exists():
            continue
        alternate = path / "controls"
        alternate.mkdir(parents=True, exist_ok=True)
        path.mkdir(exist_ok=True)
        info = read(root / "scene.json")
        with np.load(root / "track.npz") as data:
            guide = data["masks"]
        if mode == "vda":
            with np.load(root / "input/controls.npz") as data:
                qlist = data["q"].astype("f") / 255
                focus = data["focus"]
        for i, small, f in from_cache(root, N):
            final = path / f"{i:03d}.npz"
            side = alternate / f"{i:03d}.npy"
            if final.exists() and side.exists() and (i != 0 or (alternate / "zero.json").exists()):
                continue
            source = cv2.imread(str(root / f"input/{i + 1:05d}.png"))
            if mode == "given":
                # A single centre depth, no reference opacity or rear colours.
                with np.load(root / f"frames/{i:03d}.npz") as data:
                    ids = data["ids"]
                fd = 0.56
                q = fd + np.choose(ids, [-info["k"], 0.0, info["ro"]]).astype("f") / RADIUS
            else:
                fd = focus[i]
                q = qlist[i]
            result = model(source, small, f, guide[i], q, fd)
            plain = result.pop("plain")
            if final.exists():
                with np.load(final) as prev:
                    for k, v in result.items():
                        np.testing.assert_array_equal(v, prev[k])
            else:
                tmp = final.with_suffix(".part.npz")
                np.savez(tmp, **result)
                tmp.replace(final)
            if not side.exists():
                np.save(side, plain)
            if i == 0:
                zero = model(source, small, f, guide[i], q, fd, stop=float("inf"))
                err = {k: int(abs(v.astype("i") - source[:, :, ::-1]).max()) for k, v in zero.items()}
                if max(err.values()) > 1:
                    raise ValueError(("zero", err))
                put(alternate / "zero.json", err)
        record = {"name": name, "n": len(list(path.glob("???.npz"))), "zero": read(alternate / "zero.json")}
        assert record["n"] == N
        put(path / "audit-controls.json", record)
        summaries.append(record)
        print(mode, name, round(time.monotonic() - start, 2), flush=True)
    print("finish", len(summaries), model.fast.fallbacks, model.fast.calls, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["given", "vda"])
    p.add_argument("sequences", nargs="*")
    args = p.parse_args()
    run(args.mode, args.sequences or KEYS)
