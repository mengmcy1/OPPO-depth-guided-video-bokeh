"""Frozen model ablations on the motion development clips. No reference access.

Use the same scene under any focus or aperture. In particular, a second
hypothesis from one frame never counts as a second independent time.
"""

import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_exposure_query import ExposureQuery, limit_update
from src.ff_quadrature import pupil
from src.ff_query_inference import decode, restore

from .data import local
from .more_inputs import codes
from .motion_replay import TIMES, Capture, Models, flow_path, images, observations

PRIORS = ("vda", "dpL")


def agreement(bank, logits, scale=0.05):
    """Average response of the best *other* time to each witness, in display RGB."""
    if bank.ndim != 5 or bank.size(1) != 8 or logits.size(1) != 9 or scale <= 0:
        raise ValueError("Expected two hypotheses for each of four times plus the reject logit")
    valid = logits[:, :8] > -1e3
    weights = torch.softmax(logits, dim=1)[:, :8]
    colors = bank[:, :, :3].float() / 255
    vote = torch.zeros_like(weights[:, :1])
    for i in range(4):
        others = [k for k in range(8) if k // 2 != i]
        for j in (2 * i, 2 * i + 1):
            difference = (colors[:, others] - colors[:, j : j + 1]).square().mean(2)
            s = valid[:, others] / (1 + difference / scale**2)
            vote += weights[:, j : j + 1] * s.amax(1, keepdim=True)
    return (vote / weights.sum(1, keepdim=True).clamp_min(1e-7)).clamp(0, 1)


def ablations(base, proposal, support):
    # The near blocker, if present, is identical for all arms.
    yield "off", base
    yield "on", proposal
    yield "appearance", replace(proposal, d=base.d, gs=base.gs)
    yield "geometry", replace(base, d=proposal.d, gs=proposal.gs)
    yield "fixed_front", replace(
        proposal,
        d=torch.cat((base.d[:, :1], proposal.d[:, 1:]), dim=1),
        gs=torch.cat((base.gs[:, :6], proposal.gs[:, 6:]), dim=1),
    )
    yield "fixed_shape", replace(proposal, gs=base.gs)
    yield "half", limit_update(base, proposal, torch.full_like(support, 0.5))
    yield "verify", limit_update(base, proposal, support)


class Readers:
    """The same set of independent readers can run on real and synthetic clips."""

    def __init__(self, model_dir, names, *, diagnostics=False):
        self.models = {}
        self.diagnostics = diagnostics
        for name in names:
            directory = model_dir / name
            config = json.loads((directory / "config.json").read_text())
            self.models[name] = (restore(ExposureQuery(), directory / "ema.pt"), config)

    def __call__(self, nets, base, x, bank):
        on, logits = nets.query(base, x, bank)
        yield "off", base
        yield "on", on
        if self.diagnostics:
            support = agreement(bank, logits)
            yield "verify", limit_update(base, on, support)
            # Little light reaches the backing in opaque regions. Keep the full
            # edit there and require more evidence at mixed/transparent pixels.
            amount = torch.lerp(support, torch.ones_like(support), base.alpha)
            yield "opacity_weighted", limit_update(base, on, amount)
            yield "fixed_coverage", nets.query(base, x, bank, mode="fixed_coverage")[0]
        for name, (net, cfg) in self.models.items():
            observations = local(x) if cfg.get("reader") == "local" else bank
            proposed, _ = net(base, x, observations, mode=cfg["mode"])
            yield name, proposed, cfg["project"]


def store_arrays(path, arrays):
    """Publish complete arrays atomically, without replacing earlier outputs."""
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp") as fp:
        np.savez_compressed(fp, **arrays)
        fp.flush()
        os.link(fp.name, path)


def store_frames(path, frames):
    """Lossless uint8 differences from the baseline keep the ablations compact."""
    store_arrays(path, {k: v if k == "off" else v - frames["off"] for k, v in frames.items()})


def read_frames(path):
    with np.load(path) as data:
        off = data["off"]
        return {"off": off, **{k: data[k] + off for k in data.files if k != "off"}}


def render_batch(arms, rgb, amount, disk, *, close, radius=6.4):
    frames = {}
    for name, scene, *override in arms:
        method = override[0] if override else "adaptive"
        if name in frames:
            raise ValueError(f"Duplicate arm {name}")
        if close:
            test = decode(scene, 0.0, disk[:1], method, True, radius=0.0)
            np.testing.assert_array_equal(test, rgb, err_msg=name)
        frames[name] = decode(scene, amount, disk, method, True, radius=radius)
    return frames


def frame_path(out, code, prior, j):
    return out / code / f"{prior}-{j + 1:02d}.npz"


@torch.inference_mode()
def experiment(data, flows, out, todo, variants=None, priors=PRIORS):
    nets = Models()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(1) as writer:
        last = None
        for i, key in enumerate(todo):
            root = data / "more" / key
            rgb = images(root, TIMES)
            for prior in priors:
                paths = [frame_path(out, key, prior, j) for j in TIMES]
                if all(path.exists() for path in paths):
                    continue
                scene = Capture(root, prior)
                for j, path in zip(TIMES, paths, strict=True):
                    if path.exists():
                        continue
                    flow = np.load(flow_path(flows, key, j), mmap_mode="r")
                    bank, _ = observations(rgb, scene.q, scene.masks, j, flow, pool)
                    base, x = nets.base(rgb[j], scene, j)
                    if variants is None:
                        proposal, logits = nets.query(base, x, bank)
                        arms = ablations(base, proposal, agreement(bank, logits))
                    else:
                        arms = variants(nets, base, x, bank)
                    frames = render_batch(arms, rgb[j], float(scene.amount[j]), disk, close=j == TIMES[0])
                    if last is not None:
                        last.result()
                    last = writer.submit(store_frames, path, frames)
            print(i + 1, key, round(time.monotonic() - start, 1), round(torch.cuda.max_memory_reserved() / 2**30, 2), flush=True)
        if last is not None:
            last.result()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--flows", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clips", nargs="+", choices=codes(), default=codes())
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--models", nargs="+")
    p.add_argument("--diagnostics", action="store_true")
    p.add_argument("--priors", nargs="+", choices=PRIORS, default=PRIORS)
    args = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    readers = None
    if args.models or args.diagnostics:
        readers = Readers(args.model_dir, args.models or [], diagnostics=args.diagnostics)
    experiment(args.data, args.flows, args.out, args.clips, readers, args.priors)
