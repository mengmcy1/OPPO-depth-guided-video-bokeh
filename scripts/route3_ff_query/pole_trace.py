"""Trace near occluders before and after the background-step correction.

Use only images, frozen controls and learned states. Audit crops must match
the previously published RGB8 comparison. No labels or crop coordinates are
used in reconstruction.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_motion_cover import line_support
from src.ff_occluder_query import separate_motion
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_step_inference import StepRenderer
from src.ff_step_layers import integrate
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import prepare, read_heads
from .motion_replay import Models
from .motion_variants import PRIORS, store_arrays
from .stats import read
from .step_real import byte, inputs, original, quantize


def encode(x):
    return ((x.float().squeeze().clamp(-64.0, 63.99) * 256).round()).short().cpu().numpy()


@torch.no_grad()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    models, raft = Models(), load_raft()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    code = args.clip
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(2) as writer:
        for p in args.priors:
            raw, c = inputs(args, code, p)
            out = args.out / code / p
            if (out / "summary.json").exists():
                continue
            corr = StepRenderer(args.heads, disk, c.radius, c.radius, 1.5 * c.radius)
            jobs = []
            stats = []
            for j, ids, flow in bidirectional_pairs(raw, *raft):
                sensor, alignment = prepare(raw, c, j, flow)
                m = head(sensor)
                line = line_support(m.opacity[0, 0].cpu().numpy(), c.masks[j])
                separate = separate_motion(line, *alignment)
                state = original(raw, c, j, flow, models, head, pool)
                base = byte(integrate(state, c.radius, 0.0, disk))
                corr.observe(j, raw[j], c.guide[j], c.anchors[j], c.masks[j], state, flow)
                new = corr.render(base, c.radius, 1.0)
                extra = np.zeros(c.masks[j].shape, "uint8")
                if corr.current is not None:
                    extra[corr.current.roi] = (corr.current.active * 255).round().byte().cpu().numpy()
                block = state.blocker
                alpha = state.alpha[0, 0]
                occ = block[0][3] if block is not None else alpha * 0.0
                lead = (block[1] - 1.0) * c.radius if block is not None else alpha * 0.0
                net = quantize(m.opacity)
                layers = np.stack([c.masks[j], line > 0, separate > 0])
                payload = dict(
                    raw=raw[j],
                    base=base - raw[j],
                    delta=new - base,
                    mask=np.packbits(layers, axis=-1),
                    net=net,
                    proposal=encode(m.lead * c.scale),
                    alpha=quantize(state.alpha),
                    blocker=(occ * 255).round().byte().cpu().numpy(),
                    lead=encode(lead),
                    front=encode((state.d[0, 0] - 1) * c.radius),
                    rear=encode((state.d[0, 1] - 1) * c.radius),
                    step=extra,
                    guide=np.rint((c.guide[j] - float(c.anchors[j])) * c.radius * 256).astype("i2"),
                )
                idx = args.web / code / f"{p}-{j + 1:02}-patch-2.webp"
                if idx.is_file():
                    (y, x), _ = read(idx.parent / "index.json")[p]
                    old = cv2.imread(str(idx))[:, :, ::-1]
                    diff = abs(old.astype("i2") - new[y : y + 180, x : x + 260])
                    assert diff.max() <= 1 and diff.mean() < 0.001
                stat = dict(
                    j=j,
                    anchor=float(c.anchors[j]),
                    step=float(extra.mean() / 255),
                    changed=int((base != new).any(2).sum()),
                    raw=int((net >= 128).sum()),
                    line=int((line > 0).sum()),
                    separate=int((separate > 0).sum()),
                    has_blocker=block is not None,
                    blocker=int((occ > 0.5).sum()),
                )
                stats.append(stat)
                dest = out / f"{j:05}.npz"
                if not dest.exists():
                    if len(jobs) >= 3:
                        jobs.pop(0).result()
                    jobs.append(writer.submit(store_arrays, dest, payload))
                if j % 5 == 4:
                    print(code, p, j + 1, stat, round(time.monotonic() - start, 1), flush=True)
            for job in jobs:
                job.result()
            dump(
                out / "summary.json",
                dict(prior=p, clip=code, scale=c.scale, radius=c.radius, gate=bool(c.blocker), frames=stats),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "real", "guard", "heads", "archive", "source", "out", "web"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--clip", default="dog-agility")
    cli.add_argument("--priors", nargs="+", choices=PRIORS, default=PRIORS)
    run(cli.parse_args())
