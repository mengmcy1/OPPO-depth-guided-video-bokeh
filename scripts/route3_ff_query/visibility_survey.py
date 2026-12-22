"""Out-of-example activation audit on the additional real DAVIS clips.

Use only the first 25 RGB frames, existing RGB-derived controls and optional
Depth Pro 2 L inference. There is no optical target. Save the largest change
per sequence for independent review, not a collection of favorable examples.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_step_inference import StepRenderer
from src.ff_step_layers import integrate
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import read_heads
from .davis import EXAMPLES
from .edge_real import depth
from .motion_replay import Models
from .motion_variants import PRIORS, store_arrays
from .stats import read
from .step_real import byte, inputs, original


def review_region(delta):
    h, w = delta.shape
    mass = cv2.boxFilter(delta.astype("f"), -1, (128, 96), normalize=True, borderType=cv2.BORDER_CONSTANT)
    y, x = np.unravel_index(mass.argmax(), mass.shape)
    y0 = max(0, min(h - 180, int(y) - 90))
    x0 = max(0, min(w - 260, int(x) - 130))
    return float(mass[y, x]), (y0, x0), np.s_[y0 : y0 + 180, x0 : x0 + 260]


def frame_info(rgb, c, j, flow, nets, cover, pool, renderer, disk):
    state = original(rgb, c, j, flow, nets, cover, pool)
    renderer.observe(j, rgb[j], c.guide[j], c.anchors[j], c.masks[j], state, flow)
    block = renderer.current
    metrics = dict(changed=0, over8=0, mae=0.0, peak=0, energy=0.0, weight=0.0, score=0.0)
    if block is None:
        return metrics, None
    base = byte(integrate(state, c.radius, 0.0, disk))
    candidate = renderer.render(base, c.radius, 1.0)
    np.testing.assert_array_equal(candidate[c.masks[j]], base[c.masks[j]])
    # Difference on the native output grid, before any video encoding.
    change = abs(candidate.astype("i2") - base)
    y = change.max(2)
    score, pos, roi = review_region(change.mean(2))
    metrics.update(
        changed=int((y > 0).sum()),
        over8=int((y > 8).sum()),
        mae=float(change.mean()),
        peak=int(y.max()),
        score=score,
        energy=float((change.astype("d") ** 2).sum()),
        weight=float(block.active.sum()),
        pos=pos,
    )
    support = np.zeros_like(y, dtype="uint8")
    support[block.roi] = (block.active * 255).round().byte().cpu().numpy()
    sample = dict(
        rgb=rgb[j][roi].copy(),
        base=base[roi].copy(),
        candidate=candidate[roi].copy(),
        support=support[roi].copy(),
        delta=(4 * change[roi]).clip(0, 255).astype("uint8"),
    )
    return metrics, sample


@torch.no_grad()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    nodes = Models()
    cover = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    raft = load_raft()
    with ThreadPoolExecutor(4) as pool:
        for code in args.clips:
            folder = args.out / "audit" / code
            if (folder / "summary.json").exists():
                continue
            frames = None
            settings = {}
            for p in PRIORS:
                obs, ctrl = inputs(args, code, p)
                if frames is not None:
                    np.testing.assert_array_equal(obs, frames)
                frames = obs
                settings[p] = (
                    ctrl,
                    StepRenderer(args.heads, disk, ctrl.radius, ctrl.radius, ctrl.radius * 1.5),
                )
            results = {p: [] for p in PRIORS}
            peaks = {p: (0.0, None, None) for p in PRIORS}
            for j, ids, flow in bidirectional_pairs(frames, *raft):
                for p, (ctrl, renderer) in settings.items():
                    row, sample = frame_info(frames, ctrl, j, flow, nodes, cover, pool, renderer, disk)
                    results[p].append(row)
                    if row["score"] > peaks[p][0]:
                        peaks[p] = (row["score"], j, sample)
            summary = {}
            for p, rows in results.items():
                assert len(rows) == 25
                score, j, sample = peaks[p]
                path = folder / (p + ".npz")
                if sample is not None and not path.exists():
                    store_arrays(path, sample)
                summary[p] = dict(
                    peak_frame=None if j is None else j + 1,
                    peak_position=None if j is None else rows[j]["pos"],
                    score=score,
                    frames=sum(r["changed"] > 0 for r in rows),
                    strong=sum(r["over8"] >= 100 for r in rows),
                    over8=sum(r["over8"] for r in rows),
                    changed=sum(r["changed"] for r in rows),
                    energy=sum(r["energy"] for r in rows),
                    mae=np.mean([r["mae"] for r in rows]),
                )
            if not (folder / "frames.json").exists():
                dump(folder / "frames.json", results)
            dump(folder / "summary.json", summary)
            print(
                code,
                [(v["frames"], v["strong"], round(v["score"], 2)) for v in summary.values()],
                round(time.monotonic() - start, 2),
                flush=True,
            )


def select(args):
    codes = sorted(set(read(args.guard)) - set(EXAMPLES))
    if len(codes) != 46:
        raise ValueError("Unexpected DAVIS manifest")
    return codes


def summarize(args):
    codes = select(args)
    table = {k: read(args.out / "audit" / k / "summary.json") for k in codes}
    result = {}
    for p in PRIORS:
        rows = [v[p] for v in table.values()]
        result[p] = dict(
            clips=len(rows),
            active=sum(r["frames"] > 0 for r in rows),
            changed_frames=sum(r["frames"] for r in rows),
            strong_frames=sum(r["strong"] for r in rows),
            strong=sum(r["strong"] > 0 for r in rows),
            over8=sum(r["over8"] for r in rows),
            mae=np.mean([r["mae"] for r in rows]),
            top=sorted(codes, key=lambda k: -table[k][p]["score"])[:6],
        )
    dump(args.out / "audit.json", dict(summary=result, clips=table))
    print(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("guard", "data", "heads", "source", "out", "archive", "dp-root"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("action", choices=("depth", "run", "summary"))
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--stop", type=int, default=46)
    args = cli.parse_args()
    args.clips = select(args)[args.start : args.stop]
    args.real = args.out
    if args.action == "depth":
        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        depth(args)
    elif args.action == "run":
        run(args)
    else:
        summarize(args)
