"""Evaluate source use on unseen times and after a change of central prior."""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_optics.context import FRAMES
from route3_ff_optics.data import DATA, OUT, dump, split
from route3_ff_optics.evaluate import score
from route3_ff_optics.flow_cases import load_raft
from route3_ff_optics.hidden import subset
from route3_ff_optics.train import Data

from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_query_observations import view
from src.ff_query_surfaces import render

from .data import ablate, load_bank, load_base, load_trained
from .inputs import DEST, frames, raw_flow, save
from .priors import Prior
from .static import check, observation_diagnostics, overview


def targets(name, j):
    path = DATA / "units/training" / name / "labels"
    bits = []
    for k in [0, 1]:
        with np.load(path / f"f{j:03}-focus{k}-K16.npz") as z:
            bits.append((z["hidden"] & z["known"] & z["recoverable"]).any(axis=0))
    with np.load(path / f"f{j:03}-peeled-color.npz") as z:
        rgb = z["rgb_linear"].astype("f")
    return torch.as_tensor(rgb, device="cuda").permute(2, 0, 1)[None], torch.tensor(
        np.stack(bits), device="cuda"
    )


def positions(j):
    return [11, 21, 40, 60] if j == 1 else [1, 21, 40, 50]


@torch.inference_mode()
def prepare():
    flow, trans = load_raft()
    start = time.monotonic()
    for i, name in enumerate(split()[1]):
        q = np.load(DEST / "depth" / (name + ".npy"), mmap_mode="r")
        for j in (1, 60):
            sources = positions(j)
            key = f"{name}_f{j:03}"
            path = DEST / "other" / (key + ".npy")
            if path.exists():
                continue
            x = np.load(OUT / "batch" / key / "x.npy", mmap_mode="r")
            raw = x[:, :, :3].copy()
            sh = x[:, :, 3].astype("f")
            base = q[FRAMES.index(j)]
            a, b = np.percentile(base, [5, 95])
            low, high = np.percentile(sh, [5, 95])
            slope = (high - low) / max(b - a, 1.0)
            imgs = frames(name, sources)
            flowmap = raw_flow(flow, trans, raw, imgs).cpu().numpy()
            items = []
            for k, src, m in zip(sources, imgs, flowmap, strict=True):
                d = q[FRAMES.index(k)].astype("f")
                v = np.rint((d - a) * slope + low).clip(0, 255).astype("f") / 255
                items.append(view(raw, sh / 255, x[:, :, 4] > 128, src, v, m))
            save(path, np.stack(items))
        print(i + 1, name, time.monotonic() - start, flush=True)


@torch.inference_mode()
def run(args):
    options = spec(args.method)
    backbones = {}
    heads = {}
    for seed, base, head, _, _ in options.values():
        if (seed, base) not in backbones:
            backbones[seed, base] = load_base(seed, base)
        if head and head not in heads:
            heads[head] = load_trained(head)[0]
    folder = DEST / "static" / args.name
    folder.mkdir(parents=True)
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    start = time.monotonic()
    rows = []
    for i, name in enumerate(split()[1]):
        for j in (1, 60) if args.method == "ends" else [30]:
            key = name if j == 30 else f"{name}_f{j:03}"
            inst = Data(key)
            x, y, t, lens, _ = inst.crop()
            x = x[:, :5].contiguous()
            raw = load_bank(key, (0, 0, 512, 0), x, "long", folder="source" if j == 30 else "other")
            if args.method == "context":
                dp_source = load_bank(key, (0, 0, 512, 0), x, "long", folder="source-dp")
            gt, masks = targets(name, j)
            row = {"name": name, "frame": j, "meta": inst.meta, "results": {}}
            sensors = {"vda": x}
            netcache = {}
            for label, (seed, base, head, sensor, variant) in options.items():
                if sensor not in sensors:
                    sensors[sensor] = Prior(name, sensor=sensor).crop()[0][:, :5]
                z = sensors[sensor]
                if (seed, base, sensor) not in netcache:
                    netcache[seed, base, sensor] = backbones[seed, base](z)
                reg = netcache[seed, base, sensor]
                if head:
                    bank = dp_source if args.method == "context" and "sourceDP" in label else raw
                    reg = heads[head](reg, z, ablate(bank, variant, z)).merged()
                out = display(render(reg, lens, disk, base_mode=base, chunk=8))
                if not torch.isfinite(out).all():
                    raise ValueError(key)
                stats = score(out, t, y)
                stats.update(
                    observed=subset(out, t, masks),
                    zero=check(reg, {"base_mode": base}, lens, disk, z),
                    backing=observation_diagnostics(reg, y, gt),
                )
                row["results"][label] = stats
            rows.append(row)
        print(i + 1, name, time.monotonic() - start, flush=True)
    summary = overview(rows)
    for k, v in summary.items():
        print(k, " ".join(f"{p:.4f}" for p in v.values()))
    dump(
        folder / "scores.json", {"summary": summary, "args": vars(args), "variants": options, "rows": rows}
    )


def spec(variant):
    if variant == "ends":
        return {
            "base": (1217, "adaptive", None, "vda", None),
            "query": (1217, "adaptive", "coherent", "vda", None),
            "independent_push": (1217, "push", "push_joint", "vda", None),
            "base17": (17, "adaptive", None, "vda", None),
            "query17": (17, "adaptive", "coherent17", "vda", None),
            "independent_push17": (17, "push", "push17", "vda", None),
        }
    if variant == "context":
        return {
            f"{s}-{op}": (1217, "adaptive", "coherent" if op != "base" else None, s, None)
            for s in ["vda", "dp"]
            for op in ["base", "sourceVDA", "sourceDP"]
        }
    if variant == "central":
        return {
            f"{s}-{op}": (1217, "adaptive", "coherent" if op == "query" else None, s, None)
            for s in ["vda", "dp", "aligned", "mix", "detail"]
            for op in ["base", "query"]
        }
    raise ValueError(variant)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["prepare", "central", "ends", "context"])
    parser.add_argument("name", nargs="?", default="cross")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.method == "prepare":
        prepare()
    else:
        run(args)
