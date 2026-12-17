"""Paired R1 training. Change only the initial z2/z of the training renderer.

The random sequence, foreground identities, crops, inputs, targets, optimizer,
head, step count and EMA are shared with the R3 training run. Generate new
training observations directly in memory, without another cache of crops.
"""

import argparse
import json
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.camera import HOME
from route3_ff_motion.data import (
    DATA,
    RUN,
    TILES,
    WIDTH,
    model,
    records,
    render,
    streams,
)
from route3_ff_motion.render import restore
from route3_ff_motion.scene import manifest
from route3_ff_motion.train import fit
from src.ff_defocus import DefocusHead, guarded, pack
from src.ff_occluder import keep_optical
from src.ff_small_splat import SmallSplat

DEST = HOME / "matched"
SIZE = TILES * TILES


def regenerated(split, log):
    fg, bg = manifest()
    assert len(fg[split]) == (717 if split == "train" else 91)
    old = records(split)
    masks = model()
    splat = SmallSplat(RUN / "kernel")
    count = 0
    start = time.monotonic()

    def output(items):
        nonlocal count
        n = len(items)
        items = items + [items[-1]] * (SIZE - n)
        data = render(items, masks, splat)
        for k, w in data.items():
            data[k] = w[:n].astype("float16") if w.dtype != np.uint8 else w[:n]
        original = next(old)
        # In particular, don't let coverage, tracking or crop selection change.
        for k in ("raw", "ref", "distance", "free", "pole", "alpha", "radius"):
            np.testing.assert_array_equal(data[k], original[k])
        data["model"] = original["model"]
        count += n
        if count % 320 == 0 or count == 16:
            print(split, count, round(time.monotonic() - start, 2), flush=True)
        return data

    pending = []
    for items in streams(fg[split], bg[split], split, depth_ratio=1.0):
        pending.extend(items)
        if len(pending) == SIZE:
            yield output(pending)
            pending = []
    if pending:
        yield output(pending)
    assert next(old, None) is None and count == 4 * len(fg[split])
    log.update(
        count=count, ratio=1.0, seconds=time.monotonic() - start, calls=splat.calls, fallbacks=splat.fallbacks
    )


def build():
    log = {}
    values = torch.empty(
        (4 * 717, 20, WIDTH, WIDTH), device="cuda", dtype=torch.float16, memory_format=torch.channels_last
    )
    at = 0
    for data in regenerated("train", log):
        x = pack(data, "cuda")
        target = torch.as_tensor(data["ref"], device="cuda").permute(0, 3, 1, 2).float() / 255
        values[at : at + len(x)].copy_(torch.cat((target, x), 1))
        at += len(x)
    assert at == len(values)
    put(DEST / "inputs.json", log)
    return values


@torch.inference_mode()
def holdout():
    earlier = restore(DefocusHead("weights"), DATA / "weights/net.pt")
    matched = restore(DefocusHead("weights"), DEST / "net.pt")
    log = {}
    all_rows = []
    for data in regenerated("dev", log):
        x = pack(data, "cuda")
        ref = torch.as_tensor(data["ref"], device="cuda").permute(0, 3, 1, 2).float() / 255
        d = x[:, 12:13]
        base = x[:, 3:6]
        old = earlier(x)
        new = matched(x)
        low = guarded(x, old, variant="low")
        revised = guarded(x, new, variant="low")
        arms = {
            "base": base,
            "old": old,
            "new": new,
            "old_guard": low,
            "new_guard": revised,
            "optical": keep_optical(low, base, x[:, 13:14], d),
        }
        abs_error = torch.stack([(img - ref).square().mean(1) for img in arms.values()], 1)
        pole = torch.as_tensor(data["pole"], device="cuda").float()[:, None]
        occ = torch.nn.functional.max_pool2d(pole, 17, 1, 8) > 0
        rim = d.abs() <= 4
        areas = {"all": torch.ones_like(rim), "rim": rim, "blocked": occ & rim, "other": (~occ) & rim}
        values = {}
        for k, w in areas.items():
            w = w[:, :, 12:-12, 12:-12]
            values[k] = (
                torch.cat((w.sum((2, 3)), (abs_error[:, :, 12:-12, 12:-12] * w).sum((2, 3))), 1).cpu().numpy()
            )
        all_rows.extend([{k: v[i].tolist() for k, v in values.items()} for i in range(len(x))])
    summary = {}
    for key in areas:
        mass, *sse = np.sum([r[key] for r in all_rows], axis=0)
        summary[key] = {
            "n": int(mass),
            "scores": dict(zip(arms, (10 * np.log10(mass / np.asarray(sse))).tolist(), strict=True)),
        }
    assert len(all_rows) == 364
    put(DEST / "dev-detail.json", all_rows)
    put(DEST / "dev.json", {"conditions": list(arms), "log": log, "summary": summary})
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "dev"])
    opt = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if opt.mode == "fit":
        if (DEST / "net.pt").exists():
            raise FileExistsError(DEST)
        fit("weights", DEST, build)
    else:
        if (DEST / "dev.json").exists():
            raise FileExistsError(DEST)
        holdout()
