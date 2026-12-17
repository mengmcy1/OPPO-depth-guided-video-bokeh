"""Attribution only. Use withheld colour and visibility labels after encoding."""

import argparse
import json
import time
from dataclasses import replace

import numpy as np
import torch

from route3_ff_optics.context import full_frame
from route3_ff_optics.data import DATA, OUT, dump, split
from route3_ff_optics.evaluate import counterfactual, load_model, score
from route3_ff_optics.train import Data
from src.aperture_renderer import srgb_to_linear
from src.ff_optical_gs import display, render_one, unpack
from src.ff_quadrature import pupil
from src.ff_shutter import feasible


def label(name):
    folder = DATA / "units/training" / name / "labels"
    side = []
    for f in range(2):
        # These labels refer to the original 16-ray f/1.4 image and the full
        # observation window. They define a subset of pixels, not ray pairs.
        with np.load(folder / f"f030-focus{f}-K16.npz") as z:
            ok = z["hidden"] & z["known"] & z["recoverable"]
            side.append(ok.any(axis=0))
    with np.load(folder / "f030-peeled-color.npz") as z:
        rgb = z["rgb_linear"].astype("f")
    return (
        torch.as_tensor(rgb, device="cuda").permute(2, 0, 1)[None],
        torch.as_tensor(np.stack(side), device="cuda"),
    )


def bg_edits(layers, x, y, gt):
    raw, _q, _dist, bank = unpack(x)
    linear = srgb_to_linear(raw)
    fg, z, b, _ = y.unbind()
    good = (fg > 0.98) & (z > 0) & (b > 0) & (b < z * 0.97)
    opaque = good[None, None]

    def edit(bg):
        chosen = torch.where(opaque, bg, layers.bg)
        rear, front = feasible(linear, chosen, layers.alpha)
        return replace(layers, fg=front, bg=rear)

    views = bank.reshape(-1, 5, *b.shape)
    # One RGB triplet per anchor, not a separate winner for each channel.
    candidates = torch.cat([layers.bg, srgb_to_linear(views[:, :3])], 0)
    residual = (display(candidates) - display(gt)).square().sum(1)
    residual[1:] = residual[1:].masked_fill(views[:, 4] <= 0, torch.inf)
    best = residual.argmin(0)
    picked = torch.gather(candidates, 0, best[None, None].expand(1, 3, -1, -1))
    counts = {
        "opaque": int(good.sum()),
        "prefer_neighbor": int(((best > 0) & good).sum()),
        "base_sse": float(residual[0][good].sum()),
        "pick_sse": float(residual.amin(0)[good].sum()),
    }
    yield "truth_bg", edit(gt), counts
    yield "closest", edit(picked), counts
    yield "copy_rgb", edit(linear), counts


def subset(rgb, target, masks):
    sse = (rgb[[0, 2]] - target[[0, 2]]).square().sum(1)
    return {"n": (3 * masks.sum((1, 2))).tolist(), "sse": (sse.double() * masks).sum((1, 2)).tolist()}


@torch.inference_mode()
def run(dest, arms, samples):
    nets = {a: load_model(OUT / a.split(":")[0], a.split(":")[1]) for a in arms}
    methods = {
        a: json.loads((OUT / a.split(":")[0] / a.split(":")[1] / "config.json").read_text())["method"]
        for a in arms
    }
    disk = pupil(samples, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    t0 = time.monotonic()
    rows = []
    dest.mkdir(parents=True)
    for i, name in enumerate(split()[1]):
        data = Data(name)
        x, y, target, settings, _ = data.crop()
        pred = {}
        for a, m in nets.items():
            _, _, ctrl, variant = (a.split(":") + ["", ""])[:4]
            inputs = full_frame(name, x, m.observations)
            if ctrl in ("hidden_push", "hidden_pull", "coplane", "thin_middle"):
                pred[a] = m(inputs)
                methods[a] = ctrl
            elif ctrl == "collapse":
                pred[a] = m(inputs).collapse()
            else:
                pred[a] = m(counterfactual(inputs, ctrl), evidence=variant or None)
        gt, mask = label(name)
        baseline = pred[arms[0]]
        if baseline.hidden is not None:
            raise ValueError("Oracle edits require a two-layer base")
        for key, layers, counts in bg_edits(
            baseline, full_frame(name, x, nets[arms[0]].observations), y, gt
        ):
            pred[key] = layers
        row = {"meta": data.meta, "counts": counts, "results": {}}
        for key, l in pred.items():
            rgb = display(render_one(l, settings, disk, method=methods.get(key, methods[arms[0]])))
            details = score(rgb, target, y)
            details["observed"] = subset(rgb, target, mask)
            details["pinhole_max"] = float((display(l.pinhole()) - x[:, :3] / 255.0).abs().max())
            if l.hidden is not None:
                center = l.hidden.center[:, 3:]
                mass = center.sum().clamp_min(1.0e-6)
                details["active_fraction"] = float((center > 0).float().mean())
                details["alpha"] = float(center.mean())
                details["weighted_gap_px"] = float(
                    ((l.hidden.depth - l.d[:, 1:]) * center).sum() * settings[0, 1] / mass
                )
                details["fg_overflow"] = float(torch.maximum(l.fg - l.alpha, -l.fg).clamp_min(0).amax())
            row["results"][key] = details
        dump(dest / "scores" / (name + ".json"), row)
        rows.append(row)
        print(i + 1, name, round(time.monotonic() - t0, 2), flush=True)
    dump(dest / "scores.json", {"samples": samples, "rows": rows, "sec": time.monotonic() - t0})


if __name__ == "__main__":
    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    p.add_argument("dest")
    p.add_argument("arms", nargs="+")
    p.add_argument("--samples", type=int, default=32)
    args = p.parse_args()
    run(OUT / args.dest, args.arms, args.samples)
