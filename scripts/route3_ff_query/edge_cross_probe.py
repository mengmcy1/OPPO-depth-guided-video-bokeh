"""Compare one-depth, endpoint snapping, and two-surface predictions.

Optical targets, contour masks and labels are read only after rendering.
The camera fraction is the same for every method. The true-step mask is
never fed to the two nets. The false-step scenes have no real near surface.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.aperture_renderer import srgb_to_linear
from src.ff_aperture_motion import patch
from src.ff_cross_step import along_edge
from src.ff_depth_step import StepHead, StepVerifier
from src.ff_optical_gs import Layers
from src.ff_quadrature import pupil
from src.ff_query_inference import colors, restore
from src.ff_sparse_pupil import compose
from src.ff_step_layers import integrate, propose
from src.ff_video_io import dump

from .edge_cross_cards import FRONT
from .stats import db, paired, read

UNIT = 20.0
ARMS = ("base", "nominal", "snap", "binary", "split", "review", "tent", "cover", "shared")


def models(path, device="cuda"):
    if device == "cuda":
        return (
            restore(StepHead(), path / "oriented/head.pt"),
            restore(StepVerifier(), path / "verify/head.pt"),
        )
    out = []
    for net, k in [(StepHead(), "oriented"), (StepVerifier(), "verify")]:
        net.load_state_dict(torch.load(path / k / "head.pt", map_location="cpu", weights_only=True))
        out.append(net.eval().to(device))
    return tuple(out)


def scene(x, height, unit):
    gs = x.new_zeros(1, 12, *height.shape[2:])
    gs[:, 5::6] = -1.0
    d = torch.cat([torch.ones_like(height), 1 + height / unit], 1)
    return Layers(
        torch.zeros_like(x), srgb_to_linear(x), torch.zeros_like(height), d, gs, torch.zeros_like(d)
    )


def render_all(raw, guide, separation, nets, disk):
    device = disk.device
    x = torch.as_tensor(raw, device=device).permute(2, 0, 1)[None].float() / 255.0
    z = torch.as_tensor(guide, device=device, dtype=torch.float32)[None, None]
    y = torch.zeros_like(z, dtype=torch.bool)

    def predict(cross):
        return propose(x, z, y, UNIT, nets[0], verifier=nets[1], crossing=cross)

    current, alt = predict(False), predict(True)
    pin = scene(x, z, UNIT)
    basic = patch(current, z, current.learned, disk, maximum=UNIT) if current is not None else None
    modified = {}
    snapped = None
    if alt is not None:
        bridge = along_edge(alt)
        snapped = scene(x, torch.where(alt.mattes["hard"] > 0.5, alt.near, alt.far), UNIT)
        for k in ("hard", "net"):
            from dataclasses import replace

            p = replace(alt, mattes=dict(alt.mattes, net=alt.mattes[k]))
            modified[k] = patch(p, z, torch.ones_like(z), disk, maximum=UNIT)
    pin_diff = dict.fromkeys(ARMS, 0)
    results = []
    for r, f in [(0.0, FRONT[0])] + [(UNIT, a) for a in FRONT]:
        amount = (f - FRONT[0]) * separation / UNIT
        lens = disk[:1] if r == 0 else disk
        base = integrate(pin, r, amount, lens).permute(1, 2, 0)
        frames = {k: base for k in ARMS}

        def combine(block, radiance, factor=None):
            alpha = block.active if factor is None else block.active * factor[0, 0][block.roi]
            val = base.clone()
            val[block.roi] = torch.lerp(base[block.roi], radiance, alpha[..., None])
            return val

        if basic is not None:
            frames["nominal"] = combine(basic, basic.paint(lens, r, 1 - amount))
        if alt is not None:
            sample = integrate(snapped, r, amount, lens).permute(1, 2, 0)
            frames["snap"] = torch.lerp(base, sample, alt.support[0, 0, :, :, None])
            hard = modified["hard"]
            frames["binary"] = combine(hard, hard.paint(lens, r, 1 - amount))
            b = modified["net"]
            im = compose(b.bank, dict(gs=b.plate), lens, r, 1 - amount + b.gauge, compare=True, chunk=8)
            frames["split"] = combine(b, im["gs"])
            frames["review"] = combine(b, im["gs"], alt.learned)
            frames["shared"] = combine(b, im["gs"], bridge)
            frames["tent"] = combine(b, im["linear"])
            frames["cover"] = combine(b, im["cover"])
        images = {k: colors(v) for k, v in frames.items()}
        if r == 0:
            for k, result in images.items():
                err = int(cv2.absdiff(result, raw).max())
                pin_diff[k] = err
                if err > 1 and k in ("base", "nominal", "snap", "binary", "split", "review"):
                    raise ValueError(("Central image changed", k, err))
        else:
            results.append(images)
    area = 0 if alt is None else int((alt.support > 0.01).sum())
    confirmed = 0 if alt is None else int((alt.support * alt.learned > 0.01).sum())
    return results, dict(pixels=area, accepted=confirmed, pin=pin_diff)


def compare(output, targets, valid, edge):
    changes = {}
    errors = {}
    for k in ARMS:
        images = np.stack([d[k] for d in output])
        changes[k] = int(
            np.count_nonzero(cv2.absdiff(images, np.stack([d["base"] for d in output]))[:, valid])
        )
        if not len(targets):
            continue
        err = np.square((images.astype("d") - targets) / 255.0).mean(-1)
        errors[k] = {}
        for label, mask in [("full", valid), ("edge", edge)]:
            errors[k][label] = [int(mask.sum()), err[:, mask].sum(axis=1).tolist()]
    return dict(changed=changes, errors=errors)


def measure(rows):
    table = {}
    for name in ("steps", "clean", "shift", "soft", "rail", "false", "ramp", "texture"):
        items = [
            r
            for r in rows
            if r["kind"] == name or (name == "steps" and r["kind"] in ("clean", "shift", "soft", "rail"))
        ]
        values = {}
        for arm in ARMS:
            entry = dict(
                changed=sum(int(r["changed"][arm] > 0) for r in items), pin=max(r["pin"][arm] for r in items)
            )
            if items[0]["errors"]:
                for k in ("edge", "full"):

                    def samples(tag):
                        z = [r["errors"][tag][k] for r in items]
                        n = np.array([v[0] for v in z])
                        err = np.array([v[1] for v in z])
                        return n, err

                    n, e = samples(arm)
                    _, x = samples("base")
                    if n.sum() == 0:
                        continue
                    entry[k] = dict(
                        db=float(db(3 * n.sum(), e.sum())),
                        per_fraction=[float(db(n.sum(), u.sum())) for u in e.T],
                        vs_base=paired(
                            10 * np.log10(np.maximum(x.sum(1), 1e-12) / np.maximum(e.sum(1), 1e-12)),
                            np.zeros(len(x)),
                            bootstrap=True,
                        ),
                    )
            values[arm] = entry
        table[name] = dict(
            cards=len(items),
            proposed=sum(int(x["pixels"] > 0) for x in items),
            accepted=sum(int(x["accepted"] > 0) for x in items),
            scores=values,
        )
    return table


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    nets = models(args.models)
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    subset = read(args.out / "cards/plan.json")["rows"]
    dest = args.out / args.name
    dest.mkdir(parents=True, exist_ok=True)
    result = []
    t = time.monotonic()
    for row in subset:
        i = row["i"]
        report = dest / f"{i:02}.json"
        if report.exists():
            result.append(read(report))
            continue
        with np.load(args.out / f"cards/{i:02}.npz") as info:
            output, meta = render_all(info["rgb"], info["guide"], float(info["sep"]), nets, disk)
            metrics = compare(output, info["target"], info["valid"], info["edge"])
        values = dict(i=i, kind=row["kind"], **meta, **metrics)
        png = dest / f"{i:02}.npz"
        if png.exists():
            with np.load(png) as f:
                for arm in ARMS:
                    np.testing.assert_array_equal(f[arm], np.stack([z[arm] for z in output]))
        else:
            with png.open("xb") as f:
                np.savez_compressed(f, **{k: np.stack([z[k] for z in output]) for k in ARMS})
        dump(report, values)
        result.append(values)
        if i % 8 == 0:
            print(i, row["kind"], meta, round(time.monotonic() - t, 1), flush=True)
    scoreboard = measure(result)
    for k, r in scoreboard.items():
        print(
            k,
            r["accepted"],
            {s: round(a["edge"]["db"], 3) if "edge" in a else a["changed"] for s, a in r["scores"].items()},
        )
    summary = dest / "summary.json"
    if summary.exists():
        assert read(summary) == scoreboard
    else:
        dump(summary, scoreboard)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--name", default="shared")
    run(cli.parse_args())
