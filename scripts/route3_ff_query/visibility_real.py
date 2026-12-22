"""Real fixed-crop mechanism test. One compact local bank, three lens settings.

The near/far shifts are fitted independently using only RGB and predicted
depth. A local motion proxy is checked on reciprocal observations. This is
not a full camera solution or a comparison to physical reference footage.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from src.aperture_renderer import srgb_to_linear
from src.ff_depth_step import StepHead
from src.ff_hidden_transport import (
    backward_inputs,
    carry,
    fill_from_history,
    hidden_rgb,
    translate,
    transport,
)
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs, raw_flow
from src.ff_query_inference import colors, restore
from src.ff_sparse_pupil import assemble, compose, directions
from src.ff_step_layers import propose
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import read_heads
from .motion_replay import Models
from .motion_variants import PRIORS, read_frames, store_arrays
from .stats import read
from .step_real import inputs, original, quantize, unpack_inputs

# Fixed field including a margin around the tracked rock. Image-space
# positions are for evaluating the phenomenon, never supplied as features.
TOP, RIGHT = 256, 384
ROI = np.s_[TOP:, :RIGHT]


@dataclass
class View:
    raw: torch.Tensor
    depth: torch.Tensor
    alpha: torch.Tensor
    plate: torch.Tensor
    near: torch.Tensor
    far: torch.Tensor
    contact: torch.Tensor
    extent: torch.Tensor
    clean: torch.Tensor
    front: torch.Tensor
    valid: torch.Tensor
    support: torch.Tensor
    wider: torch.Tensor
    anchor: float
    budget: dict

    def make(self, radius, unit, mode="sweep"):
        return assemble(
            self.near,
            self.far,
            self.alpha,
            self.raw,
            self.plate,
            self.depth,
            radius * 1.5,
            directions(unit),
            mode=mode,
            extent=self.extent,
            spawn=self.contact,
        )


def describe(prop, d, anchor, unit):
    def take(z):
        return z[..., TOP:, :RIGHT].contiguous().clone()

    x = prop.radius
    near = 1.0 + prop.near[0, 0] / x
    far = 1.0 + prop.far[0, 0] / x
    alpha = prop.mattes["net"][0, 0]
    depth = 1.0 + d[0, 0] / x
    distance = prop.distance[0, 0]
    # Never spawn hidden samples at the artificial end of a local fit.
    contact = distance <= 1.5 * prop.jump[0, 0] + 3
    extent = prop.envelope[0, 0] > 0
    full = assemble(
        near,
        far,
        alpha,
        prop.rgb[0],
        prop.plate[0],
        depth,
        x * 1.5,
        directions(unit),
        extent=extent,
        spawn=contact,
    )
    mask = (distance < 30) & extent
    f0 = mask & (alpha > 0.995) & (distance > 3.0) & ((depth - near).abs() < 0.07)
    f1 = mask & prop.far_seed[0, 0] & (alpha < 0.005)
    front = mask & (alpha > 0.995)
    budget = dict(
        pixels=near.numel(),
        added=full.allocated,
        hidden=full.opened,
        mixed=int(((full.alpha > 0) & (full.alpha < 1)).sum()),
        collar=int((full.first & (full.alpha == 0)).sum()),
    )
    assert budget["added"] == budget["hidden"] + budget["mixed"] + budget["collar"]
    return View(
        *map(
            take,
            [
                prop.rgb[0],
                depth,
                alpha,
                prop.plate[0],
                near,
                far,
                contact,
                extent,
                f1,
                f0,
                front,
                prop.support[0, 0],
                prop.footprint_support(1.5 * x)[0, 0],
            ],
        ),
        float(anchor),
        budget,
    )


def fit(src, dst, pair):
    """Robust surface translations and round-trip check, with no test targets."""
    f, b = pair
    good = (f + transport(b.permute(2, 0, 1), f).permute(1, 2, 0)).norm(dim=-1) < 1.5

    def layer(a, h, other):
        mask = good & a & (transport(other[None].float(), f)[0] > 0.95)
        n = int(mask.sum())
        if n < 64:
            return None, dict(n=n)
        xy = f[mask]
        shift = xy.median(0).values
        dev = (xy - shift).norm(dim=-1)
        med = float(dev.median())
        z = float(h[mask].median())
        out = dict(n=n, du=shift.tolist(), mad=med, depth=z)
        return ((shift, z) if med <= 2.0 else None), out

    near, a = layer(src.front, src.near, dst.front)
    far, b = layer(src.clean, src.depth, dst.clean)
    result = dict(near=a, far=b, valid=False)
    if not near or not far or near[1] - far[1] <= 0.1:
        return None, result
    ray, offset = translate(near[0], far[0], near[1], far[1])
    result.update(valid=True, separation=float((near[0] - far[0]).norm()))
    return (ray, offset, far[0]), result


def infer_colors(j, bank, views, indices, shifts, history, unit, r):
    """Use four source views plus the causal cache; no held-out image labels."""
    here = views[j]
    zeros = torch.zeros_like(here.alpha)
    hidden = bank.second & (bank.alpha >= 1.0) & here.valid
    prior = shifts.get(j - 1)
    if prior is None:
        history = None
    step = prior[2] if prior is not None else unit[0] * 0
    absolute_far = bank.far + here.anchor - 1.0
    history = carry(history, here.raw, absolute_far, here.clean, bank.second & here.extent, step)
    memory, w = fill_from_history(history, here.plate, bank.alpha)
    memory = torch.where(hidden[None], memory, here.plate)
    num, den = torch.zeros_like(here.raw), zeros.clone()
    rays, offsets, ref, ok = [], [], [], []
    for i in indices:
        if i not in shifts:
            continue
        ray, offset, t = shifts[i]
        other = views[i]
        visible = other.clean.float()
        reliable = transport(visible[None], t)[0] > 0.99
        d = transport(other.depth[None], t)[0] + other.anchor - 1.0
        use = hidden & reliable & ((absolute_far - d).abs() < 0.1)
        num += transport(other.raw, t) * use
        den += use
        rays.append(ray)
        offsets.append(offset)
        ref.append(other.raw.permute(1, 2, 0))
        ok.append(visible)
    direct = torch.where((den > 0)[None], num / den.clamp_min(1.0), here.plate)
    if rays:
        corrected, mass, report = backward_inputs(
            bank, torch.stack(rays), torch.stack(offsets), torch.stack(ref), torch.stack(ok)
        )
        # Apply the same foreground guard to the two updates.
        mass = mass * hidden
        estimate = hidden_rgb(bank, here.plate, corrected, mass)
    else:
        estimate, mass, report = here.plate, zeros, dict(valid=0, initial=None, updated=None)
    plates = dict(
        local=here.plate,
        gradient=estimate,
        memory=memory,
        direct=direct,
        direct_memory=torch.where((den > 0)[None], direct, memory),
        both=torch.where((mass > 0)[None], estimate, memory),
    )
    masks = dict(memory=(w > 0) & hidden, direct=den > 0, gradient=mass > 0, hidden=hidden)
    masks["additional"] = masks["memory"] & ~masks["direct"]
    counts = {name: int(x.sum()) for name, x in masks.items()}
    counts["opened"] = bank.opened
    counts["added"] = bank.allocated
    counts["rays"] = len(rays)
    return plates, history, masks, counts, report


def composite(view, base, outputs, large=False):
    rgb = torch.as_tensor(np.ascontiguousarray(base), device="cuda").float() / 255.0
    a = (view.wider if large else view.support)[..., None]
    src = srgb_to_linear(rgb)
    return {k: colors(torch.lerp(src, v, a)) for k, v in outputs.items()}


def png(im):
    return quantize(im.float()[None, None])


def inspect(idx, source, p, c, viewfolder, views, shifts, rows, history, args, unit, theta):
    j, ids = idx
    dest = args.out / p / f"{j:05}.npz"
    v = views[j]
    r = c.radius
    bank = v.make(r, unit)
    phase = read(viewfolder / "ready.json")
    focus = 1.0 - phase["focus"][j] + phase["sweep"][j]
    plates, history, masks, counts, check = infer_colors(j, bank, views, ids, shifts, history, unit, r)
    if dest.exists() and dest.with_suffix(".json").exists():
        return history, read(dest.with_suffix(".json"))
    record = dict(frame=j, budget=v.budget, fits=rows, used=counts, input_loss=check, focus=focus, radius=r)
    ref = read_frames(viewfolder / f"{j:05}.npz")
    base = ref["after"][ROI]
    with np.load(args.heads / "lenses" / p / "goat" / f"{j:05}.npz") as a:
        large = a["large"][ROI]
    raw = source[j][ROI]
    pin = compose(bank, plates, unit[:1], 0.0, focus, conditional=theta)
    record["pin"] = {k: int(np.abs(colors(im).astype("i2") - raw).max()) for k, im in pin.items()}
    # Weighted soft-z is a reference control with no central-ray constraint.
    assert all(e == 0 for k, e in record["pin"].items() if k != "softz"), record["pin"]
    data = {name: png(val) for name, val in masks.items()}
    data["valid"] = png(v.support)
    data["alpha"] = png(bank.alpha)
    data["allocation"] = png(bank.first & bank.second)
    data["depth"] = png((v.depth + 0.1) / 1.2)
    variants = compose(bank, plates, unit, r, 1.0, conditional=theta, chunk=4)
    for name in ("no_hidden", "dense"):
        other = v.make(r, unit, name)
        variants[name] = compose(other, {name: v.plate}, unit, r, 1.0, compare=False, chunk=4)[name]
    for name, value in composite(v, base, variants).items():
        data["view_" + name] = value - base
    for name, radius, f, background in (("large", r * 1.5, 1.0, large), ("pull", r, focus, ref["pull"][ROI])):
        selection = {tag: plates[tag] for tag in ("local", "direct_memory")}
        extra = compose(bank, selection, unit, radius, f, compare=False, chunk=4)
        for tag, value in composite(v, background, extra, large=name == "large").items():
            data[name + "_" + tag] = value - background
    if not dest.exists():
        store_arrays(dest, data)
    if not dest.with_suffix(".json").exists():
        dump(dest.with_suffix(".json"), record)
    return history, record


@torch.no_grad()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    head = restore(StepHead(), args.heads / "oriented/head.pt")
    unit = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    theta = unit.new_tensor(read(args.angle)["theta"])
    nets, raft = Models(), load_raft()
    cover = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    with ThreadPoolExecutor(4) as pool:
        for p in args.priors:
            folder = (args.witness if args.witness else args.out) / p
            if (folder / "ready.json").exists():
                continue
            rgb, c = inputs(args, "goat", p)
            views, fields, plan = [], [], []
            for j, ids, flow in bidirectional_pairs(rgb, *raft):
                state = original(rgb, c, j, flow, nets, cover, pool)
                assert state.blocker is None
                x, d, m = unpack_inputs(rgb, c, j)
                prop = propose(x, d, m | (state.alpha > 0.01), c.radius, head)
                if prop is None:
                    raise ValueError(f"Missing step in {p} frame {j}")
                v = describe(prop, d, c.anchors[j], unit)
                with np.load(args.heads / "real" / p / "goat" / f"{j:05}.npz") as saved:
                    np.testing.assert_array_equal(png(v.support), saved["area"][ROI])
                views.append(v)
                plan.append((j, ids))
                pairs = dict(zip(ids, flow, strict=True))
                if j > 0 and j - 1 not in pairs:
                    pairs[j - 1] = raw_flow(*raft, rgb[j], rgb[j - 1 : j]).cpu().numpy()[0]
                fields.append({k: a[:, TOP:, :RIGHT].copy() for k, a in pairs.items()})
                if (j + 1) % 5 == 0:
                    print("register", p, j + 1, round(time.monotonic() - start, 1), flush=True)
            folder.mkdir(parents=True, exist_ok=True)
            history = None
            all_rows = []
            for j, ids in plan:
                shifts, rows = {}, {}
                for k, ff in fields[j].items():
                    matrix, row = fit(views[j], views[k], torch.as_tensor(ff, device="cuda"))
                    if matrix is not None:
                        shifts[k] = matrix
                    rows[str(k)] = row
                if args.witness:
                    from .visibility_witness import witness

                    bank = views[j].make(c.radius, unit)
                    plates, history, masks, counts, _ = infer_colors(
                        j, bank, views, ids, shifts, history, unit, c.radius
                    )
                    assert counts == read(args.out / p / f"{j:05}.json")["used"]
                    dest = folder / f"{j:05}.json"
                    if not dest.exists():
                        dump(
                            dest, witness(rgb, j, ids, views, raft, fit, bank, plates, masks, unit, c.radius)
                        )
                    continue
                history, info = inspect(
                    (j, ids),
                    rgb,
                    p,
                    c,
                    args.real / p / "goat",
                    views,
                    shifts,
                    rows,
                    history,
                    args,
                    unit,
                    theta,
                )
                all_rows.append(info)
                print("shade", p, j + 1, info["used"], round(time.monotonic() - start, 1), flush=True)
            if args.witness:
                from .visibility_witness import summarize

                summarize(folder)
                continue
            dump(
                folder / "ready.json",
                dict(
                    prior=p,
                    roi=[TOP, 0, 576, RIGHT],
                    frames=len(all_rows),
                    samples=len(unit),
                    theta=theta.tolist(),
                    seconds=time.monotonic() - start,
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                ),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "source", "archive", "real", "guard", "heads", "angle", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--priors", nargs="+", choices=PRIORS, default=PRIORS)
    cli.add_argument("--witness", type=Path)
    run(cli.parse_args())
