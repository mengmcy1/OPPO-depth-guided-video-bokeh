"""Known-answer tests for local foreground occlusion and appropriate rejection.

Use 160 reserved textures from the StepHead source pool exactly once in 80
pairings. Train/test distinction is for the small head only, not the system.
The reference is a focused foreground over a complete disk-filtered backdrop.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_motion.scene import disk_kernel

from src.ff_depth_step import StepHead, StepVerifier
from src.ff_motion import linear, srgb
from src.ff_optical_gs import Layers
from src.ff_quadrature import pupil
from src.ff_query_inference import colors, restore
from src.ff_step_layers import combine, footprint, integrate, propose
from src.ff_video_io import dump

from .stats import compare_sse, db, read

VARIANTS = ("original", "hard", "color", "net", "sensor", "gated")
SIDE = 144
GROUPS = ("clean", "shift", "soft", "rail", "texture", "ramp", "false")
ORDER = ["clean", "shift", "soft", "rail"] * 16 + ["texture", "ramp", "false", "false"] * 4


def generate(kind, n, texture, rng, *, return_far=False):
    # No access to the rock coordinates or real contours.
    y, x = np.indices((SIDE, SIDE), dtype="f")
    angle = rng.uniform(-np.pi, np.pi)
    u = (x - SIDE / 2) * np.cos(angle) + (y - SIDE / 2) * np.sin(angle)
    v = (y - SIDE / 2) * np.cos(angle) - (x - SIDE / 2) * np.sin(angle)
    length = u + 4 * np.sin(v * 0.106) + rng.uniform(-0.004, 0.004) * v * v
    if kind == "rail":
        length = rng.uniform(1.25, 3.5) - abs(length)
    near_alpha = np.clip(0.5 + length / (2.75 if kind == "soft" else 1.15), 0.0, 1.0).astype("f")
    fg, bg = [linear(z[:SIDE, :SIDE].astype("f") / 255) for z in texture]
    if n % 2:
        fg, bg = 0.36 + 0.62 * fg, 0.62 * bg
    else:
        fg, bg = 0.62 * fg, 0.36 + 0.62 * bg
    radius = [6.0, 9.0, 12.0, 15.0][(n // 2) % 4]
    a = near_alpha[..., None]
    raw = fg * a + bg * (1 - a)
    blur = cv2.filter2D(bg, -1, disk_kernel(radius))
    reference = fg * a + blur * (1 - a)
    alpha_step = (near_alpha >= 0.5).astype("f")
    offset = 0.0
    if kind in ("shift", "soft", "rail"):
        offset = rng.choice([-1, 1]) * rng.uniform(0.7, 2.4)
    predicted = cv2.warpAffine(
        alpha_step,
        np.float32([[1, 0, offset * np.cos(angle)], [0, 1, offset * np.sin(angle)]]),
        (SIDE, SIDE),
        borderMode=cv2.BORDER_REPLICATE,
    )
    predicted = cv2.GaussianBlur(predicted, (0, 0), rng.uniform(0.35, 1.35))
    if kind in ("texture", "ramp"):
        # The edge belongs to the texture only. In these negative controls
        # count changes; no reference PSNR is used for a continuous surface.
        predicted = np.full_like(predicted, 0.4) if kind == "texture" else np.clip(0.5 + u / 96, 0.0, 1.0)
        reference = None
    elif kind == "false":
        # An erroneous depth step on a genuinely single far surface.
        raw = bg
        reference = blur
    height = (predicted - 1) * radius
    rgb = (srgb(raw).clip(0, 1) * 255 + 0.5).astype(np.uint8)
    target = (srgb(reference).clip(0, 1) * 255 + 0.5).astype(np.uint8) if reference is not None else None
    valid = (x >= 22) & (x < SIDE - 22) & (y >= 22) & (y < SIDE - 22)
    common = (
        rgb,
        height.astype("f"),
        target,
        valid,
        valid & (abs(length) <= 4),
        near_alpha,
        float(offset),
        radius,
    )
    if not return_far:
        return common
    # Focused backdrop, finite disk integrated over the premultiplied foreground.
    kernel = disk_kernel(radius)
    front = cv2.filter2D(fg * a, -1, kernel)
    coverage = cv2.filter2D(near_alpha, -1, kernel)
    far = front + (1.0 - coverage[..., None]) * bg
    if kind == "false":
        far = bg
    return (*common, (srgb(far).clip(0, 1) * 255 + 0.5).astype("uint8"))


def render_all(im, h, model, points, verifier=None):
    x = torch.as_tensor(im, device="cuda").permute(2, 0, 1)[None].float() / 255
    z = torch.as_tensor(h, device="cuda")[None, None]
    unit = 20.0
    proposal = propose(x, z, torch.zeros_like(z, dtype=torch.bool), unit, model, verifier=verifier)
    params = x.new_zeros(1, 12, *x.shape[2:])
    params[:, 5::6] = -1.0
    from src.aperture_renderer import srgb_to_linear

    original = Layers(
        torch.zeros_like(x),
        srgb_to_linear(x),
        torch.zeros_like(z),
        torch.cat([torch.ones_like(z), 1 + z / unit], 1),
        params,
        torch.cat([z, z], 1) * 0.0,
    )
    base = integrate(original, unit, 0.0, points)

    def byte(v):
        return colors(v.permute(1, 2, 0))

    np.testing.assert_array_equal(byte(integrate(original, 0.0, 0.0, points[:1])), im)
    out = {"original": byte(base)}
    for method in VARIANTS[1:]:
        if proposal is None:
            out[method] = out["original"]
            continue
        scene = proposal.surfaces(method if method in ("hard", "color") else "net")
        sensor = method == "sensor"
        pin = footprint(scene, 0.0) if sensor else scene
        np.testing.assert_array_equal(byte(integrate(pin, 0.0, 0.0, points[:1])), im)
        rerender = integrate(footprint(scene, unit) if sensor else scene, unit, 0.0, points)
        gate = proposal.support * (proposal.learned if method == "gated" else 1.0)
        out[method] = byte(combine(base, rerender, gate))
    return out, proposal


def summarize(rows):
    result = {}
    for name in (*GROUPS, "true"):
        selected = [s for s in rows if s["kind"] == name or (name == "true" and s["kind"] in GROUPS[:4])]
        entry = dict(
            n=len(selected),
            mean_support=np.mean([s["support"] for s in selected]),
            mean_pair_support=np.mean([s["pair_support"] for s in selected]),
        )
        for k in VARIANTS:
            item = {"active": sum(s["scores"][k]["changed"] > 0 for s in selected)}
            if "edge" in selected[0]["scores"][k]:
                for area in ("edge", "full"):

                    def vals(arm):
                        return np.asarray([s["scores"][arm][area] for s in selected])

                    a = vals(k)
                    item[area] = db(*a.sum(0))
                    for baseline in ("original", "hard", "net"):
                        item[area + "_vs_" + baseline] = compare_sse(a, vals(baseline))
            entry[k] = item
        result[name] = entry
    return result


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rng = np.random.default_rng(70462)
    bank = np.load(args.data / "backgrounds.npy", "r")
    ids = read(args.data / "assets.json")["backgrounds"]
    assert len(ids) == len(set(ids)) == len(bank) == 1600
    chosen = rng.permutation(np.arange(1440, 1600)).reshape(-1, 2)
    model = restore(StepHead(), args.model)
    verifier = restore(StepVerifier(), args.verifier) if args.verifier else None
    points = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    rows = []
    counts = dict.fromkeys(GROUPS, 0)
    for pair, kind in zip(chosen, ORDER, strict=True):
        i = counts[kind]
        counts[kind] += 1
        rgb, z, gt, valid, band, alpha, shift, radius = generate(kind, i, bank[pair], rng)
        pictures, prop = render_all(rgb, z, model, points, verifier)
        scores = {}
        for k, im in pictures.items():
            item = dict(changed=int(np.count_nonzero(abs(im.astype("i2") - pictures["original"])[valid])))
            if gt is not None:
                err = np.square((im.astype("d") - gt) / 255).mean(-1)
                for label, mask in [("full", valid), ("edge", band)]:
                    item[label] = [int(mask.sum()), float(err[mask].sum())]
            scores[k] = item
        support = 0.0 if prop is None else float(prop.support[0, 0].cpu().numpy()[band].mean())
        gate = 0.0 if prop is None else float((prop.support * prop.learned)[0, 0].cpu().numpy()[band].mean())
        rows.append(
            dict(
                kind=kind,
                ids=pair.tolist(),
                shift=shift,
                radius=radius,
                support=support,
                pair_support=gate,
                scores=scores,
            )
        )
        if i < 2 and gt is not None:
            path = args.out / f"{kind}-{i}.png"
            path.parent.mkdir(exist_ok=True, parents=True)
            if path.exists():
                raise FileExistsError(path)
            if not cv2.imwrite(str(path), np.hstack([rgb, gt, *pictures.values()])[:, :, ::-1]):
                raise OSError(path)
    dump(args.out / "rows.json", rows)
    summary = summarize(rows)
    dump(args.out / "summary.json", summary)
    for key, r in summary.items():
        print(
            key, round(r["mean_support"], 3), [round(r[k].get("edge", -1), 3) for k in VARIANTS], flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verifier", type=Path)
    for key in ("data", "model", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
