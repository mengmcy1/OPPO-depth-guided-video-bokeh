"""Inference-only plane registration, attention and 3DGS controls on legacy RGBD.
No clean layer, reference image, foreground file or true transform is opened here.
"""

import argparse
import json
import time

import cv2
import numpy as np
import torch
from route3_ff_optics.data import dump

from src.ff_optical_gs import display
from src.ff_ordered_query import LayerQuery, render_stack, transmittance, witnesses
from src.ff_quadrature import pupil

from .inputs import save
from .planes import WORK, inputs, ranks, videos

PILOT = ("repro_004", "repro_006", "repro_003", "repro_000")


def register(t, n, pairs):
    """Two near and two wide, non-self sources. Accumulate adjacent translations."""
    if n < 5:
        raise ValueError(n)
    other = [j for j in range(n) if j != t]
    local = sorted(other, key=lambda j: abs(t - j))[:2]
    wide = [j for j in other if j not in local]
    indices = local + [wide[0], wide[-1]]
    assert len(set(indices)) == 4 and t not in indices
    motions = []
    for k in indices:
        section = pairs[min(k, t) : max(k, t)]
        v = section[:, :, :2].sum(0) * np.sign(k - t)
        quality = section[:, :, 2:].min(0) / (1 + 0.04 * (len(section) - 1))
        motions.append(np.concatenate([v, quality], 1))
    return indices, np.stack(motions)


def restore(key):
    if key == "analytic":
        # In uniform mode the zero output head removes all learned terms.
        # This keeps the deterministic multisource visibility initializer.
        net = LayerQuery().to("cuda", memory_format=torch.channels_last).eval()
        with torch.no_grad():
            for param in net.parameters():
                param.zero_()
        return net, {"project": "adaptive", "mode": "uniform", "params": 0}
    folder = WORK / "weights" / key
    cfg = json.loads((folder / "config.json").read_text())
    net = LayerQuery().to("cuda", memory_format=torch.channels_last).eval()
    net.load_state_dict(torch.load(folder / "ema.pt", map_location="cpu", weights_only=True))
    return net, cfg


def preview(weights, rgb, index, d, motion, j, specs, linear=False):
    ids, reg = register(j, len(index), motion)
    bank = witnesses(rgb[ids], index[ids], torch.as_tensor(reg, device=rgb.device, dtype=torch.float32))
    for tag in specs:
        model, variant = (tag.split(":") + [""])[:2]
        net, cfg = weights[model]
        mode = cfg["mode"]
        project = cfg["project"]
        if variant in ("none", "uniform", "no_color", "no_presence"):
            mode = variant
        if variant in ("pull", "push", "fixed", "tangent", "adaptive"):
            project = variant
        if variant == "shuffle":
            values = bank.clone()
            values[:, :, :3] = values[:, :, :3].roll(rgb.size(-1) // 2, -1)
        else:
            values = bank
        if variant == "unaligned":
            empty = torch.as_tensor(reg, device=rgb.device, dtype=torch.float32)
            empty[:, :, :2] = 0
            values = witnesses(rgb[ids], index[ids], empty)
        compact = cfg.get("linear", False) or linear or variant == "linear"
        pred = net(
            rgb[j], index[j], d[j], values, mode=mode, linear=compact, preserve=variant == "preserve"
        )
        yield tag, pred, project, compact, variant


def data(name):
    info = json.loads((WORK / "tracks" / (name + ".json")).read_text())
    image, q, f, k = inputs(name)
    index, planes = ranks(q)
    np.testing.assert_array_equal(info["planes"], planes)
    motion = np.asarray(info["translation"], "f")
    rgb = torch.from_numpy(image).to("cuda").permute(0, 3, 1, 2).contiguous().float() / 255
    ids = torch.from_numpy(index).cuda().long()
    d = torch.from_numpy(planes).cuda()
    return rgb, ids, d, motion, torch.from_numpy(f).cuda(), d.new_tensor(k)


def decode(scene, d, focus, strength, disk, project, linear, variant, chunk, amount):
    im = render_stack(
        scene,
        d,
        focus,
        strength,
        disk,
        method=project,
        scale=amount,
        chunk=chunk,
        fixed_disparity=variant == "constant",
        show_weights=False,
    )
    if linear:
        im = display(im)
    return im


@torch.inference_mode()
def render_case(name, weights, tasks, args):
    tic = time.monotonic()
    disk = pupil(args.samples, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    rgb, ids, d, movement, focus, k = data(name)
    out = {}
    diagnostics = {}
    torch.cuda.reset_peak_memory_stats()
    tt = list(range(len(ids))) if args.frames is None else args.frames
    if args.sample_only:
        tt = [12]
    for j in tt:
        for label, pred, proj, linear, v in preview(weights, rgb, ids, d, movement, j, tasks):
            raw = decode(pred, d[j], focus[j], k, disk, proj, linear, v, args.chunk, args.filter)
            if not torch.isfinite(raw).all():
                raise ValueError((name, label, j))
            out.setdefault(label, []).append(
                (raw.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
            )
            if label not in diagnostics or j == 12:
                mid = (transmittance(pred.alpha) * pred.alpha * pred.colors).sum(0)
                if linear:
                    mid = display(mid)
                err = (mid - rgb[j]).abs()
                zero = decode(
                    pred, d[j], focus[j], k.new_zeros(()), disk[:1], proj, linear, v, args.chunk, 0
                )
                mx = float(((zero * 255).round() - (rgb[j] * 255).round()).abs().max())
                if mx > 0:
                    raise ValueError(("pinhole", name, label, j, float(err.max()), mx))
                behind = ids[j][None] < torch.arange(len(pred.d), device=ids.device)[:, None, None]
                active = pred.read[:, 0][behind]
                diagnostics[label] = {
                    "zero_max": mx,
                    "decomposition_max": float(err.max()),
                    "j": int(j),
                    "read": float(active.mean()) if active.numel() else None,
                    "method": proj,
                    "linear": linear,
                }
    secs = time.monotonic() - tic
    result = {
        "clip": name,
        "width": 1024,
        "height": 576,
        "frames": tt,
        "strength": int(k),
        "arms": diagnostics,
        "samples": args.samples,
        "prefilter": args.filter,
        "seconds": secs,
        "peak_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    return {k: np.stack(v) for k, v in out.items()}, result


def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    weights = {k: restore(k) for k in {n.split(":")[0] for n in args.arms}}
    tic = time.monotonic()
    if args.part == "all":
        if args.sample_only or args.frames is not None:
            raise ValueError("All clips require all 25 frames")
        names = videos()
        folder = WORK / "renders"
    else:
        names = PILOT if not args.clips else args.clips
        folder = WORK / "pilot" / args.part
    for i, name in enumerate(names):
        dest = folder / name
        arms = []
        for tag in args.arms:
            path = dest / (tag.replace(":", "-") + ".npy")
            if not path.exists():
                arms.append(tag)
            else:
                m = json.loads(path.with_suffix(".json").read_text())
                if (m["samples"], m["prefilter"]) != (args.samples, args.filter):
                    raise ValueError((name, tag))
        if not arms:
            continue
        pred, meta = render_case(name, weights, arms, args)
        for label, frames in pred.items():
            path = dest / (label.replace(":", "-") + ".npy")
            save(path, frames)
            dump(path.with_suffix(".json"), meta)
        print(
            i + 1,
            name,
            arms,
            round(meta["seconds"], 2),
            round(meta["peak_gib"], 2),
            round(time.monotonic() - tic, 2),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part")
    p.add_argument("arms", nargs="+")
    p.add_argument("--sample-only", action="store_true")
    p.add_argument("--frames", nargs="+", type=int)
    p.add_argument("--clips", nargs="+")
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--filter", type=float, default=1.25)
    run(p.parse_args())
