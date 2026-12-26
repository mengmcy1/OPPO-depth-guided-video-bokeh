"""Real clips with truth at the rim of a moving subject: the subject is pasted a second time, shifted.

The scenery there is visible in the original, and the pasted layers are known. Shape, motion,
blur, scenery, flow and tracking errors are those of a real video, no truth for them is needed.
The picture in reach of the lens is scored with the same renderer, once with the known layers.

prepare  composite the clips and predict the current scenes from the composite, once
run      update them with every network and score
report   merge the clips
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

import src.ff_query_inference as inference
from src.aperture_renderer import srgb_to_linear
from src.ff_alpha import distance as signed_distance
from src.ff_disparity import RADIUS as STRENGTH
from src.ff_layer_motion import update_moving
from src.ff_optical_gs import Layers, display
from src.ff_quadrature import pupil
from src.ff_query_inference import RADIUS
from src.ff_relief_shape import render
from src.ff_shutter import feasible
from src.ff_update import load_update
from src.ff_video_io import dump, read_clip
from src.ff_video_models import load_raft
from src.ff_video_priors import lens_profile

from .assets import DEFAULT
from .contour_data import FIELDS

LENGTH, EVERY = 25, 3
SHOTS = {"near": 1.0, "far": 0.0}


def shift_of(masks):
    """How far to the side the copy goes, so that it stands clear of the subject and mostly inside."""
    w, spans = masks.shape[2], [np.flatnonzero(v.any(0)) for v in masks]
    low, high = (np.median([v[i] for v in spans if len(v)]) for i in (0, -1))
    step = int(round((high - low) * 1.05 + 24))
    fits = high + step < w + 0.35 * (high - low) or (low - step < -0.35 * (high - low) and w - high > low)
    return step if fits else -step


def moved(x, step):
    """Shift the last axis and leave zeros behind."""
    out = torch.zeros_like(x)
    w = x.shape[-1]
    out[..., max(0, step) : w + min(0, step)] = x[..., max(0, -step) : w - max(0, step)]
    return out


def scenes(rgb, q, masks):
    control = np.rint(q * 255).astype("u1")
    profile, near, _ = lens_profile(control, masks)
    yield from inference.motion_scenes(rgb, control, masks, profile, near, motion_weights=DEFAULT / "motion.pt", plate_weights=DEFAULT / "plate.pt", near_weights=None, raft_checkpoint=None, reuse=True, refine=True)


def read(args, name):
    """Frames, depth control and tracked masks of an official run, at the working size."""
    rgb = np.stack([inference.resize(v) for v in read_clip(args.videos / name, LENGTH)[0]])
    with np.load(args.controls / name / "controls.npz") as z:
        q = np.stack([inference.resize(v) for v in z["q"][:LENGTH]]).astype("f") / 255
        masks = np.stack([cv2.resize(v.astype("u1"), rgb.shape[2:0:-1], interpolation=cv2.INTER_NEAREST_EXACT) for v in z["masks"][:LENGTH]]) > 0
    return rgb, q, masks


@torch.inference_mode()
def prepare(args, name):
    out = args.out / name
    if (out / "clip.npz").exists():
        return
    rgb, q, masks = read(args, name)
    step = shift_of(masks)
    shown = np.roll(masks, step, 2)[:, :, max(0, step) : masks.shape[2] + min(0, step)].sum() / max(1, masks.sum())
    if abs(step) >= masks.shape[2] or shown < 0.5:
        print(name, "skipped: no room beside the subject", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    images, controls, copies = [], [], []
    for j, s in scenes(rgb, q, masks):
        distance = torch.as_tensor(signed_distance(masks[j]), device="cuda").float()
        # Beyond its own rim the current opacity may hold stray scenery, which would be pasted along.
        keep = ((distance + 14) / 4).clamp(0, 1)
        front, alpha = moved(s.fg * keep, step), moved(s.alpha * keep, step)
        here = torch.as_tensor(rgb[j].copy(), device="cuda").permute(2, 0, 1)[None].float() / 255
        back = srgb_to_linear(here)
        images.append((display(front + (1 - alpha) * back)[0] * 255).round().byte().permute(1, 2, 0).cpu().numpy())
        copy = moved(torch.as_tensor(masks[j], device="cuda").float(), step).cpu().numpy() > 0.5
        copies.append(copy)
        controls.append(np.where(copy, moved(torch.as_tensor(q[j].copy(), device="cuda"), step).cpu().numpy(), q[j]))
        if j % EVERY == 0:
            # What the first subject covers is no truth for the scenery behind the second one.
            clear = torch.as_tensor(cv2.dilate(masks[j].astype("u1"), np.ones((9, 9), "u1")) == 0, device="cuda")
            torch.save(dict(front=front.half().cpu(), alpha=alpha.half().cpu(), back=back.half().cpu(), clear=clear.cpu()), out / f"truth-{j:02}.pt")
    images, controls, copies = np.stack(images), np.stack(controls), np.stack(copies)
    np.savez_compressed(out / "clip.npz", rgb=images, q=controls, masks=copies)
    for j, s in scenes(images, controls, copies):
        if j % EVERY == 0:
            torch.save({k: getattr(s, k).half().cpu() for k in FIELDS}, out / f"now-{j:02}.pt")
    print(name, "shift", step, "subject %.1f %%" % (100 * copies.mean()), flush=True)


@torch.inference_mode()
def run(args, name, nets):
    folder = args.out / name
    with np.load(folder / "clip.npz") as z:
        rgb, q, masks = z["rgb"], z["q"], z["masks"]
    profile, near, _ = lens_profile(np.rint(q * 255).astype("u1"), masks)
    raft, disk, rows = load_raft(), pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split"), []
    for j in range(0, LENGTH, EVERY):
        t = {k: v.cuda().float() if v.dtype.is_floating_point else v.cuda() for k, v in torch.load(folder / f"truth-{j:02}.pt", weights_only=True).items()}
        now = Layers(*[v.cuda().float() for v in (torch.load(folder / f"now-{j:02}.pt", weights_only=True)[k] for k in FIELDS)])
        distance = torch.as_tensor(signed_distance(masks[j]).clip(-120, 120), device="cuda")[None, None].float()
        guide = torch.as_tensor(inference.resize(profile[j].astype("f") / 255.0).copy(), device="cuda")[None, None].float()
        signed = 0.8 * STRENGTH * (guide - float(near[j]))
        # The known layers in the geometry of the current scene, so that only colours and opacity differ.
        true = replace(now, fg=t["front"], alpha=t["alpha"], bg=t["back"], d=torch.cat([torch.ones_like(t["alpha"]), now.d[:, 1:]], 1))
        arms, row = {"now": replace(now, d=true.d)}, dict(frame=j)
        for n, net in nets.items():
            s, row[n + "-check"] = update_moving(net, arms["now"], rgb, masks, j, signed, distance, raft, RADIUS)
            arms[n] = s
            if args.split:  # which of the two changes helps
                raw = now.fg + (1 - now.alpha) * now.bg
                for tag, alpha, back in (("back", now.alpha, s.bg), ("cover", s.alpha, now.bg)):
                    bg, fg = feasible(raw, back, alpha)
                    arms[f"{n}-{tag}"] = replace(s, alpha=alpha, bg=bg, fg=fg)
        flat = {"near": 0, "far": 1}
        zone = (distance.abs() <= 20).float()[0, 0] * t["clear"]
        hidden, soft = ((distance > -2) & (distance <= 10)).float()[0, 0] * t["clear"], ((t["alpha"] > 0.03) & (t["alpha"] < 0.97)).float()[0, 0] * zone
        ask = torch.tensor([[SHOTS[k], args.scale * RADIUS] for k in flat], device="cuda")
        want = display(render(true, ask, disk, fill=True))
        for n, s in arms.items():
            have = display(render(s, ask, disk, fill=True))
            tally = lambda e, w: [float(w.sum()), float((e * w).sum())]
            row[n] = {k: tally((have[i] - want[i]).square().mean(0), zone) for k, i in flat.items()}
            row[n] |= dict(hidden=tally((display(s.bg) - display(t["back"]))[0].square().mean(0), hidden), cover=tally((s.alpha - t["alpha"])[0, 0].abs(), soft))
            if args.frames:
                cut = lambda v: (v.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
                (folder / n).mkdir(exist_ok=True)
                np.savez_compressed(folder / n / f"{j:02}.npz", near=cut(have[0]), far=cut(have[1]), alpha=cut(s.alpha[0]), back=cut(display(s.bg)[0]))
                if n == "now":
                    (folder / "true").mkdir(exist_ok=True)
                    np.savez_compressed(folder / "true" / f"{j:02}.npz", near=cut(want[0]), far=cut(want[1]), alpha=cut(t["alpha"][0]), back=cut(display(t["back"])[0]))
        rows.append(row)
    dump(args.result / f"{name}.json", rows)
    print(name, flush=True)


def report(args):
    files = sorted(args.result.glob("*.json"))
    table = {f.stem: json.loads(f.read_text()) for f in files if f.stem != "summary"}
    db, rng = lambda v: -10 * np.log10(v[..., 1] / v[..., 0]), np.random.default_rng(3)
    arms = [k for k in next(iter(table.values()))[0] if k not in ("frame", "now") and not k.endswith("-check")]
    result = dict(clips=len(table), arms={})
    rows = next(iter(table.values()))
    for a in arms:
        result["arms"][a] = {}
        for z in ("near", "far", "hidden", "cover"):
            x = np.array([[np.sum([r[k][z] for r in rows], 0) for k in (a, "now")] for rows in table.values()])
            value = (lambda v: -v[..., 1] / v[..., 0]) if z == "cover" else db  # opacity error in units of opacity, less is better
            each, before = value(x[:, 0]) - value(x[:, 1]), value(x[:, 1])
            low, high = np.quantile([each[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)], [0.025, 0.975])
            result["arms"][a][z] = dict(before=float(before.mean()), change=float(each.mean()), ci95=[float(low), float(high)], better=int((each > 0).sum()), clips=dict(zip(table, each.round(3).tolist())))
            print("%-10s %-7s before %7.3f change %+.3f [%+.3f,%+.3f] better %d of %d | %s" % (a, z, before.mean(), each.mean(), low, high, (each > 0).sum(), len(each), " ".join("%s %+.2f" % (k[:9], v) for k, v in zip(table, each))))
        if a + "-check" not in rows[0]:
            continue
        check = [r[a + "-check"]["held_out"] for rows in table.values() for r in rows if "held_out" in r[a + "-check"]]
        print("%-10s mismatch of the neighbours left out, after over before %.3f" % (a, np.mean([q[1] / q[0] for q in check])))
    dump(args.result / "summary.json", result)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c.add_argument("action", choices=("prepare", "run", "report"))
    c.add_argument("names", nargs="*")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--videos", type=Path, help="Folder of clips, for prepare")
    c.add_argument("--controls", type=Path, help="Folder of official runs with controls.npz per clip, for prepare")
    c.add_argument("--nets", nargs="*", default=[])
    c.add_argument("--result", type=Path)
    c.add_argument("--scale", type=float, default=1.0)
    c.add_argument("--support", type=float)
    c.add_argument("--split", action="store_true", help="Also score the new scenery and the new opacity on their own")
    c.add_argument("--frames", action="store_true")
    options = c.parse_args()
    if options.action == "report":
        report(options)
    else:
        loaded = {n: load_update(p) for n, p in (v.split("=") for v in options.nets)}
        for net in loaded.values():
            net.support = options.support or net.support
        for clip in options.names:
            prepare(options, clip) if options.action == "prepare" else run(options, clip, loaded)
