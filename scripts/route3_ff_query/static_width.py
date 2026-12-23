"""Two-seed test of axial support on the B training partition only.

The moving-subject and static-geometry checkpoints have different inputs.
Do not use the static results as measurements of the deployed video model.
All masks, depth labels and reference rays below are used solely for scoring.
"""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_optics import data as optics
from route3_ff_optics import train, visibility

from src.ff_optical_gs import Layers, display
from src.ff_quadrature import pupil
from src.ff_query_surfaces import render
from src.ff_video_io import dump

from . import data as queries
from . import occlusion_b, pupil_eval, static
from .occlusion import measurements
from .order_replay import save
from .stats import read

LOCATIONS = ("near", "far")
MODES = ("floor", "apart", "anchored", "skin", "rear")
SEEDS = (1217, 17)


def setup(args):
    optics.SPLIT = args.split
    optics.DATA = pupil_eval.DATA = occlusion_b.DATA = args.data
    train.OUT = visibility.OUT = args.batch
    queries.OUT = args.optics
    queries.DEST = args.weights
    a, b = optics.split()
    if len(set(a + b)) != 295 or set(a) & set(b):
        raise ValueError("Source overlap")
    return a, b


def audit(args):
    a, b = setup(args)
    for k in a + b:
        area = args.batch / "batch" / k
        assert read(area / "settings.json")["scene"] == k

        def array(file, shape):
            x = np.load(file, mmap_mode="r")
            if x.shape != shape:
                raise ValueError((k, file.name, x.shape))

        array(area / "x.npy", (512, 512, 25))
        array(area / "labels.npy", (512, 512, 4))
        array(area / "optics.npy", (512, 512, 12))
        array(args.banks / "source" / (k + ".npy"), (6, 512, 512, 3, 10))
        if k in a:
            array(args.banks / "teacher" / (k + ".npy"), (512, 512, 3))
        if k in b:
            array(args.batch / "visibility" / (k + ".npy"), (2, 2, 16, 512, 64))
            for tag in LOCATIONS:
                array(args.banks / "pupil/cycles" / k / (tag + ".npy"), (16, 512, 512, 3))
            for file in ("f030-focus0-K16", "f030-focus1-K16", "f030-pinhole", "scene-geometry"):
                with np.load(args.data / "units/training" / k / "labels" / (file + ".npz")) as y:
                    if not y.files:
                        raise ValueError(file)
    print("Read archived arrays", len(a), len(b), flush=True)
    return b


def revise(layers, mode):
    """Change only the axial widths, preserving projected centers and color."""
    if mode not in MODES:
        raise ValueError(mode)
    v = layers.gs.unflatten(1, (2, 6))
    band = v[:, :, 5]
    sigma = 0.025 * torch.exp(2.5 * band)
    floor = 0.025 * np.exp(-2.5)
    if mode == "apart":
        # Demand non-overlap of the two three-sigma intervals, up to the
        # positive lower bound of the learned parameterization.
        gap = (layers.d[:, :1] - layers.d[:, 1:]).clamp_min(0.0)
        scale = (gap / (3.0 * sigma.sum(1, keepdim=True))).clamp(0.0, 1.0)
        value = torch.where(scale < 1.0, band + torch.log(scale.clamp_min(1.0e-7)) / 2.5, band)
    elif mode == "anchored":
        # Diagnostic extrapolation to the two fixed depth reference planes.
        # These anchors belong to the static model's coordinate system.
        delta = (layers.d - layers.d.new_tensor([1.0, 0.0])[None, :, None, None]).abs()
        value = torch.minimum(band, torch.log((delta / 3.0).clamp_min(floor) / 0.025) / 2.5)
    else:
        value = band.clone()
        if mode in ("floor", "skin"):
            value[:, 0] = -1.0
        if mode in ("floor", "rear"):
            value[:, 1] = -1.0
    gs = torch.cat([v[:, :, :5], value.clamp(-1.0, 1.0)[:, :, None]], 2).flatten(1, 2)
    return replace(layers, gs=gs)


def diagnostics(item, i, domain, gt):
    with np.load(domain / "units/training" / item.meta["scene"] / "labels/f030-pinhole.npz") as z:
        d = z["depth_axial_m"].astype(float)
        valid = z["valid"] & z["center_visible"] & np.isfinite(d) & (d > 0)
    rho = np.divide(1.0, d, where=valid, out=np.zeros_like(d))
    radius = item.meta["lens"] * abs(rho - 1.0 / item.meta["focus"][i])
    return {"sharp": valid & (radius <= 0.5), "blurred": valid & (radius > 3.0), "edge": gt[3] > 0}


def ray_metrics(scene, mode, ctrl, disk, zones, truth):
    y, cov = pupil_eval.render_views(scene, mode, ctrl, disk)
    err = (display(y) - display(truth)).square().mean(1)
    out = {}
    for key, mask in zones.items():
        wrong = (1.0 - cov) if key in ("blocked", "foreground_ob") else cov
        out[key] = [
            int(mask.sum()),
            float(err[mask].sum(dtype=torch.float64)),
            float(wrong[mask].sum(dtype=torch.float64)),
        ]
    return out


def ray_ground(args, item, disk, name):
    units, labels = pupil_eval.labels(name, "cuda")
    if not torch.equal(disk, units):
        raise ValueError("Ray samples changed")
    out = []
    for i, tag in enumerate(LOCATIONS):
        masks, count, _, rays = occlusion_b.truth(item, i, *labels[i][:2])
        ref = np.load(args.banks / f"pupil/cycles/{name}/{tag}.npy", mmap_mode="c")
        y = torch.as_tensor(ref, device="cuda").permute(0, 3, 1, 2).float()
        out.append((masks, count, rays, y))
    return out


def variants(kit, x, name, arms):
    idmap = {v: k for k, v in arms.items()}
    states = {}
    for code, scene, opts in kit.predict(name, x):
        if not isinstance(scene, Layers):
            if opts["obs_mode"] != "merged":
                raise ValueError("Expected the frozen two-surface pipeline")
            scene = scene.merged()
        label = idmap[code]
        states[label] = (scene, opts["base_mode"])
    current = states["on"][0]
    for key in MODES:
        states[key] = (revise(current, key), "adaptive")
    states["tent"] = (current, "push_gated")
    states["tangent"] = (current, "tangent")
    return states


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    names = audit(args)
    if args.audit:
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    kit = {key: static.Arms(occlusion_b.METHODS[key].values()) for key in SEEDS}
    queries.DEST = args.banks
    unit = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    started = time.monotonic()
    for name in names[args.start : args.stop]:
        dest = args.out / "scores" / (name + ".json")
        if dest.exists():
            continue
        prev = read(args.weights / f"occlusion/B/{name}/scores.json")
        item = train.Data(name)
        sensor, labels, target, ctrl, _ = item.crop()
        x = sensor[:, :5].contiguous()
        command = ctrl[[0, 2]]
        reference = target[[0, 2]].permute(0, 2, 3, 1).cpu().numpy()
        disk = pupil_eval.labels(name, "cuda")[0]
        gt = ray_ground(args, item, disk, name)
        pictures = {"input": x[0, :3].permute(1, 2, 0).cpu().numpy()}
        summary = dict(name=name, category=item.meta["category"], strength=item.meta["strength"], seeds={})
        for seed in SEEDS:
            scenes = variants(kit[seed], x, name, occlusion_b.METHODS[seed])
            image = {}
            zero = []
            for key, (scene, method) in scenes.items():
                opts = {"base_mode": method}
                zero.append(static.check(scene, opts, ctrl, unit, x))
                out = display(render(scene, command, unit, chunk=8, **opts))
                if not torch.isfinite(out).all():
                    raise ValueError((name, key))
                image[key] = out.permute(0, 2, 3, 1).cpu().numpy()
            metrics = dict(max_closed=max(zero), checks=len(zero))
            on = scenes["on"][0]
            axial = on.gs.unflatten(1, (2, 6))[:, :, 5]
            metrics["axial"] = {
                "saturated": (axial > 0.95).float().mean((0, 2, 3)).tolist(),
                "median": [float(field.median()) for field in axial[0]],
                "crossing": float(
                    (3.0 * (0.025 * torch.exp(2.5 * axial)).sum(1) > (on.d[:, 0] - on.d[:, 1])).float().mean()
                ),
            }
            for i, tag in enumerate(LOCATIONS):
                masks, count, ray_masks, ray_target = gt[i]
                mask = {
                    k: masks[k]
                    for k in ("full", "ob", "any", "weighted", "blocked", "unobserved", "uncertain")
                }
                mask.update(diagnostics(item, i, args.data, labels.cpu().numpy()))
                rows = measurements(reference[i], {k: v[i] for k, v in image.items()}, mask, ssim=False)
                compare = prev["scores"][tag]["seeds"][str(seed)]["images"]
                drift = []
                for k in occlusion_b.METHODS[seed]:
                    for region in ("full", "weighted", "any", "ob"):
                        a, b = rows[k][region][:2]
                        n, err = compare[k][region][:2]
                        if a != n:
                            raise ValueError((name, "Evaluation region changed", region))
                        if err > 0:
                            drift.append(abs(10.0 * np.log10(b / err)))
                radiance = {}
                for group in ("on", "off", "local", "floor", "apart", "anchored", "tent", "push"):
                    state, mode = scenes[group]
                    radiance[group] = ray_metrics(state, mode, command[i], disk, ray_masks, ray_target)
                metrics[tag] = dict(
                    scores={k: {s: [v[0], v[1], v[3], v[4]] for s, v in m.items()} for k, m in rows.items()},
                    rays=radiance,
                    maximum_historical_db=max(drift),
                )
                if seed == SEEDS[0]:
                    pictures[tag + "-target"] = occlusion_b.byte(reference[i])
                    pictures[tag + "-exposure"] = count
                    for key, v in image.items():
                        pictures[tag + "-" + key] = occlusion_b.byte(v[i])
            summary["seeds"][str(seed)] = metrics
        save(args.out / "frames" / (name + ".npz"), pictures)
        dump(dest, summary)
        print(
            name,
            round(time.monotonic() - started, 2),
            [
                round(max(block[tag]["maximum_historical_db"] for tag in LOCATIONS), 7)
                for block in summary["seeds"].values()
            ],
            flush=True,
        )


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ("weights", "batch", "banks", "optics", "data", "split", "out"):
        cli.add_argument("--" + opt, type=Path, required=True)
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--stop", type=int, default=30)
    cli.add_argument("--audit", action="store_true")
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
