"""Metric transfer to the two CamVFX development scenes, at the fixed 13 times.

Fixed cameras make the same pixel in another exposure a potential witness to
the background. No mesh, scene fit, optical label, or pose solver is used.
No inference function has access to the defocused target.
"""

import argparse
import json
import time
from dataclasses import replace

import cv2
import numpy as np
import torch
from route3_ff_atb import quantize
from route3_ff_optics.data import ROOT, dump
from route3_ff_optics.prepare import fields

from src.aperture_renderer import srgb_to_linear
from src.camvfx4d import effect_parameters, intrinsics_from_fov, read_rgb
from src.ff_optical_gs import Layers, display
from src.ff_quadrature import pupil
from src.ff_query_observations import view
from src.ff_query_surfaces import render
from src.ff_shutter import feasible
from src.ff_video_priors import motion_seed

from .data import load_base, load_trained
from .inputs import DEST, save
from .more_inputs import sammodel, track
from .video_inputs import source_indices

CASES = ("plant", "cat")
VIEWS = (0, 16, 33)
TIMES = (1, 5, 9, 13, 17, 21, 26, 30, 34, 38, 42, 46, 50)
PATH = ROOT / "data/raw/CamVFX-4D"
RESULT = DEST / "camvfx"


def examples():
    for name in CASES:
        for k in VIEWS:
            yield name, k, RESULT / f"{name}-{k:02}"


def meta(name, k):
    if name not in CASES or k not in VIEWS:
        raise ValueError((name, k))
    root = PATH / name
    (spec,) = effect_parameters(root)
    src = json.loads((root / "pinhole/transforms_train.json").read_text())
    fx = float(intrinsics_from_fov(src)[0, 0])
    nominal = spec["focal_length_mm"] * 512 / spec["sensor_size_mm"]
    np.testing.assert_allclose(fx, nominal, rtol=1.0e-6)
    if spec["fstop"] != 0.5 or spec["blades"] or spec["ratio"] != 1:
        raise ValueError(spec)
    spin = []
    for item in src["frames"]:
        if int(item["file_path"].split("/")[-2]) == k:
            spin.append(item["transform_matrix"])
    if spin and not np.allclose(spin, spin[0]):
        raise ValueError("Expected a fixed camera")
    return dict(**spec, fx=fx, times=TIMES, name=name, view=k)


def sensor(name, k):
    if name not in CASES or k not in VIEWS:
        raise ValueError((name, k))
    x = np.stack([read_rgb(PATH / name / f"pinhole/{k}/{t:06}.png") for t in TIMES])
    return np.round(x * 255).astype("uint8")


@torch.inference_mode()
def depth():
    from .depth import init

    net, transform, info = init()
    start = time.monotonic()
    for name, v, path in examples():
        if (path / "input.json").is_file():
            continue
        camera = meta(name, v)
        x = sensor(name, v)
        data = torch.stack([transform(rgb) for rgb in x])
        pred = net.infer(data, f_px=camera["fx"])
        metric = pred["depth"].float()
        if metric.shape != x.shape[:-1] or metric.isnan().any() or metric.min() <= 0:
            raise ValueError(path)
        inv = metric.reciprocal().cpu().numpy()
        if not np.isfinite(inv).all():
            raise ValueError(path)
        q = quantize(inv)
        save(path / "inverse.npy", inv)
        lo, hi = inv.min(), inv.max()
        request = (1.0 / camera["focus_distance_m"] - lo) / (hi - lo)
        point, log = motion_seed(x[:, :, :, ::-1], q, np.full(len(q), request))
        dump(
            path / "input.json",
            {
                "camera": camera,
                "model": info,
                "depth_m": np.quantile(metric.cpu().numpy(), [0.01, 0.05, 0.50, 0.95, 0.99]).tolist(),
                "signed_coc": np.quantile(
                    camera["fx"] * camera["aperture_radius_m"] * (inv - 1.0 / camera["focus_distance_m"]),
                    [0.01, 0.5, 0.99],
                ).tolist(),
                "request": float(request),
                "point": point,
                "selection": log,
            },
        )
        print(name, v, round(time.monotonic() - start, 2), flush=True)


@torch.inference_mode()
def masks():
    net = sammodel()
    for name, v, path in examples():
        if (path / "track.json").is_file():
            continue
        x = sensor(name, v)
        info = json.loads((path / "input.json").read_text())
        m, lost = track(net, path, x, info["point"])
        save(path / "track.npy", m)
        dump(path / "track.json", {"point": info["point"], "lost": lost, "areas": m.mean((1, 2)).tolist()})
        print(name, v, np.round(m.mean(), 5), len(lost), flush=True)


def metric_depth(layer, rho):
    """Use the metric disparity of the observed ray without stretching visible depth.

    Retain the predicted separation of two surfaces in clip-span units.
    Alpha-weighted inverse depth must match the camera-conditioned DP2 value.
    """
    p = layer.alpha
    gap = (layer.d[:, :1] - layer.d[:, 1:]).clamp_min(0)
    gap = torch.minimum(gap, rho / p.clamp_min(1.0e-6))
    return replace(layer, d=torch.cat([rho + (1 - p) * gap, rho - p * gap], 1))


def stationary_bank(x, z, m, j):
    ids = source_indices(j, len(z))
    motion = np.zeros((2, *z.shape[1:], 2), np.float32)
    frames = []
    for k in ids:
        item = view(
            x[j], z[j].astype("f") / 255, m[j], x[k], z[k].astype("f") / 255, motion, donor_mask=m[k]
        )
        # Without camera motion the local and global projection agree.
        frames.append(item[:, :, 1, :])
    return torch.from_numpy(np.stack(frames)).cuda().permute(0, 3, 1, 2)[None].contiguous()


def analytic_back(layer, bank, observed):
    valid = bank[:, :, 5:6] > 0
    value = srgb_to_linear(bank[:, :, :3].float() / 255)
    mean = (value * valid).sum(1) / valid.sum(1).clamp_min(1)
    change = layer.alpha.square() * valid.any(1)
    rear, fg = feasible(observed, torch.lerp(layer.bg, mean, change), layer.alpha)
    return replace(layer, bg=rear, fg=fg)


@torch.inference_mode()
def project_all(samples):
    base = load_base()
    reader, _ = load_trained("coherent")
    disk = pupil(samples, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    t0 = time.monotonic()
    for name, v, path in examples():
        folder = path / f"render-{samples}"
        if (folder / "meta.json").is_file():
            continue
        camera = meta(name, v)
        rgb = sensor(name, v)
        q = np.load(path / "inverse.npy")
        tracklets = np.load(path / "track.npy")
        z = quantize(q)
        span = float(np.ptp(q))
        if not (span > 0 and np.isfinite(span)):
            raise ValueError(path)
        focus = (1.0 / camera["focus_distance_m"]) / span
        radius = camera["fx"] * camera["aperture_radius_m"] * span
        optics = torch.tensor([[focus, radius]], device="cuda", dtype=torch.float32)
        records = {}
        pinhole = {}
        evidence = []
        for j in range(len(q)):
            data = fields(rgb[j], tracklets[j], z[j], [])
            x = torch.from_numpy(data).cuda().permute(2, 0, 1)[None].contiguous()
            color = srgb_to_linear(x[:, :3].float() / 255)
            observed = torch.as_tensor(q[j] / span, device="cuda")[None, None]
            network = base(x)
            bank = stationary_bank(rgb, z, tracklets, j)
            result = reader(network, x, bank)
            adapted = metric_depth(network, observed)
            refined = metric_depth(result.merged(), observed)
            direct = Layers(
                color,
                color,
                torch.ones_like(observed),
                observed.expand(-1, 2, -1, -1),
                torch.zeros_like(network.gs),
                torch.zeros_like(network.d),
            )
            simple = analytic_back(adapted, bank, color)
            options = {
                "depth_pull": (direct, "pull"),
                "depth_fixed": (direct, "fixed"),
                "two": (adapted, "adaptive"),
                "mean": (simple, "adaptive"),
                "reader_push": (refined, "push"),
                "reader": (refined, "adaptive"),
            }
            evidence.append(
                {
                    "read": float(result.opacity.mean()),
                    "support": float((bank[:, :, 5] > 0).any(1).float().mean()),
                }
            )
            for tag, (pred, method) in options.items():
                output = display(render(pred, optics, disk, base_mode=method, chunk=8)[0])
                if not torch.isfinite(output).all():
                    raise ValueError((path, j, tag))
                im = (output * 255).round().byte().cpu().permute(1, 2, 0).numpy()
                records.setdefault(tag, []).append(im)
                if j in (0, 6, 12):
                    same = display(render(pred, optics * 0, disk[:1], base_mode=method)[0])
                    err = int(((same * 255).round() - x[0, :3]).abs().max())
                    if err:
                        raise ValueError(("closed", tag, v, j, err))
                    pinhole.setdefault(tag, []).append(err)
        for arm, images in records.items():
            save(folder / (arm + ".npy"), np.stack(images))
        dump(
            folder / "meta.json",
            {
                "arms": list(records),
                "focus": focus,
                "radius": radius,
                "samples": samples,
                "centre_checks": pinhole,
                "readout": evidence,
            },
        )
        print(name, v, round(time.monotonic() - t0, 2), flush=True)


def score_all(samples):
    for name, v, path in examples():
        folder = path / f"render-{samples}"
        if (folder / "scores.json").exists():
            continue
        truth = np.stack([read_rgb(PATH / name / f"dof/{v}/{i:06}.png") for i in TIMES])
        raw = sensor(name, v)
        a = raw.max(0) - raw.min(0)
        changing = cv2.dilate((a.max(-1) > 24).astype("uint8"), np.ones((9, 9), "uint8")) > 0
        regions = {"full": np.ones_like(changing), "variable": changing, "other": ~changing}
        rows = {}
        arms = json.loads((folder / "meta.json").read_text())["arms"]
        for key in ["raw", *arms]:
            y = raw if key == "raw" else np.load(folder / (key + ".npy"))
            e = y.astype("f") / 255 - truth
            for k, valid in regions.items():
                u = e[:, valid]
                n = u.size
                sq = float(np.square(u).sum(dtype="d"))
                rm = float(abs(u[1:] - u[:-1]).mean(dtype="d")) if n else None
                rows.setdefault(k, {})[key] = {
                    "n": n,
                    "sse": sq,
                    "psnr": float(-10 * np.log10(sq / n)) if n else None,
                    "rm": rm,
                }
        dump(folder / "scores.json", rows)
        print(name, v, [(k, round(x["psnr"], 3)) for k, x in rows["full"].items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["depth", "masks", "render", "score"])
    p.add_argument("--samples", type=int, default=32)
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if a.action == "depth":
        depth()
    elif a.action == "masks":
        masks()
    elif a.action == "render":
        project_all(a.samples)
    else:
        score_all(a.samples)
