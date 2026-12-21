"""Label-only aperture visibility on 48 synthetic pull-focus development videos.

Use exactly the same shutter time for the aperture ray and its pinhole
counterpart. Moving edges alone must not turn into disocclusion. The
image-side no-Query control reuses input predictions and has its own
entry point, which never opens ground truth.
"""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_motion.rack_probe import colors, resize
from route3_ff_motion.rack_video import predict
from route3_ff_optics.data import OUT, dump
from route3_ff_optics.evaluate import load_model
from route3_ff_optics.motion import load_occluder
from torch.nn import functional as F

from src.ff_disparity import RADIUS as STRENGTH
from src.ff_quadrature import pupil
from src.ff_rack import transport

from .more_inputs import MORE, codes, prompt_stem
from .occlusion import ROOT, breaks, spread
from .stats import read
from .transfer import decode, layers
from .video_inputs import source_indices

HERE = ROOT / "motion"
TIMES = (2, 12, 22)
PRIORS = ("vda", "dpL")


@torch.inference_mode()
def estimate(keys):
    """The same layers and GS operator as automatic.render, just skip ExposureQuery."""
    start = time.monotonic()
    plate = load_model(OUT, "init").shutter
    blocker = load_occluder()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    for i, key in enumerate(keys, 1):
        base = MORE / key
        dest = HERE / key
        dest.mkdir(parents=True, exist_ok=True)
        for prior in PRIORS:
            path = dest / f"off-{prior}.npy"
            if path.is_file():
                continue
            data = read(base / f"cluster-{prior}.json")
            masks = np.load(base / (prompt_stem(prior) + ".npy"), mmap_mode="r")
            rack = np.load(base / f"cluster-{prior}-rack.npy", mmap_mode="r")
            images = []
            with np.load(base / f"camera-cluster-{prior}.npz") as controls:
                q = controls["q"]
                np.testing.assert_array_equal(controls["focus"], data["focus"])
            for j in TIMES:
                rgb = resize(cv2.imread(str(base / f"input/{j + 1:05}.png"))[:, :, ::-1])
                mask = (
                    cv2.resize(masks[j].astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT)
                    > 0
                )
                guide = resize(q[j].astype("f") / 255)
                scene = predict(
                    plate,
                    rgb[:, :, ::-1].copy(),
                    mask,
                    guide,
                    float(data["focus"][0]),
                    0.8 * STRENGTH,
                    blocker=blocker if data["blocker"] else None,
                )
                control = transport(scene, float(data["focus"][j]), methods=("forward",))["forward"]
                np.testing.assert_array_equal(colors(control), rack[j])
                raw = layers(scene)
                np.testing.assert_array_equal(decode(raw, 0, disk[:1], "adaptive", True, radius=0), rgb)
                images.append(decode(raw, float(data["step"][j]), disk, "adaptive", True))
            with path.open("xb") as fp:
                np.save(fp, np.stack(images))
        if i < 3 or i % 4 == 0:
            print("OFF", i, key, round(time.monotonic() - start, 2), flush=True)


def opacity_maps(reference):
    # Only layers before the opaque backing need an alpha lookup.
    return [tex[:, 3:].contiguous() for tex in reference.colors[:-1]]


def footprint(alphas, speeds, depths, time_offset, focus, radius, duration):
    """Conservative sparse support for the difference of the two transmissions."""
    h, w = alphas[0].shape
    support = np.zeros((h, w), dtype=bool)
    plain = np.zeros((h, w), "f")
    for img, (vx, vy), z in reversed(list(zip(alphas, speeds, depths, strict=True))):
        shift = np.array([[1.0, 0.0, time_offset * vx], [0.0, 1.0, time_offset * vy]], np.float32)

        def at_centre(x, shift=shift):
            return cv2.warpAffine(
                x, shift, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE
            )

        margin = (
            int(
                np.ceil(
                    radius * max(abs(z - focus) for z in [*depths, 0.0])
                    + duration * 0.5 * max(abs(vx), abs(vy))
                )
            )
            + 2
        )
        kernel = np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)
        grad = cv2.morphologyEx(img, cv2.MORPH_GRADIENT, kernel)
        support |= at_centre(grad) > 0
        plain[at_centre(img) > 0.5] = z
    initial = breaks(plain, np.ones_like(plain, dtype=bool))
    boundary = spread(initial, abs(plain - focus) * radius)
    return support, boundary


def reveal_at(xy, layer_alpha, velocities, depths, rays, instant, src, focus, duration, radius, *, trace=None):
    """Return the total and donor-weighted aperture exposure per sensor point.

    For hit layer k, T_lens is transmittance of all closer surfaces along the
    lens ray. T_center is for a pinhole ray to the very same material point.
    Sum positive excess transmission times alpha_k. Weight the usable amount
    by the largest visible transmission in the four source frames.
    """
    _, _, h, w = layer_alpha[0].shape
    u = radius * rays[:, None, :2]
    t = instant + rays[:, None, 2:] * duration
    factor = xy.new_tensor([2.0 / w, 2.0 / h])
    middle = xy.new_tensor([(w - 1) / 2, (h - 1) / 2])

    def sample(k, positions):
        grid = (positions - middle) * factor
        return F.grid_sample(layer_alpha[k], grid[None], padding_mode="border", align_corners=False)[
            0, 0
        ].clamp(0, 1)

    lens = xy[None] + u * (depths[0] - focus)
    flux = 1 - sample(0, lens - t * velocities[0])
    all_mass = 0
    recoverable = 0
    for k in range(1, len(depths)):
        pin = xy[None] + u * (depths[k] - focus)
        local = pin - t * velocities[k]
        alpha = sample(k, local) if k < len(layer_alpha) else 1.0
        centre = 1.0
        for j in range(k):
            centre = centre * (1 - sample(j, pin - t * velocities[j]))
        hit = (flux - centre).clamp_min(0) * alpha
        valid = (pin[..., 0] >= 0) & (pin[..., 0] <= w - 1) & (pin[..., 1] >= 0) & (pin[..., 1] <= h - 1)
        hit = hit * valid
        seen = 0.0
        for other in src:
            dest = local + other * velocities[k]
            transmission = (
                (dest[..., 0] >= 0)
                & (dest[..., 0] <= w - 1)
                & (dest[..., 1] >= 0)
                & (dest[..., 1] <= h - 1)
            )
            for j in range(k):
                transmission = transmission * (1 - sample(j, dest - other * velocities[j]))
            seen = transmission if isinstance(seen, float) else torch.maximum(seen, transmission)
        # Physical exposure weight and optional input-visibility restriction.
        all_mass = all_mass + hit
        recoverable = recoverable + hit * seen
        if trace is not None:
            # Where the same material lands at the frame's central shutter time.
            trace(k, xy, local + instant * velocities[k], hit * seen)
        if k < len(layer_alpha):
            flux = flux * (1 - alpha)
    return torch.stack((all_mass.mean(0), recoverable.mean(0)))


def render_mask(ref, j, points, check=False, *, trace=None):
    from .more import COUNT, RADIUS

    alph = opacity_maps(ref)
    h, w = alph[0].shape[-2:]
    mid = (COUNT - 1) / 2
    phase = 1 - ref.row["t"][j]
    exposure = ref.row["exposure"]
    support, ob = footprint(
        [a[0, 0].cpu().numpy() for a in alph],
        ref.motion[:-1].cpu().tolist(),
        ref.d[:-1],
        j - mid,
        phase,
        RADIUS,
        exposure,
    )
    donors = [k - mid for k in source_indices(j, COUNT)]

    def sample(xy, rays, collect=None):
        return reveal_at(
            xy, alph, ref.motion, ref.d, rays, j - mid, donors, phase, exposure, RADIUS, trace=collect,
        )

    positions = ref.xy[torch.as_tensor(support, device=ref.xy.device)]
    if check:
        # Compare against a separate subset outside the sparse support.
        other = ref.xy[torch.as_tensor(~support, device=ref.xy.device)][::167]
        if len(other) and sample(other, points).abs().max() > 1e-5:
            raise ValueError("Unmarked disocclusion")
        if sample(positions[:512], points * 0).abs().max() > 1e-6:
            raise ValueError("Nonzero exposure with closed pupil")
    result = torch.zeros((2, h, w), device=ref.xy.device)
    if len(positions):
        values = torch.cat([sample(q, points, trace) for q in positions.split(16384)], 1)
        result[:, positions[:, 1].long(), positions[:, 0].long()] = values
    if (
        not torch.isfinite(result).all()
        or result.min() < -1.0e-7
        or result.max() > 1.00001
        or (result[1] > result[0] + 1e-6).any()
    ):
        raise ValueError("Invalid visibility weights")
    total, obs = result.cpu().numpy()
    scale = lambda v: cv2.resize(v.astype("f"), (1024, 576), interpolation=cv2.INTER_AREA)
    return scale(total), scale(obs), scale(ob)


@torch.inference_mode()
def labels(keys):
    from .more import Reference, sample_points, specs

    start = time.monotonic()
    points = sample_points(256)
    cases = {r["code"]: r for r in specs()}
    for i, key in enumerate(keys, 1):
        path = HERE / key / "exposure.npz"
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        ref = Reference(cases[key])
        assert read(MORE / key / "complete.json")["samples"] == len(points)
        packed = []
        for j in TIMES:
            if i <= 4:
                np.testing.assert_array_equal(
                    ref.label(j, points), np.load(MORE / key / "target.npy", mmap_mode="r")[j]
                )
            packed.append(render_mask(ref, j, points, check=True))
        whole, seen, edge = zip(*packed, strict=True)
        with path.open("xb") as dest:
            np.savez_compressed(dest, whole=np.stack(whole), seen=np.stack(seen), ob=np.stack(edge))
        dump(
            HERE / key / "conditions.json",
            {
                "kind": ref.row["kind"],
                "time": [j + 1 for j in TIMES],
                "samples": len(points),
                "focus": [1 - ref.row["t"][j] for j in TIMES],
                "donors_1based": [[k + 1 for k in source_indices(j, 25)] for j in TIMES],
            },
        )
        if i < 3 or i % 4 == 0:
            print("MASK", i, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("task", choices=("off", "labels"))
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    (estimate if args.task == "off" else labels)(codes()[: args.limit])
