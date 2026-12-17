"""Frozen VDA-control rerender with finite-aperture filtering and occlusion backing."""

import argparse
import time
from dataclasses import replace

import cv2
import numpy as np
import torch
from route3_ff_atb import OUT, origin, put
from route3_ff_atb_review import SIZES
from route3_ff_controlled import RADIUS
from route3_ff_track import extend_background
from route3_ff_video import from_cache
from route3_ff_visuals import writer

from src.aperture_renderer import linear_to_srgb
from src.ff_quadrature import pupil
from src.ff_detail import lift
from src.ff_disparity import disparity_surfaces
from src.ff_matte import estimate_silhouette
from src.ff_pupil import prefilter, step_backing, sensor_variance, filter_sensor
from src.ff_splat import build_frame, integrate

DEST = OUT.with_name("route3-ff-pupil-2026-12-16")


def inputs(code, selected=None, *, workspace=None):
    root = origin(code) if workspace is None else workspace / code
    data = (OUT if workspace is None else workspace) / code / "input"
    with np.load(root / "track.npz") as f:
        masks = f["masks"]
    with np.load(data / "controls.npz") as f:
        q, zf = f["q"], f["focus"]
    assert len(q) == len(masks) == (SIZES[code] if workspace is None else len(zf))
    for i, small, f in from_cache(root, len(q)):
        if selected is not None and i + 1 not in selected:
            continue
        source = cv2.imread(str(data / f"{i + 1:05d}.png"))
        rgb, f = lift(source, small, f, (0, 112, 512, 288), (1280, 720))
        mask = masks[i]
        lens = float(f["K"][0, 0]) * 0.025 / 1.4
        f, focus = disparity_surfaces(f, q[i].astype("f") / 255, float(zf[i]), RADIUS, lens, mask)
        extra, _ = extend_background(f, mask, rgb, focus, radius_px=int(np.ceil(RADIUS * zf[i])))
        f["z2"] = np.where(mask, extra["z2"], f["z2"])
        f["rear"] = np.where(mask[:, :, None], extra["rear"], f["rear"])
        matte = estimate_silhouette(rgb, mask, f["z"], focus, focus, lens, 0.5)
        yield i, rgb, f, focus, mask, matte


def render_frame(
    rgb,
    fields,
    focus,
    mask,
    matte,
    *,
    samples=96,
    scale=1.35,
    backing="resolve",
    crop=None,
    stop=1.4,
    front_raster=None,
    child_opacity=None,
    refine_depth=None,
    exported=None,
    backing_fn=step_backing,
    scheme="legacy",
    inspect_rays=None,
):
    k = fields["K"].copy()
    lens = float(k[0, 0]) * 0.025 / stop
    audit = {}
    raw = rgb
    if backing != "none" and lens > 0 and samples > 1:
        rgb, fields, audit = backing_fn(rgb, fields, mask, focus, lens, resolve=backing == "resolve")
    h, w = rgb.shape[:2]
    y, x, h, w = crop or (0, 0, h, w)
    sl = np.s_[y : y + h, x : x + w]
    k[:2, 2] -= [x, y]
    if crop and matte is not None:
        matte = replace(matte, **{key: getattr(matte, key)[sl] for key in matte.__dataclass_fields__})
    c, z, back, z2 = [
        torch.as_tensor(v[sl], device="cuda") for v in [rgb, fields["z"], fields["rear"], fields["z2"]]
    ]
    radius = lens * (1 / z - 1 / focus)
    rear_radius = lens * (1 / z2 - 1 / focus)
    transfer = None
    if scheme == "split" and samples > 1 and lens > 0:
        if "distance" not in fields:
            from src.ff_alpha import distance

            d = torch.as_tensor(distance(mask), device=c.device)
        else:
            d = fields["distance"]
        transfer = sensor_variance(radius, rear_radius, d[sl], samples, scale)
    c = prefilter(c, radius, samples, scale, transfer=transfer)
    back = prefilter(back, rear_radius, samples, scale, transfer=transfer)
    gs = build_frame(
        c,
        torch.as_tensor(k, device="cuda"),
        z,
        z2,
        back,
        fields["tears"][:, y : y + h, x : x + w],
        refine_depth=refine_depth,
    )
    if child_opacity is not None and samples > 1 and lens > 0:
        op = torch.as_tensor(child_opacity[sl], device=c.device)
        gs.front = replace(gs.front, opacities=op.repeat_interleave(5, 0).repeat_interleave(5, 1).flatten())
    # Keep the pinhole observation separate from the colour of a finite-aperture emitter.
    gs.rgb = torch.as_tensor(raw[sl], device="cuda")
    disk = pupil(samples, 0.025 / stop, device="cuda", dtype=c.dtype, scheme=scheme)
    total = torch.zeros_like(c)
    for part in disk.split(16):
        result = integrate(
            gs,
            focus,
            stop,
            len(part),
            silhouette=matte,
            pupil_offsets=part,
            front_raster=front_raster,
            export_layers=exported is not None,
            inspect_rays=inspect_rays,
        )
        if exported is not None:
            for key in ("before_silhouette", "rear_image"):
                if key not in exported:
                    exported[key] = torch.zeros_like(total)
                exported[key] += result[key] * (len(part) / samples)
        total += result["layers"] * (len(part) / samples)
    if transfer is not None:
        total = filter_sensor(total, transfer)
    if not torch.isfinite(total).all():
        raise ValueError("Nonfinite aperture output")
    return total, audit


def encode(v):
    return (linear_to_srgb(v).clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()


@torch.inference_mode()
def run(code, *, fast=False):
    root = DEST.with_name("route3-ff-pupil-fast-2026-12-17") if fast else DEST
    dest = root / code
    options = {}
    if fast:
        from src.ff_small_splat import SmallSplat

        kernel = SmallSplat(root / "kernel")
        options.update(front_raster=kernel, refine_depth=kernel.subdivide)
    dest.mkdir(parents=True)
    rows = []
    t = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with writer(dest / "bokeh.mp4", 24) as film:
        for i, *args in inputs(code):
            image, row = render_frame(*args, **options)
            pixels = encode(image)
            film.append_data(pixels)
            if i in [0, 9, 15, SIZES[code] - 1]:
                if not cv2.imwrite(str(dest / f"{i + 1:03d}.png"), pixels[:, :, ::-1]):
                    raise OSError("PNG export")
                zero, _ = render_frame(*args, samples=1, stop=float("inf"), **options)
                source = torch.as_tensor(args[0], device=zero.device)
                row["zero_psnr"] = -10 * np.log10(
                    max(1.0e-12, float((linear_to_srgb(source) - linear_to_srgb(zero)).square().mean()))
                )
                assert row["zero_psnr"] > 60
            rows.append(row)
            if i % 5 == 0:
                print(code, i + 1, row, round(time.monotonic() - t, 2), flush=True)
    put(
        dest / "render.json",
        {
            "samples": 96,
            "scale": 1.35,
            "frames": rows,
            **({"fast_calls": kernel.calls, "fallbacks": kernel.fallbacks} if fast else {}),
            "seconds": time.monotonic() - t,
            "peak_gib": torch.cuda.max_memory_reserved() / 2**30,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", choices=SIZES)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    parser.add_argument(
        "--fast", action="store_true", help="CUDA foreground and subdivision, in a new output directory"
    )
    args = parser.parse_args()
    run(args.code, fast=args.fast)
