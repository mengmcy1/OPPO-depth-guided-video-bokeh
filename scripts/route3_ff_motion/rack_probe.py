"""Controlled focus pull on registered moving subjects. No training or tuning on the clips.

The reference reuses the original shutter exposures but independently
integrates the two shifted surfaces inside a common finite aperture.
For a static background, shutter-integrating the foreground first is exact.
Only the 'given' branch receives depth labels.
"""

import argparse
import math
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from route3_ff_controlled import RADIUS
from route3_ff_pupil import render_frame
from torch.nn import functional as F

from route3_ff_motion.camera import NETS, Clip
from route3_ff_motion.movies import H, N, W, load_assets
from route3_ff_motion.rack_atb import CONTROL_RADIUS, CONTROLLED, path_specs
from route3_ff_motion.render import Render, dense_controls
from route3_ff_motion.scene import expose, shift
from route3_ff_motion.stability import PREVIOUS, read
from src.ff_alpha import distance
from src.ff_motion import byte, srgb
from src.ff_rack import (
    background_plane,
    display,
    observation,
    pull_curve,
    split_image,
    transport,
)

HOME = PREVIOUS.parent / "route3-ff-rack-2026-12-17"
FLAT = [f"sequence-{i:02}" for i in range(16) if i % 4 < 2]
TILT = [f"tilt-{i:02}" for i in range(11)]
BLOCKED = [f"sequence-{i:02}" for i in range(3, 16, 4)]
SIZE = (1024, 576)
REGIONS = ("full", "edge", "interior", "background", "outside", "inside")


def resize(x):
    return cv2.resize(x, SIZE, interpolation=cv2.INTER_AREA)


def colors(x):
    return (display(x) * 255 + 0.5).byte().cpu().numpy()


def ground_truth(row, assets, j, amount, *, samples=256, behind=False, back_strip=None):
    """Independent reference on the high-resolution, original exposure.

    A static occluder is closer than the subject. In the tilt cases, the
    apparent depth of the subject changes with the source row, so solve
    the inverse shift analytically for each aperture position.
    """
    fg, canvas, pole = assets
    if row["kind"] == "tilt":
        # tilt.produce fixes the backing in the world and only moves the
        # foreground laterally. Its manifest does not store bg_velocity.
        assert row["velocity"][1] == 0 and abs(row["slope"]) < 1
        bg_velocity = row.get("bg_velocity", (0, 0))
    else:
        bg_velocity = row["bg_velocity"]
    assert samples > 0 and samples % 2 == 0 and max(map(abs, bg_velocity)) == 0
    df = np.asarray(row["velocity"])
    subject = shift(fg, df, j - (N - 1) / 2)
    bg = canvas[80 : 80 + H, 192 : 192 + W].copy()
    sharp, _, mean = expose(subject, bg, df * row["fraction"], (0, 0), 0.0)
    a = mean[..., 3]
    rear_strip = row.get("rear_strip", False)
    if back_strip is not None:
        if rear_strip or pole is None:
            raise ValueError("Two ordered strips require one foreground occluder")
        back_pm = back_strip[..., :3] + (1 - back_strip[..., 3:]) * bg
        sharp = mean[..., :3] + (1 - mean[..., 3:]) * back_pm
    if pole is not None:
        if rear_strip:
            # The backing and strip are static throughout the shutter interval.
            assert -row["k"] < row["ro"] < 0
            sharp = mean[..., :3] + (1 - mean[..., 3:]) * (pole[..., :3] + (1 - pole[..., 3:]) * bg)
        else:
            sharp = pole[..., :3] + (1 - pole[..., 3:]) * sharp
            a = a * (1 - pole[..., 3])
    vec = torch.arange(samples // 2, device="cuda", dtype=torch.float64)
    theta = vec * (math.pi * (3.0 - math.sqrt(5)))
    r = ((vec + 0.5) / (samples // 2)).sqrt()
    uv = torch.stack((r * theta.cos(), r * theta.sin()), 1).float()
    corners = torch.stack((uv, -uv), 1).reshape(-1, 1, 1, 2)
    # Coordinates in pixel-centre index units (0 ... w-1).
    y, x = torch.meshgrid(torch.arange(H, device="cuda"), torch.arange(W, device="cuda"), indexing="ij")
    base = torch.stack((x, y), -1).float()
    factor = base.new_tensor([2 / (W - 1), 2 / (H - 1)])
    delta = float(row["k"]) * amount
    slope = row.get("slope", 0)
    radius = (y.float() - row.get("center", 0.0)) * slope + delta

    def chw(v):
        return torch.as_tensor(v, device="cuda").permute(2, 0, 1)[None]

    rgba, background = chw(mean), chw(bg)
    occluder = chw(pole) if pole is not None else None
    middle = chw(back_strip) if back_strip is not None else None
    total = torch.zeros_like(background[0])
    for u in corners.split(16):

        def warp(image, d, pupil=u):
            grid = (base + pupil * d) * factor - 1.0
            return F.grid_sample(
                image.expand(len(pupil), -1, -1, -1), grid, align_corners=True, padding_mode="border"
            )

        f = warp(rgba, radius[..., None] / (1 - u[..., 1:] * slope))
        b = background if delta == row["k"] else warp(background, delta - row["k"])
        if middle is not None:
            mid = warp(middle, delta - 0.5 * row["k"])
            b = mid[:, :3] + (1 - mid[:, 3:]) * b
        scene = f[:, :3] + (1 - f[:, 3:]) * b
        if occluder is not None:
            v = warp(occluder, delta + row["ro"])
            if rear_strip:
                scene = f[:, :3] + (1 - f[:, 3:]) * (v[:, :3] + (1 - v[:, 3:]) * b)
            else:
                scene = v[:, :3] + (1 - v[:, 3:]) * scene
        total += scene.sum(0)
    truth = colors(total.permute(1, 2, 0) / samples)
    return byte(srgb(sharp)), resize(truth), mean[..., 3] if behind else a


def pole_masks(occ, subject):
    from route3_ff_motion.near_probe import areas

    return {k: resize(v.astype("f")) for k, v in areas(occ[..., 3], subject).items()}


def controls(clip, row, mode):
    if mode == "predicted":
        with np.load(clip.source / "input/controls.npz") as z, np.load(clip.root / "track.npz") as p:
            target, count = background_plane(z["q"], z["focus"], p["masks"])
        anchors = clip.focus
    elif mode == "given":
        anchors = np.full(clip.n, 0.56)
        target = 0.56 - row["k"] / RADIUS
        count = 0
    else:
        raise ValueError(mode)
    path, t = pull_curve(anchors, target, 2, N - 1)
    return anchors, target, path, t, count


def method_inputs(clip, row, j, mode):
    x, m, q, _, adj = clip.frame(j)
    if mode == "given":
        with np.load(clip.root / f"frames/{j:03}.npz") as frame:
            if "control" in frame:
                d = frame["control"].astype("f") / 255
            else:
                locations = frame["ids"]
                d = np.array([0.56 - row["k"] / RADIUS, 0.56, 0.56 + row["ro"] / RADIUS], dtype="f")[locations]
        q = resize(d)
    return x, m, q, adj


def network():
    return Render(
        HOME / "kernel",
        {**NETS, "weights": PREVIOUS / "matched/net.pt"},
        ("adaptive",),
        compact=True,
        device_controls=True,
        prune=True,
    )


def images(net, clip, inputs, anchor, target, *, samples=32, gap=None):
    x, m, q, adj = inputs
    strength = clip.strength
    locked = net(x, None, None, m, q, target, adjacent=adj, strength=strength, samples=samples, scheme="split")[
        "adaptive"
    ]
    rgb, fields, _, _, lens = dense_controls(x, None, None, m, q, anchor, None, strength, True)
    focus = lens / (strength * (1 + target))
    # Keep old depths, backing, color and connectivity. Remove the silhouette
    # correction that assumes a focused subject. Shift the target lens only.
    fixed, _ = render_frame(
        rgb,
        fields,
        focus,
        m,
        None,
        samples=samples,
        scheme="split",
        backing="none",
        front_raster=net.fast,
        refine_depth=net.fast.subdivide,
    )
    frames = {"locked": locked, "fixed": colors(fixed)}
    raw = display(rgb).mul(255).round().div(255).permute(2, 0, 1)[None]
    dist = fields["distance"][None, None]
    radii = torch.as_tensor(strength * (q - anchor), device=rgb.device)[None, None]
    residual = 0.0
    for key, kw in (("hard", dict(hard=True)), ("plate", dict(extend=False)), ("learned", {})):
        scene = split_image(net.plate, raw, dist, radii, anchor, strength, **kw)
        if gap is not None:
            scene = scene._replace(gap=torch.full_like(scene.gap, gap))
        err = (observation(scene) - rgb).abs().amax().item()
        residual = max(err, residual)
        assert err < 1.0e-5
        methods = ("forward", "pull", "independent") if key == "learned" else ("forward",)
        views = transport(scene, target, samples=samples, methods=methods)
        for label, v in views.items():
            assert torch.isfinite(v).all()
            frames[key if label == "forward" else label] = colors(v)
    return frames, residual


def zones(a):
    d = distance(a > 0.5)
    parts = [np.ones_like(d, bool), abs(d) <= 8, d > 12, d < -24, (d < 0) & (d >= -8), (d > 0) & (d <= 8)]
    return {name: resize(zone.astype("f")) for name, zone in zip(REGIONS, parts, strict=True)}


def measure(views, truth, masks, previous):
    keys = list(views)
    residuals = np.stack([(view.astype("f") - truth) / 255.0 for view in views.values()])
    delta = abs(residuals - previous) if previous is not None else None
    sums = np.square(residuals).sum(-1).reshape(len(keys), -1).astype("d")
    motion = delta.sum(-1).reshape(len(keys), -1).astype("d") if delta is not None else None
    out = {}
    for name, m in masks.items():
        amount = 3 * float(m.sum(dtype="float64"))
        mse = (sums @ m.ravel()).tolist()
        row = [amount, *mse]
        if motion is not None:
            row.extend([amount, *(motion @ m.ravel()).tolist()])
        else:
            row.extend([0.0] * (1 + len(keys)))
        out[name] = row
    return out, residuals


def stats(rows, keys):
    ans = {}
    for area in rows[0]:
        total = np.sum([r[area] for r in rows], axis=0)
        residual, motion = np.split(total, 2)
        if residual[0] > 0:
            ans[area] = {
                k: [
                    float(10 * np.log10(residual[0] / max(err, 1e-12))),
                    float(v * 255 / motion[0]) if motion[0] else None,
                ]
                for k, err, v in zip(keys, residual[1:], motion[1:], strict=True)
            }
    return ans


def panel(file, x, views, truth, a, extra=None):
    mixed = abs(distance(a > 0.5)) <= 2
    v = (views["locked"].astype("f") - truth) ** 2
    z = cv2.boxFilter(v.mean(-1) * resize(mixed.astype("f")), -1, (120, 160))
    y, x0 = np.unravel_index(z.argmax(), z.shape)
    y = int(np.clip(y, 110, 466))
    x0 = int(np.clip(x0, 94, 930))
    images = [resize(x)[:, :, ::-1], truth, *views.values()]
    img = np.hstack([v[y - 110 : y + 110, x0 - 94 : x0 + 94] for v in images])
    if not file.exists():
        assert cv2.imwrite(str(file), img[:, :, ::-1])


@torch.inference_mode()
def run(net, code, mode, trial):
    out = HOME / ("trial" if trial else "study") / mode
    out.mkdir(parents=True, exist_ok=True)
    path = out / (code + ".json")
    if path.exists():
        return
    clip = Clip(code)
    row = read(clip.root / "scene.json")
    assets = load_assets(row)
    if mode in CONTROLLED:
        row["k"] = CONTROL_RADIUS
        _, disparities, anchors, _, curve, t, meta = path_specs(code, mode)
        dest, count = meta["target"], meta["n_bg"]
    else:
        anchors, dest, curve, t, count = controls(clip, row, mode)
    start = time.monotonic()
    indices = [0, 5, 10] if trial else range(N)
    rows = defaultdict(list)
    logs = []
    pinhole = []
    original = []
    baseline = []
    previous = None
    for j in indices:
        inputs = method_inputs(clip, row, j, mode)
        if mode in CONTROLLED:
            inputs = (*inputs[:2], resize(disparities[j].astype("f") / 255.0), inputs[3])
        frames, err = images(
            net,
            clip,
            inputs,
            float(anchors[j]),
            float(curve[j]),
            gap=CONTROL_RADIUS * SIZE[0] / W if mode == "planes" else None,
        )
        keys = list(frames)
        source, truth, a = ground_truth(row, assets, j, float(t[j]))
        np.testing.assert_array_equal(inputs[0], source[:, :, ::-1])
        if t[j] == 0 and mode not in CONTROLLED:
            with np.load(clip.root / f"frames/{j:03}.npz") as z:
                difference = resize(z["ref"]).astype("f") - truth
                original.append(float(np.sqrt(np.square(difference).mean())))
        if trial:
            _, gold, _ = ground_truth(row, assets, j, float(t[j]), samples=512)
            baseline.append(float(np.sqrt(np.square(gold.astype("f") - truth).mean())))
        zone = zones(a)
        sample, previous = measure(frames, truth, zone, previous)
        rows["full"].append(sample)
        phase = "start" if t[j] == 0 else "end" if t[j] == 1 else "move"
        rows[phase].append(sample)
        logs.append({"frame": j + 1, "phase": phase, "focus": float(curve[j]), "sums": sample})
        pinhole.append(err)
        if j in (0, 5, 10) and (trial or code in ("sequence-05", "sequence-12", "tilt-01", "sequence-11")):
            panel(out / f"{code}-{j + 1:02d}.png", inputs[0], frames, truth, a)
    summary = {k: stats(v, keys) for k, v in rows.items()}
    meta = {
        "keys": keys,
        "anchor_mean": float(anchors.mean()),
        "target": dest,
        "n_bg": count,
        "reference_rmse": original,
        "convergence": baseline,
        "pinhole": max(pinhole),
        "scores": summary,
        "frames": logs,
        "seconds": time.monotonic() - start,
    }
    put(path, meta)
    print(
        code,
        mode,
        round(meta["seconds"], 2),
        "s",
        round(meta["pinhole"], 8),
        np.round(original, 3),
        np.round(baseline, 3),
        "end PSNR",
        *[round(summary["end"]["full"][k][0], 2) for k in keys],
        "edge",
        *[round(summary["end"]["edge"][k][0], 2) for k in keys],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codes", nargs="*")
    parser.add_argument("--trial", action="store_true")
    parser.add_argument(
        "--mode", choices=["predicted", "given", "both", "specified", *CONTROLLED], default="both"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    net = network()
    for code in args.codes or FLAT:
        assert code in FLAT + TILT + BLOCKED
        modes = {"both": ("given", "predicted"), "specified": CONTROLLED}
        for mode in modes.get(args.mode, [args.mode]):
            run(net, code, mode, args.trial)
    print("fallback", net.fast.fallbacks, "dense retry", net.fast.dense_retries)
