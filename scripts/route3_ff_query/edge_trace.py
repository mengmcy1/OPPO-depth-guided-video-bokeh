"""Replay the DAVIS lens examples and separate four Query edits at the same pupil.

The four independent switches are alpha (bit 0), proposed backing before
feasibility (bit 1), layer depths (bit 2) and GS controls (bit 3). Recompute
premultiplication for every combination so the central RGB stays fixed.
No labels enter the reconstruction. Store only aligned diagnostic crops.
"""
import argparse
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from src.aperture_renderer import srgb_to_linear
from src.ff_alpha import distance
from src.ff_optical_gs import display, unpack
from src.ff_quadrature import pupil
from src.ff_query_flow import stream_banks
from src.ff_query_inference import decode, layers, predict
from src.ff_query_observations import sensor_channels
from src.ff_shutter import donor, feasible
from src.ff_video_models import load_raft

from .cover_eval import prepare_real
from .motion_replay import Models
from .motion_variants import store_arrays

CODES = ("blackswan", "goat")


def window(code, mask):
    """Keep the top of the animal in frame. Offsets are independent of the edits."""
    yy, xx = np.where(mask)
    y = int(yy.min())
    x = int(np.median(xx[yy < y + 22]))
    if code == "blackswan":
        left, top, w, h = x - 104, y - 38, 236, 322
    elif code == "goat":
        left, top, w, h = x - 168, y - 40, 256, 160
    else:
        raise ValueError(code)
    if left < 0 or top < 0 or left + w > mask.shape[1] or top + h > mask.shape[0]:
        raise ValueError("Inspection crop is outside the frame")
    return (slice(top, top + h), slice(left, left + w)), (x, y, left, top)


def crossed(base, proposal, preferred, bits):
    """Separate actual alpha and colour interventions under the same constraints."""
    if not 0 <= bits < 16:
        raise ValueError(bits)
    if bits & 3 == 0:
        scene = base
    elif bits & 3 == 3:
        scene = proposal
    else:
        alpha = proposal.alpha if bits & 1 else base.alpha
        color = preferred if bits & 2 else base.bg
        bg, fg = feasible(base.pinhole(), color, alpha)
        active = proposal.use[:, :1] > 0
        scene = replace(base, fg=torch.where(active, fg, base.fg),
                        bg=torch.where(active, bg, base.bg), alpha=alpha)
    return replace(scene, d=proposal.d if bits & 4 else base.d,
                   gs=proposal.gs if bits & 8 else base.gs)


def remove_outside(scene, mask):
    """Extreme diagnostic only. Assign outer pixels to the rear with unchanged RGB."""
    return replace(scene, alpha=scene.alpha.masked_fill(mask, 0),
                   fg=scene.fg.masked_fill(mask, 0),
                   bg=torch.where(mask, scene.pinhole(), scene.bg))


def restrict_growth(base, proposal, preferred, dist):
    """One-sided intervention. Do not suppress negative corrections at thin structures.

    Use only the predicted track. The one-to-three pixel transition avoids a binary
    cut. As with the other arms the central observation must still reconstruct.
    """
    t = ((-dist - 1) / 2).clamp(0, 1)
    veto = t.square() * (3 - 2 * t)
    alpha = torch.lerp(proposal.alpha, torch.minimum(base.alpha, proposal.alpha), veto)
    changed = alpha < proposal.alpha
    # The third layer, when present, will be applied after the edited pair.
    observed_pair = base.fg + (1 - base.alpha) * base.bg
    bg, fg = feasible(observed_pair, preferred, alpha)
    return replace(proposal, alpha=alpha, bg=torch.where(changed, bg, proposal.bg),
                   fg=torch.where(changed, fg, proposal.fg))


def read_query(net, base, x, bank):
    """Recover the unprojected colour and the two alpha terms before clipping."""
    captured = []
    hook = net.fuse[-1].register_forward_hook(lambda mod, args, out: captured.append(out))
    try:
        proposal, logits = net(base, x, bank)
    finally:
        hook.remove()
    residual = captured[0].float()
    p = base.alpha
    obs = base.fg + (1 - base.alpha) * base.bg
    dist = unpack(x)[2]
    prob = logits.softmax(1)[:, :8, None]
    weights = prob / prob.sum(1, keepdim=True).clamp_min(1e-7)
    alt = (weights * srgb_to_linear(bank[:, :, :3].float() / 255)).sum(1)
    preferred = torch.lerp(base.bg, alt, proposal.use[:, 1:2])
    front, _ = donor(obs, dist > 4, 25)
    diff = front - alt
    ls = (((obs - alt) * diff).sum(1, keepdim=True) + 0.004 * p) / (
        diff.square().sum(1, keepdim=True) + 0.004
    )
    trust = proposal.use[:, :1] * (1 - (dist.abs() - 8).clamp(0, 10) / 10)
    learned = trust * 0.24 * residual[:, 1:2].tanh()
    fit = trust * 0.5 * residual[:, 2:3].sigmoid() * (ls.clamp(0, 1) - p)
    torch.testing.assert_close((p + learned + fit).clamp(0, 1), proposal.alpha, atol=2e-6, rtol=1e-5)
    return proposal, preferred, dict(fit=fit, learned=learned, candidate=alt,
                                     available=proposal.use[:, :1], blend=proposal.use[:, 1:2])


def as_array(v, crop):
    a = v[0].permute(1, 2, 0)[crop].contiguous().cpu().numpy()
    return a[..., 0] if v.shape[1] == 1 else a


def frame(args, code, j, rgb, camera, net, bank, disk):
    mask = camera.masks[j]
    roi, box = window(code, mask)
    dist = distance(mask)
    source = np.concatenate(sensor_channels(rgb, mask, camera.z[j]), 2)
    x = torch.as_tensor(source, device="cuda").permute(2, 0, 1)[None]
    image = predict(net.plate, rgb[:, :, ::-1].copy(), mask, camera.guide[j],
                    float(camera.anchors[j]), camera.radius)
    base = layers(image, radius=camera.radius)
    on, wanted, signals = read_query(net.query, base, x, bank)
    if args.guard_only:
        path = args.out / "crops" / code / f"{j+1:02}.npz"
        with np.load(path) as saved:
            np.testing.assert_array_equal(saved["box"], box)
            for name, value in (("alpha0", base.alpha), ("alpha1", on.alpha), ("preferred", wanted)):
                np.testing.assert_array_equal(as_array(value, roi), saved[name])
        guard = restrict_growth(base, on, wanted, torch.as_tensor(dist, device="cuda")[None, None])
        pin = decode(guard, 0, disk[:1], "adaptive", True, radius=0)
        np.testing.assert_array_equal(pin, rgb)
        pic = decode(guard, 0, disk, "adaptive", True, radius=camera.radius)
        with np.load(args.archive / "davis" / code / f"{j:05}.npz") as saved:
            original = saved["off"] + saved["on"]
        diff = np.abs(pic.astype('i2') - original.astype('i2')).max(axis=2)
        front, mass = donor(base.pinhole(), unpack(x)[2] > 4, 25)
        changed = ((dist >= 3) & (diff > 1)).sum()
        return dict(v18=pic[roi].copy(), alpha18=as_array(guard.alpha, roi),
                    local_foreground=as_array(front, roi), support=as_array(mass, roi),
                    full_change=np.array([diff.size, (diff > 0).sum(), (diff > 5).sum(), changed,
                                          (dist >= 3).sum(), int(diff.max())]))
    fixed = net.query(base, x, bank, mode="fixed_coverage")[0]
    check = crossed(base, on, wanted, 14)
    for k in ("fg", "bg", "alpha", "d", "gs"):
        torch.testing.assert_close(getattr(check, k), getattr(fixed, k), rtol=1e-6, atol=1e-6)
    outside = torch.as_tensor(dist < -2, device="cuda")[None, None]
    y = dict(box=np.array(box), raw=rgb[roi], dist=dist[roi], sharp=mask[roi])
    for key, field in dict(alpha0=base.alpha, alpha1=on.alpha, bg0=base.bg, bg1=on.bg, preferred=wanted,
                           radius0=camera.radius * (base.d - 1), radius1=camera.radius * (on.d - 1),
                           **signals).items():
        y[key] = as_array(field, roi)
    with np.load(args.archive / "davis" / code / f"{j:05}.npz") as saved:
        off = saved["off"]
        original = {0: off, 15: off + saved["on"], 14: off + saved["fixed_coverage"]}
    with np.load(args.archive / "real-matched" / code / f"{j:05}.npz") as saved:
        np.testing.assert_array_equal(original[15], saved["off"] + saved["recovered"])
    for i in range(18):
        scene = crossed(base, on, wanted, i) if i < 16 else remove_outside((base, on)[i - 16], outside)
        pin = (display(scene.pinhole()[0].permute(1, 2, 0)) * 255 + 0.5).byte().cpu().numpy()
        np.testing.assert_array_equal(pin, rgb, err_msg=f"pinhole {code} {j} {i}")
        pic = decode(scene, 0, disk, "adaptive", True, radius=camera.radius)
        if i in original:
            np.testing.assert_array_equal(pic, original[i], err_msg=f"replay {code} {j} {i}")
        y[f"v{i}"] = pic[roi].copy()
        if j == 12 and i in (0, 14, 15, 16, 17):
            for label, scale in (("half", 0.5), ("large", 1.5)):
                pic = decode(scene, 0, disk, "adaptive", True, radius=camera.radius * scale)
                y[f"{label}{i}"] = pic[roi].copy()
    return y


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    net = Models()
    raft, transform = load_raft()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    for code in args.clips:
        start = time.monotonic()
        rgb, camera, tag, _ = prepare_real(args, code)
        if camera.blocker:
            raise ValueError("Two-layer replay only")
        print(code, tag, camera.radius, flush=True)
        for j, bank in stream_banks(rgb, camera.q, camera.masks, raft, transform, compact=True):
            path = args.out / ("guard" if args.guard_only else "crops") / code / f"{j+1:02}.npz"
            if path.exists() or (args.frames and j+1 not in args.frames):
                continue
            data = frame(args, code, j, rgb[j], camera, net, bank, disk)
            store_arrays(path, data)
            print(code, j + 1, round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "archive", "source", "guard", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--clips", nargs="+", choices=CODES, default=CODES)
    p.add_argument("--frames", type=int, nargs="+")
    p.add_argument("--guard-only", action="store_true", help="Run a diagnostic after the default replay")
    run(p.parse_args())
