"""Shared inference steps for the motion Query and the original rack-focus scripts."""

from dataclasses import replace

import cv2
import numpy as np
import torch

from .ff_alpha import distance
from .ff_optical_gs import Layers
from .ff_query_surfaces import render
from .ff_rack import display, split_image

SIZE = (1024, 576)
# The original unit aperture is 8 px on the 1280-wide control grid.
RADIUS = 8.0 * SIZE[0] / 1280


def resize(x):
    return cv2.resize(x, SIZE, interpolation=cv2.INTER_AREA)


def colors(x):
    return (display(x) * 255 + 0.5).byte().cpu().numpy()


def restore(net, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    return net.eval().to("cuda", memory_format=torch.channels_last)


def predict(net, bgr, mask, q, anchor, strength, *, flat_radius=None, blocker=None):
    """No destination plane or aperture involved in reconstruction."""
    raw = (
        torch.as_tensor(np.ascontiguousarray(bgr[:, :, ::-1]), device="cuda").float().permute(2, 0, 1)[None]
        / 255.0
    )
    dist = torch.as_tensor(distance(mask), device="cuda")[None, None].clamp(-120, 120)
    if flat_radius is None:
        value = torch.as_tensor(q, device="cuda", dtype=torch.float32)[None, None]
        signed = strength * (value - anchor)
    else:
        signed = torch.zeros_like(dist)
    scene = split_image(net, raw, dist, signed, anchor, strength, extend=False)
    if blocker is not None:
        from src.ff_rack_near import add_near

        if flat_radius is not None:
            raise ValueError("Cannot infer occlusion order from a flat portrait")
        track = torch.as_tensor(mask, device="cuda").float()[None, None]
        scene = add_near(scene, blocker, raw, track, signed)
    if flat_radius is not None:
        scene = scene._replace(gap=torch.full_like(scene.gap, flat_radius))
    return scene


def filtered(layers, amount, disk, radius=RADIUS):
    from src.ff_pupil import prefilter

    def smooth(v, idx):
        r = radius * (layers.d[0, idx] + amount - 1)
        return prefilter(v[0].permute(1, 2, 0), r, len(disk), 1.35).permute(2, 0, 1)[None]

    rgba = smooth(torch.cat([layers.fg, layers.alpha], 1), 0)
    top = layers.blocker
    if top is not None:
        color, depth = top
        filt = prefilter(color.permute(1, 2, 0), radius * (depth + amount - 1), len(disk), 1.35)
        top = (filt.permute(2, 0, 1), depth)
    return replace(layers, fg=rgba[:, :3], alpha=rgba[:, 3:], bg=smooth(layers.bg, 1), blocker=top)


def layers(scene, radius=RADIUS):
    a = scene.foreground.permute(2, 0, 1)[None]
    d = torch.stack([torch.ones_like(scene.gap), 1 - scene.gap / radius])[None]
    gs = d.new_zeros(1, 12, *d.shape[-2:])
    gs[:, 5::6] = -1.0
    top = None
    if scene.blocker is not None:
        top = (scene.blocker.rgba.permute(2, 0, 1), 1 + scene.blocker.lead / radius)
    return Layers(
        a[:, :3], scene.backing.permute(2, 0, 1)[None], a[:, 3:4], d, gs, torch.zeros_like(d), top
    )


def decode(out, amount, disk, method, filtered_output, radius=RADIUS):
    active = filtered(out, amount, disk, radius=radius) if filtered_output else out
    cmd = out.d.new_tensor([[1.0 - amount, radius]])
    im = render(active, cmd, disk, base_mode=method, chunk=8)
    if not torch.isfinite(im).all():
        raise FloatingPointError("invalid radiance")
    return colors(im[0].permute(1, 2, 0))
