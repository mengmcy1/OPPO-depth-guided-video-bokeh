"""Keep foreground colour out of the backing along the silhouette.

A pixel must satisfy I = F + (1 - a) B through the closed aperture. Where the
predicted opacity is too low, the decomposition so far kept a and solved for B,
dividing the foreground residual by a small transparency. The backing then
holds saturated foreground dots, which stay sharp when the lens focuses behind
the subject. Trust the visible backing instead: bound B by the colours seen
nearby and raise the opacity by exactly the amount that explains the pixel.
"""

from dataclasses import replace

import torch
from torch.nn import functional as F

from .aperture_renderer import srgb_to_linear
from .ff_background_match import colour_distance
from .ff_optical_gs import display
from .ff_relief import _box


def needed_opacity(raw, backing):
    """Smallest a with 0 <= raw - (1 - a) backing <= a in every channel."""
    dark = raw / backing.clamp_min(1e-9)
    light = (1 - raw) / (1 - backing).clamp_min(1e-9)
    return (1 - torch.minimum(dark, light).amin(1, keepdim=True)).clamp(0, 1)


def _range(colour, support, size):
    """Local minimum and maximum over supported pixels, and where there are any."""
    empty = torch.full_like(colour, -9.0)
    high = F.max_pool2d(torch.where(support, colour, empty), size, 1, size // 2)
    low = -F.max_pool2d(torch.where(support, -colour, empty), size, 1, size // 2)
    return low, high, (high > -1).all(1, keepdim=True)


def matting_opacity(raw, front, backing):
    """Opacity that places raw on the line between a known front and backing."""
    line = front - backing
    return ((raw - backing) * line).sum(1, keepdim=True) / line.square().sum(1, keepdim=True).clamp_min(1e-4)


def bounded_backing(scene, distance, bank=None, *, size=21, slack=0.03, clear=3.0, reach=5.0, front_slack=0.08, matting=True):
    """Edit only silhouette pixels whose backing leaves the local colour range.

    The colour moved to the front must also look like the solid subject nearby.
    Otherwise it is another object next to the silhouette, and nothing changes.
    Two pixels outside the mask and beyond, a pixel that other frames show as
    background stays there. Tracked masks often miss the last pixel or two.
    """
    raw = scene.fg + (1 - scene.alpha) * scene.bg
    shown = display(scene.bg)
    seen = (scene.alpha < 0.05) & (distance < -clear)
    low, high, known = _range(shown, seen, size)
    bounded = torch.maximum(torch.minimum(shown, high + slack), low - slack).clamp(0, 1)
    backing = srgb_to_linear(bounded)
    solid = (scene.alpha > 0.95) & (distance > 1.5)
    alpha = torch.maximum(scene.alpha, needed_opacity(raw, backing))
    if matting:
        # The smallest valid opacity leaves a saturated front. Use the subject's own colour.
        total = _box(solid.float(), size)
        subject = _box(raw * solid, size) / total.clamp_min(1e-5)
        solved = matting_opacity(raw, subject, backing).clamp(0, 1)
        alpha = torch.where(total > 1e-4, torch.maximum(alpha, solved), alpha)
    front = raw - (1 - alpha) * backing
    edit = known & ~seen & ((bounded - shown).abs().amax(1, keepdim=True) > 1e-4)
    if front_slack is not None:
        low, high, known = _range(display(raw), solid, size)
        colour = display((front / alpha.clamp_min(1e-4)).clamp(0, 1))
        alike = ((colour >= low - front_slack) & (colour <= high + front_slack)).all(1, keepdim=True)
        edit = edit & known & alike & (distance.abs() < reach)
    if bank is not None:
        # One chance match covers a whole search disc. Ask for most of a larger window.
        found = _box((colour_distance(display(raw), bank) < 0.05).float(), 11) > 0.6
        edit = edit & ~((distance < -2) & found)
    return replace(
        scene,
        fg=torch.where(edit, front, scene.fg),
        bg=torch.where(edit, backing, scene.bg),
        alpha=torch.where(edit, alpha, scene.alpha),
    )
