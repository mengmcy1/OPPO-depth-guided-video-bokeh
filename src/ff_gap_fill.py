"""What shows through when two depths of the backing move apart.

With the lens focused between a near and a far part of the backing, both move
in opposite directions across the pupil and a gap opens at their border. The
gap was filled by looking up each pixel at its own depth. That swaps the two
colours at the border, always at the same place, and leaves a sharp outline.
Behind the near part lies the continued far part. Extend it a little under the
border and look up gaps there.
"""

from dataclasses import replace

import torch
from torch.nn import functional as F

from .ff_relief import _box


def far_side(texture, d, *, reach=20, share=0.35, jump=0.05):
    """Colours and depth of the farthest nearby surface. texture is C x H x W, d is H x W."""
    size = 2 * int(reach) + 1

    def pool(v):
        # Separable, as the windows are large.
        v = F.max_pool2d(v, (1, size), 1, (0, size // 2))
        return F.max_pool2d(v, (size, 1), 1, (size // 2, 0))

    x = d[None, None]
    near, far = pool(x), -pool(-x)
    # A near object cut by the frame continues outside it. Leave the border as it was.
    inner = torch.zeros_like(x)
    inner[..., size // 2 : -(size // 2), size // 2 : -(size // 2)] = 1
    step = (near - far > jump).float() * inner
    member = 1 - step * (x - far > share * (near - far)).float()
    # Only far pixels beside a step may lend their colour, never the near interior.
    lend = member * step
    source = texture[None] * lend
    out, missing = texture[None] * member, 1 - member
    for k in (5, 13, size):
        total = _box(lend, k)
        fill = _box(source, k) / total.clamp_min(1e-6)
        ready = missing * (total > 1e-3)
        out = torch.where(ready > 0, fill, out)
        missing = missing * (1 - ready)
    out = torch.where(missing > 0, texture[None], out)
    # The depth of the far members nearby, not one distant minimum.
    total = _box(lend, size)
    level = _box(x * lend, size) / total.clamp_min(1e-6)
    level = torch.where(member > 0, x, torch.where(total > 1e-3, torch.minimum(level, x), x))
    return out[0], level[0, 0]


def fill_gaps(scene, *, reach=20):
    """Attach the continued far side once. It serves every focus and aperture up to reach pixels."""
    return replace(scene, far=far_side(scene.bg[0], scene.d[0, 1], reach=reach))
