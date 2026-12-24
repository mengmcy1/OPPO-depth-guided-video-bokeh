"""Does the picture show the background that other frames measured at this place?"""

import torch
from torch.nn import functional as F


def colour_distance(shown, bank, *, shift=3):
    """Smallest colour difference to any retrieved background within shift pixels.

    shown is display RGB. bank is B x K x C x H x W in bytes, RGB first and
    availability in channel 5. The search absorbs a small error of the flow.
    Grass next to an arm finds itself in another frame. Hair in front of the
    grass does not. Unobserved places are far from everything.
    """
    colour, valid = bank[:, :, :3].float() / 255, bank[:, :, 5:6].float() > 0
    colour = torch.where(valid, colour, torch.full_like(colour, 9.0))
    best = torch.full_like(shown[:, :1], 9.0)
    for y in range(-shift, shift + 1):
        for x in range(-shift, shift + 1):
            if x * x + y * y <= (shift + 0.5) ** 2:
                moved = torch.roll(colour, (y, x), (-2, -1))
                best = torch.minimum(best, (moved - shown[:, None]).abs().amax(2, keepdim=True).amin(1))
    return best


def credible(shown, bank, distance, *, limit=0.11, around=60, clear=3.0):
    """Which retrieved backgrounds agree with the picture where the background is visible.

    What lies behind the subject cannot be checked directly. Around the subject
    it can. When a fast pan breaks the flow, a candidate shows unrelated pieces
    there, and its hidden part is no better. One decision per candidate, so no
    border between accepted and rejected parts appears. Returns B x K x 1 x 1 x 1.
    """
    colour, valid = bank[:, :, :3].float() / 255, (bank[:, :, 5:6] > 0).float()
    error = torch.full_like(valid, 9.0)
    for y, x in ((0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)):
        moved = torch.roll(colour, (y, x), (-2, -1))
        error = torch.minimum(error, (moved - shown[:, None]).abs().mean(2, keepdim=True))
    size = 2 * around + 1
    near = F.max_pool2d((distance > 0).float(), (1, size), 1, (0, around))
    near = F.max_pool2d(near, (size, 1), 1, (around, 0))
    seen = (near * (distance < -clear))[:, None] * valid
    mean = (error.clamp(max=1) * seen).sum((-3, -2, -1), keepdim=True) / seen.sum((-3, -2, -1), keepdim=True).clamp_min(1)
    # With nothing visible to compare, there is no reason to reject.
    return ((mean < limit) | (seen.sum((-3, -2, -1), keepdim=True) < 50)).float()
