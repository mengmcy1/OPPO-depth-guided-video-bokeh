"""Remove in-between depths at the steps of the backing surface.

Resizing and network smoothing leave pixels whose depth lies halfway between
two surfaces. They belong to neither, so they come into focus alone when the
lens passes that depth and draw a thin bright line along the step. Give them
the depth of the nearer surface, whose colour they carry.
"""

from dataclasses import replace

import torch
from torch.nn import functional as F


def settle(d, unit, *, window=5, jump=1.5, share=0.15, rounds=2):
    """unit is the blur radius in pixels for a depth difference of one.

    A pixel moves when its window spans more than jump pixels of blur and it is
    itself more than share of the way from the far to the near side.
    """
    for _ in range(rounds):
        near = F.max_pool2d(d, window, 1, window // 2)
        far = -F.max_pool2d(-d, window, 1, window // 2)
        gap = near - far
        between = (gap * unit > jump) & (d - far > share * gap)
        d = torch.where(between, near, d)
    return d


def settle_backing(scene, unit, **options):
    return replace(scene, d=torch.cat([scene.d[:, :1], settle(scene.d[:, 1:], unit, **options)], 1))
