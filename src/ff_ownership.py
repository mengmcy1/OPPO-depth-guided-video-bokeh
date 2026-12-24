"""Which pixels belong to the front Gaussians, given a tracked mask and the video depth.

A tracked mask fills the gaps of wheels and shelves, thickens wires and drops
thin parts. Anything filled in stays sharp with the subject, anything dropped
stays sharp with the backing. The depth prior usually separates both. Predict a
correction to the mask from colour, depth and the mask itself.

The result is again one binary mask, so the remaining video path is unchanged.
"""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .ff_query_surfaces import conv
from .ff_relief import _box

SCALES = (9, 33)


def cues(rgb, v, distance):
    """v is the calibrated disparity, 0 on the subject and about -1 on the backing."""
    v = v.clamp(-2, 2)
    inside = (distance > 0).float()
    high, low = F.max_pool2d(v, 9, 1, 4), -F.max_pool2d(-v, 9, 1, 4)
    out = [2 * rgb - 1, inside, (distance / 4).clamp(-1, 1), (distance / 32).clamp(-1, 1), v, high - v, v - low]
    for k in SCALES:
        for w in (inside, 1 - inside):
            total = _box(w, k)
            out += [torch.where(total > 1e-4, v - _box(v * w, k) / total.clamp_min(1e-5), torch.zeros_like(v))]
    return torch.cat(out, 1)


class OwnershipNet(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.enter = conv(9 + 2 * len(SCALES), width)
        self.fine = conv(width, width)
        self.down1 = conv(width, 48, 2)
        self.down2 = nn.Sequential(conv(48, 64, 2), conv(64, 64, 2), conv(64, 64, 4), conv(64, 64))
        self.up1 = conv(112, 48)
        self.up0 = conv(48 + width, width)
        self.head = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, rgb, v, distance):
        def pool(a):
            return F.avg_pool2d(a, 2, ceil_mode=True)

        def cat(a, b):
            return torch.cat([a, F.interpolate(b, a.shape[-2:], mode="bilinear", align_corners=False)], 1)

        x = cues(rgb, v, distance).contiguous(memory_format=torch.channels_last)
        a = self.fine(self.enter(x))
        b = self.down1(pool(a))
        y = self.head(self.up0(cat(a, self.up1(cat(b, self.down2(pool(b)))))))
        # Start from the given mask. A confident interior needs strong evidence to change.
        return y.float() + distance.clamp(-3, 3)


def evidence(v, distance, size=65, contrast=0.25):
    """Where the depth itself allows a pixel to leave or to join the subject.

    Compare it with the local levels of the subject and the backing. Without a
    local step between them the depth says nothing and the given mask stays.
    """
    inside = (distance > 0).float()
    outside = 1 - inside
    level = []
    for w in (inside, outside):
        total = _box(w, size)
        whole = (v * w).sum((-2, -1), keepdim=True) / w.sum((-2, -1), keepdim=True).clamp_min(1)
        level.append(torch.where(total > 0.01, _box(v * w, size) / total.clamp_min(1e-5), whole))
    gap = level[0] - level[1]
    place = (v - level[1]) / gap.clamp_min(1e-3)
    clear = gap > contrast
    return clear & (place < 0.5), clear & (place > 0.5) & (place < 2)


def solid(change, r=1):
    """Drop changes thinner than 2r+1 pixels. The plate network already owns the soft rim."""
    k = 2 * r + 1
    core = -F.max_pool2d(-F.pad(change.float(), (r, r, r, r)), k, 1)
    return (F.max_pool2d(core, k + 2, 1, r + 1) > 0) & change


def attached(added, distance, factor=1):
    """Keep additions that grow out of the subject. Drop islands and mere rims."""
    new = added[0, 0].cpu().numpy()
    if not new.any():
        return added
    far = distance[0, 0].cpu().numpy() < -1.5 * factor
    count, label = cv2.connectedComponents(new.astype("uint8"), connectivity=8)
    size = np.bincount(label.ravel(), minlength=count)
    beyond = np.bincount(label[far], minlength=count)
    keep = (beyond < size) & (beyond > 0.3 * size)
    keep[0] = False
    return torch.as_tensor(keep[label], device=added.device)[None, None]


def enclosed(gone, distance):
    """Keep removals that open a gap inside the subject and leave its outline alone."""
    new = gone[0, 0].cpu().numpy()
    if not new.any():
        return gone
    outside = (distance[0, 0].cpu().numpy() <= 0).astype("uint8")
    count, label = cv2.connectedComponents(np.pad(outside, 1, constant_values=1), connectivity=8)
    open_air = (label == label[0, 0])[1:-1, 1:-1].astype("uint8")
    near = cv2.dilate(open_air, np.ones((3, 3), "uint8")) > 0
    count, label = cv2.connectedComponents(new.astype("uint8"), connectivity=8)
    keep = np.bincount(label[near], minlength=count) == 0
    keep[0] = False
    return torch.as_tensor(keep[label], device=gone.device)[None, None]


@torch.inference_mode()
def refine(net, rgb, v, distance, *, factor=1, guard=True, gaps=True):
    """Corrected binary mask. factor=2 runs the 1024-pixel video at the 512-pixel training scale.

    gaps only opens holes enclosed by the subject. On real clips, free additions
    pull in riders, fences or water that nobody selected, and outline cuts follow
    depth errors, so both stay off by default.
    """

    def small(a):
        return F.avg_pool2d(a, factor) if factor > 1 else a

    def large(a):
        return F.interpolate(a, distance.shape[-2:], mode="bilinear", align_corners=False) if factor > 1 else a

    near = small(distance) / factor
    change = net(small(rgb), small(v), near) - near.clamp(-3, 3)
    new = large(change) + (distance / factor).clamp(-3, 3) > 0
    if guard:
        old = distance > 0
        leave, join = [large(a.float()) > 0.5 for a in evidence(small(v), near)]
        gone = solid(old & ~new & leave, factor)
        if gaps:
            return old & ~enclosed(gone, distance)
        new = (old & ~gone) | attached(~old & new & join, distance, factor)
    return new
