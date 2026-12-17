"""Optional layer decisions for *untracked* steps in the fixed-focus camera.

Only the existing color-based reassignment can introduce a floating front
component here. Do not clean up the tracking mask or the disparity image.
"""

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .aperture_renderer import linear_to_srgb, srgb_to_linear
from .ff_defocus import smooth


def isolated(front, eligible):
    """Find 8-connected islands at most 2 by 2, entirely proposed by colour.

    A long thin line, a connection even on the diagonal, or one depth-supported
    member protects an entire component. Foreground at the image border may
    continue outside the frame, so leave that case alone too.
    """
    if front.shape != eligible.shape or front.ndim != 2 or front.dtype != bool or eligible.dtype != bool:
        raise ValueError("Expected aligned binary foreground and eligibility maps")
    _, labels, stats, _ = cv2.connectedComponentsWithStats(front.astype(np.uint8), connectivity=8)
    x, y, w, h, _ = stats.T
    keep = (x > 0) & (y > 0) & (x + w < front.shape[1]) & (y + h < front.shape[0])
    remove = keep & (w <= 2) & (h <= 2)
    remove[0] = False
    remove[labels[front & ~eligible]] = False
    return remove[labels]


def compact_proposals(eligible):
    """Remove small *changes of layer*, including those attached to a rock.

    Consider the set of colour-driven overrides separately from the original
    foreground. One 7x7 donor footprint is the area cap. Longer connected
    structures and corrections truncated by the sensor boundary survive.
    """
    _, labels, stats, _ = cv2.connectedComponentsWithStats(eligible.astype(np.uint8), connectivity=8)
    x, y, w, h, size = stats.T
    inside = (x > 0) & (y > 0) & (x + w < eligible.shape[1]) & (y + h < eligible.shape[0])
    reject = inside & (size <= 49)
    reject[0] = False
    return reject[labels]


def integrate_boundary(image, front, reliable):
    """Exchange radiance *only* across a resolved in-focus step within 1px.

    The separable [1,6,1]/8 footprint has variance 0.25 px² per axis.
    The exchange uses symmetric pair weights, preserving linear energy and
    leaving both interiors alone. No screen-space convolution of the subject.
    """
    mass = torch.stack((front, ~front)).to(image.dtype) * reliable
    layers = torch.cat((image.movedim(-1, 0), torch.ones_like(image[..., 0])[None]))[None]
    packed = mass[:, None] * layers
    v = image.new_tensor([1.0, 6.0, 1.0]) / 8
    kernel = torch.outer(v, v)[None, None].expand(4, 1, 3, 3).contiguous()
    weighted = F.conv2d(packed, kernel, padding=1, groups=4)
    opposite = torch.where(front[None], weighted[1], weighted[0])
    delta = opposite[:3].movedim(0, -1) - image * opposite[3, ..., None]
    return image + delta * reliable[..., None]


def proposals(alpha, prior, edited, nr, fr, coc, mode="guarded"):
    """Reject compact colour overrides, keeping coherent displaced edges.

    Broad and strict sets are evaluated together. Only assignments with
    weak depth support are eligible. Assignments without decisive colour
    are used to link a long sloping edge across the discrete pixel grid.
    """
    promoted = edited & (alpha > 0.5)
    supported = prior > 0.5
    broad = edited & (alpha > 0.45) & (prior < 0.5)
    core = promoted & (prior <= 0.25)
    front = supported | promoted
    votes = F.avg_pool2d(front.float()[None, None], 7, 1, 3, count_include_pad=False)[0, 0]
    reach = F.max_pool2d(coc[None, None], 3, 1, 1)[0, 0]
    detached = (votes < 0.5) | (reach < (nr + fr) * 0.5)
    # Both connected-component tests and the final residual-island check
    # need labels. Transfer the binary maps to OpenCV together.
    wide, tight, weak, near, anchor, changed = (
        torch.stack((broad, core, detached, promoted, supported, edited)).cpu().numpy()
    )
    rejected = compact_proposals(wide) & tight
    if mode != "linked":
        rejected |= compact_proposals(tight) & weak
    if mode not in {"linked", "supported"}:
        resolved = np.where(changed, near & ~rejected, anchor)
        rejected |= isolated(resolved, near & ~anchor)
    return torch.as_tensor(rejected, device=alpha.device)


class StepFilter:
    """One instance per frame, to share layer decisions with the lens output."""

    integrate = True
    respect_coverage = True
    selection = staticmethod(proposals)

    def __init__(self):
        self.data = None

    def __call__(self, *, alpha, prior, edited, nr, fr, coc, rgb, fcol):
        drop = self.selection(alpha, prior, edited, nr, fr, coc)
        # Keep the input radiance, but render the point with the far depth.
        corrected = torch.where(drop, 0.0, alpha)
        self.data = dict(
            alpha=corrected,
            prior=prior,
            edited=edited,
            nr=nr,
            fr=fr,
            drop=drop,
            original=alpha,
            coc=coc,
            rgb=rgb,
            fcol=fcol,
        )
        return corrected

    def composite(self, rendered, rear):
        """Optional mixed coverage along the very edge of an in-focus step.

        Both inputs are HWC display sRGB in [0,1]. Only replace mixed pixels at
        a boundary between two actual layer assignments. Keep the measured
        pinhole colour minus the estimated *sharp* background contribution,
        then let the aperture-integrated background show through the remainder.
        """
        if self.data is None:
            return rendered
        a = self.data
        layer = torch.where(a["edited"], a["alpha"] > 0.5, a["prior"] > 0.5)
        binary = layer.float()[None, None]
        hi = F.max_pool2d(binary, 3, 1, 1)
        lo = -F.max_pool2d(-binary, 3, 1, 1)
        band = ((hi - lo) > 0)[0, 0] & a["edited"] & ~a["drop"]
        reliability = smooth((1.25 - a["nr"].abs()) / 0.75) * smooth((-a["fr"] - 2) / 2)
        w = reliability.clone()
        w *= smooth((a["prior"] - 0.03) / 0.2) * smooth((a["alpha"] - 0.02) / 0.18)
        w *= smooth((1 - a["alpha"]) / 0.18)
        w = torch.where(band, w, 0.0)
        alpha = a["alpha"][..., None]
        pm = torch.minimum((a["rgb"] - (1 - alpha) * a["fcol"]).clamp_min(0), alpha)
        approx = pm + (1 - alpha) * srgb_to_linear(rear)
        linear = torch.lerp(srgb_to_linear(rendered), approx, w[..., None])
        keep = w > 0
        if self.integrate:
            available = reliability * a["edited"]
            if self.respect_coverage:
                # A measured mixed edge already includes sensor integration.
                available *= 1 - w
            linear = integrate_boundary(linear, layer, available)
            keep |= (hi[0, 0] > lo[0, 0]) & (reliability > 0) & a["edited"]
        value = linear_to_srgb(linear.clamp(0, 1))
        return torch.where(keep[..., None], value, rendered)
