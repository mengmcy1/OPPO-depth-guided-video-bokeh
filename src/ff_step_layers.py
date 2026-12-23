"""Local split of a discontinuity *within* an untracked background sheet.

All depth tests use a fixed reference pupil, never the active lens control.
The ordered local surfaces have the same optical renderer as the original
scene. A support mask limits their use to untracked, well-separated steps.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .aperture_renderer import srgb_to_linear
from .ff_defocus import box, smooth
from .ff_depth_step import features, peak, span
from .ff_optical_gs import Layers
from .ff_query_inference import filtered
from .ff_query_surfaces import render
from .ff_shutter import feasible


def extend(mask):
    if not mask.any():
        raise ValueError("Missing support")
    distance, labels = cv2.distanceTransformWithLabels(
        (~mask).astype("uint8"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    lookup = np.zeros(int(labels.max()) + 1, dtype="int32")
    lookup[labels[mask]] = np.flatnonzero(mask)
    return distance, lookup[labels]


def coherent(mask, minimum=12):
    _, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= minimum
    keep[0] = False
    return keep[lab]


def directed(pairs, elevation):
    """Project confident pair scores to the two adjacent pixels, matching signed jumps."""
    probs = pairs.softmax(2)
    supported = []
    for i, axis in enumerate((-1, -2)):
        end = torch.roll(elevation, -3, axis)
        start = torch.roll(elevation, 2, axis)
        score = torch.where(start > end, probs[:, i, 1:2], probs[:, i, 2:3])
        score = score * smooth(((start - end).abs() - 1.0) / 1.5)
        score.narrow(axis, 0, 2).zero_()
        score.narrow(axis, score.size(axis) - 3, 3).zero_()
        supported.extend([score, score.roll(1, axis)])
    return torch.stack(supported).amax(0)


@dataclass
class Proposal:
    rgb: torch.Tensor
    near: torch.Tensor
    far: torch.Tensor
    radius: float
    plate: torch.Tensor
    support: torch.Tensor
    far_seed: torch.Tensor
    mattes: dict
    evidence: torch.Tensor
    distance: torch.Tensor
    # True on ordered depth steps, independently of the learned acceptance.
    edge: torch.Tensor
    learned: torch.Tensor
    envelope: torch.Tensor
    jump: torch.Tensor

    def footprint_support(self, radius):
        """The affected band expands at large aperture. Keep the same scene."""
        factor = max(1.0, float(radius) / self.radius)
        if factor == 1.0:
            return self.support
        return self.envelope * smooth((self.jump * factor + 4.0 - self.distance) / 4.0)

    def surfaces(self, key, plate=None):
        matte = self.mattes[key]
        rear, fg = feasible(self.rgb, self.plate if plate is None else plate, matte)
        d = 1 + torch.cat((self.near, self.far), 1) / self.radius
        params = self.rgb.new_zeros(1, 12, *self.rgb.shape[-2:])
        params[:, 5::6] = -1.0
        return Layers(fg, rear, matte, d, params, torch.zeros_like(d))


def propose(rgb, height, excluded, unit, model, *, verifier=None, crossing=False):
    """One prediction per frame, RGB in [0,1], B=1. No labels, crops or ATB.

    The optional second pass fits a gap straddling the nominal subject
    plane. Both surfaces are substantially out of focus. Controls remain
    fixed on a rack focus or aperture sweep.
    """
    if len(rgb) != 1 or excluded.shape != height.shape or unit <= 0:
        raise ValueError("Expected one aligned view")
    ctx = features(rgb, height)
    logits, pairs = model(ctx)
    inferred = logits.sigmoid()
    score = directed(pairs, height)

    def to_np(x):
        return x[0, 0].detach().cpu().numpy()

    def to_dev(x):
        return torch.as_tensor(x, device=height.device)[None, None]

    # A large range alone also selects a tilted plane. Require a localized jump
    # with stable depth observed on both sides, then reject short segments.
    core = (span(height, 3) < 1.1) & ~excluded
    high = core & (ctx.depth_fraction > 0.82) & (ctx.width > 2.5)
    low = core & (ctx.depth_fraction < 0.18) & (ctx.width > 2.5)
    if not (high.any() and low.any()):
        return None
    dn, ix = extend(to_np(high))
    df, iy = extend(to_np(low))
    near_id, far_id = [
        torch.as_tensor(ids.reshape(-1), device=height.device, dtype=torch.long) for ids in (ix, iy)
    ]

    def spread(field, selected, indices):
        smoother = box(field * selected, 5) / box(selected.float(), 5).clamp_min(0.001)
        return smoother.flatten(2).index_select(2, indices).view_as(field)

    near = spread(height, high, near_id)
    far = spread(height, low, far_id)
    jump = near - far
    discontinuity = span(height, 3)
    abrupt = (discontinuity > 1.15) & (discontinuity > 0.28 * ctx.width)
    mid = ((height - far) / jump.clamp_min(1.0)).clamp(0.0, 1.0)
    position = near > 2.0 if crossing else near.abs() < 3.0
    gate = (jump >= 3.0) & position & (far < -2.0) & (to_dev(dn + df) < 14)
    gate &= (ctx.width > 2.8) & (span(mid, 5) > 0.64) & ~excluded
    detect = gate & (peak(abrupt.float(), 3) > 0)
    edges = coherent(to_np(detect))
    if not edges.any():
        return None
    evidence, ids = extend(edges)
    idx = torch.as_tensor(ids.reshape(-1), device=height.device, dtype=torch.long)

    def from_edge(t):
        return t.flatten(2).index_select(2, idx).view_as(t)

    dist = to_dev(evidence)
    nh, fh = from_edge(near), from_edge(far)
    width = nh - fh
    p = ((height - fh) / width.clamp_min(0.1)).clamp(0, 1)
    agreement = 1 - smooth(((height - nh).clamp_min(0) + (fh - height).clamp_min(0) - 1.0) / 2.0)
    safety = smooth(
        (to_dev(cv2.distanceTransform((~to_np(excluded)).astype("uint8"), cv2.DIST_L2, 5)) - 16.0) / 6.0
    )

    # Only one ordered pair can be used at a location. Do not propagate a
    # prediction into the selected subject or an unrelated surface.
    def supported(band):
        m = band * smooth((width - 3.0) / 2.0) * agreement * safety
        front = smooth((nh - 2.0) / 1.5) if crossing else 1 - smooth((nh.abs() - 2.0) / 1.0)
        return m * front * smooth((-fh - 2.0) / 1.5)

    envelope = supported(1.0)
    mask = supported(smooth((width + 4.0 - dist) / 4.0))
    if not mask.any():
        return None
    weight = smooth((6.0 - dist) / 3.0)
    hard = (p >= 0.5).float()
    matte = torch.lerp(hard, ctx.matte, weight)
    net = torch.lerp(hard, inferred, weight)
    local_accept = peak(score, 9)
    accept = smooth((from_edge(local_accept) - 0.25) / 0.45)
    if verifier is not None:
        # Max-pooling the strongest pair can turn a single high score into a
        # whole accepted patch. Average independent RGB support along the step.
        votes = verifier(ctx).sigmoid()
        anchors = to_dev(edges).float()
        score = box(votes * anchors, 17) / box(anchors, 17).clamp_min(1.0e-6)
        accept = smooth((from_edge(score) - 0.45) / 0.40)
    # Preserve gradients within each surface. Only extrapolate across the gap.
    near_blend = smooth((p - 0.78) / 0.21) * smooth((dist - 1.0) / 3.0)
    far_blend = smooth((0.22 - p) / 0.21) * smooth((dist - 1.0) / 3.0)
    depth_near = torch.lerp(nh, height, near_blend)
    depth_far = torch.lerp(fh, height, far_blend)
    confirmed = (p < 0.14) & (dist >= 1.5) & core
    # Far-side normalized convolution, with an extended footprint only where
    # the local neighborhood has no donors.
    raw = srgb_to_linear(rgb)
    src = torch.cat([raw, torch.ones_like(p)], 1) * confirmed

    def fill(k, fallback):
        total = box(src, k)
        mass = total[:, 3:]
        guess = total[:, :3] / mass.clamp_min(1.0e-6)
        return torch.lerp(fallback, guess, smooth(mass / 0.12))

    plate = fill(11, fill(23, fill(49, spread(raw, low, far_id))))
    return Proposal(
        raw,
        depth_near,
        depth_far,
        unit,
        plate,
        mask,
        confirmed,
        dict(hard=hard, color=matte, net=net),
        score,
        dist,
        to_dev(edges),
        accept,
        envelope,
        width,
    )


def observed_background(proposal, images, guides, masks, forward, reverse, focus, strength):
    """Extend motion *from the farther side* and check independent source visibility.

    images, guides, masks and flow pairs contain neighbors only. Suppress
    arrivals on the near surface or tracked object. A second consistent view
    supports stronger contributions. Return the unmodified estimate on reject.
    """
    n, _, h, w = images.shape
    if n < 2 or guides.shape != (n, 1, h, w) or masks.shape != guides.shape:
        raise ValueError("Independent aligned sources required")
    source = proposal.far_seed.float()
    totals = box(source, 41)
    flow = box(forward * source, 41) / totals.clamp_min(1.0e-6)
    y, x = torch.meshgrid(
        torch.arange(h, device=images.device), torch.arange(w, device=images.device), indexing="ij"
    )
    grid = torch.stack([x, y], -1).float() + 0.5 + flow.permute(0, 2, 3, 1)
    uv = grid * flow.new_tensor([2 / w, 2 / h]) - 1.0
    z = strength * (guides - focus)
    depth_envelope = peak(z, 5)
    samples = F.grid_sample(
        torch.cat([images, depth_envelope, masks.float(), reverse], 1), uv, align_corners=False
    )
    rgb, height, obj, back = samples.split((3, 1, 1, 2), 1)
    valid = (uv.abs() < 1).all(-1)[:, None] & (obj < 0.01)
    interval = (proposal.near - proposal.far).clamp_min(1.0)
    depth_gate = 1 - smooth(((height - proposal.far).abs() / interval - 0.12) / 0.2)
    reciprocal = (back + flow).square().sum(1, keepdim=True)
    confidence = valid.float() * depth_gate / (1 + reciprocal / 6.0)
    difference = (rgb[:, None] - rgb[None]).square().mean(2)
    other = (
        (confidence[:, 0][None] / (1 + difference / 0.07**2))
        .masked_fill(torch.eye(n, device=images.device, dtype=torch.bool)[:, :, None, None], 0)
        .amax(1)[:, None]
    )
    votes = confidence * (0.2 + 0.8 * other)
    mass = votes.sum(0, keepdim=True)
    observed = (votes * srgb_to_linear(rgb)).sum(0, keepdim=True) / mass.clamp_min(1.0e-6)
    gate = smooth(totals / 0.14) * mass / (mass + 0.5)
    return torch.lerp(proposal.plate, observed, gate), gate


def footprint(scene, strength):
    """Test a half-pixel sensor footprint at near-alpha transitions.

    Apply the same symmetric exchange to premultiplied RGB and alpha before
    projecting. Constant interiors and zero-aperture images are unchanged.
    """
    from dataclasses import replace

    a = scene.alpha
    relative = (scene.d[:, :1] - scene.d[:, 1:2]).abs() * strength
    eligible = smooth((relative - 1.0) / 2.0) * (1.0 - 4.0 * a * (1.0 - a)).clamp(0.0, 1.0)
    masks = torch.stack((a >= 0.5, a < 0.5), 1).float() * eligible[:, None]
    rgba = torch.cat((scene.fg, a), 1)
    projected = masks * torch.cat((rgba, torch.ones_like(a)), 1)[:, None]
    taps = a.new_tensor([1.0, 6.0, 1.0]) / 8
    kernel = torch.outer(taps, taps)[None, None].expand(5, 1, 3, 3).contiguous()
    sums = F.conv2d(projected.flatten(0, 1), kernel, padding=1, groups=5).unflatten(0, (-1, 2))
    cross = torch.where(a >= 0.5, sums[:, 1], sums[:, 0])
    filtered_rgba = rgba + eligible * (cross[:, :4] - cross[:, 4:] * rgba)
    return replace(scene, fg=filtered_rgba[:, :3], alpha=filtered_rgba[:, 3:4])


def integrate(scene, strength, amount, disk):
    """Same linear GS aperture path and prefilter used by motion inference."""
    active = filtered(scene, amount, disk, radius=strength)
    lens = scene.d.new_tensor([[1.0 - amount, strength]])
    return render(active, lens, disk, base_mode="adaptive", chunk=8)[0]


def combine(original, alternative, support):
    """Use the same spatial confidence on each ray. Linear averaging commutes."""
    return torch.lerp(original, alternative, support[0])
