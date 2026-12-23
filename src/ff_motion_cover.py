"""Attach a moving foreground layer to an existing tracked camera-space scene.

The head sees RGB, the tracker, a signed depth guide and motion evidence. It
never receives a selected aperture, target focus, clip index or optical label.
"""

from typing import NamedTuple

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .aperture_renderer import srgb_to_linear
from .ff_defocus import block, box, smooth
from .ff_shutter import feasible

TEMPORAL = 16


def evidence(rgb, tracks, flow):
    """Pool two registration hypotheses at each pixel, regardless of frame order.

    rgb/tracks contain the central observation first. flow[i] addresses source
    i+1 from the centre. Extrapolate the subject motion across holes using
    only the visible part of the tracked object, not the hidden RGB.
    """
    n, h, w, dim = flow.shape
    if rgb.shape != (n + 1, 3, h, w) or tracks.shape != (n + 1, 1, h, w) or dim != 2 or n < 1:
        raise ValueError("Inconsistent sensor or flow shape")
    src = torch.cat((rgb[1:], tracks[1:]), 1)
    uv = flow.permute(0, 3, 1, 2)
    target = tracks[:1]
    # A foreground subject is often close to rigid in a 49px neighbourhood.
    # Give less weight to motion on a potentially mixed silhouette.
    seed = target * box(target, 7).square()
    mass = box(seed, 49)
    transported = box(seed * uv, 49) / mass.clamp_min(1e-6)
    valid = smooth(mass / 0.08)
    yy, xx = torch.meshgrid(torch.arange(h, device=rgb.device), torch.arange(w, device=rgb.device), indexing="ij")
    origin = torch.stack([xx, yy], -1).float() + 0.5

    def sample(v):
        grid = (origin + v.permute(0, 2, 3, 1)) * v.new_tensor([2 / w, 2 / h]) - 1.0
        taken = F.grid_sample(src, grid, align_corners=False)
        inside = (grid.abs() < 1.0).all(-1)[:, None]
        error = ((taken[:, :3] - rgb[:1]).abs().mean(1, keepdim=True) * 4).clamp_max(1)
        return taken[:, 3:] * inside, error * inside

    direct, ed = sample(uv)
    under, et = sample(transported)
    discrepancy = (uv - transported).norm(dim=1, keepdim=True)
    contrast = (uv - box(uv, 25)).norm(dim=1, keepdim=True)
    cues = torch.cat((
        direct, ed, under * valid, et * valid, under * et * valid,
        discrepancy / (discrepancy + 4) * valid, contrast / (contrast + 3),
        (rgb[1:] - rgb[:1]).abs().mean(1, keepdim=True).mul(4).clamp_max(1),
    ), dim=1)
    return torch.cat([cues.mean(0, keepdim=True), cues.amax(0, keepdim=True)], 1)


def encode(rgb, mask, guide, motion):
    """One 8-bit representation shared by synthetic supervision and evaluation."""
    pack = torch.cat([rgb, mask, 0.5 + guide / 3.0, motion], 1)
    return (pack.clamp(0, 1) * 255).round().byte()


def sensor_inputs(rgb, masks, guide, anchor, scale, j, flow):
    """Use the same control-grid calibration in replay and raw RGB inference."""
    from .ff_disparity import RADIUS
    from .ff_query_flow import source_indices

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("A positive shutter-independent depth scale is required")
    indices = [j, *source_indices(j, len(masks))]
    x = torch.as_tensor(np.stack([rgb[i] for i in indices]), device="cuda").permute(0, 3, 1, 2).float() / 255
    track = torch.as_tensor(masks[indices], device="cuda")[:, None].float()
    forward = torch.as_tensor(np.stack([z[0] for z in flow]), device="cuda")
    depth = torch.as_tensor(guide, device="cuda")[None, None]
    relative = 0.8 * RADIUS * (depth - float(anchor)) / scale
    sensor = encode(x[:1], track[:1], relative, evidence(x, track, forward))
    return sensor, (x, track, forward.permute(0, 3, 1, 2))


class Estimate(NamedTuple):
    opacity: torch.Tensor
    lead: torch.Tensor
    behind: torch.Tensor
    premultiplied: torch.Tensor
    axes: torch.Tensor
    logits: torch.Tensor


def thin_support(opacity, track):
    """A conservative proposal for thin structures crossing the selected object.

    Measure length and width in the component's own orientation. Neither
    orientation, number of components, position nor expected depth is given.
    Keep continuous coverage at the edge and use one depth per component
    as a separate geometric ablation.
    """
    if opacity.ndim != 2 or track.shape != opacity.shape:
        raise ValueError("Opacity and subject must share the sensor grid")
    h, w = opacity.shape
    minimum = min(h, w) / 8
    foot = (opacity >= 0.5).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(foot, connectivity=8)
    result = np.zeros_like(labels)
    if count == 1 or not track.any():
        return result
    distance = cv2.distanceTransform((~track.astype(bool)).astype("uint8"), cv2.DIST_L2, 5)
    active = 0
    for i in range(1, count):
        x, y, dx, dy, area = stats[i]
        if int(dx) + int(dy) < minimum or area < minimum:
            continue
        region = np.s_[y : y + dy, x : x + dx]
        core = labels[region] == i
        points = np.column_stack(np.where(core)).astype("f")
        short, long = sorted(cv2.minAreaRect(points)[1])
        width, length = short + 1.0, long + 1.0
        if length < minimum or length < 6 * width or area < 0.45 * length * width:
            continue
        if (distance[region][core] <= width + 2).sum() < 0.05 * area:
            continue
        active += 1
        result[region][core] = active
    return result


def line_support(opacity, track):
    """Identify thin components even when they join broad surfaces or other bars.

    A line in the thresholded estimate is only a proposal. Require a sustained
    high-low-high contrast in *transparency*, across the line and on both
    sides of the candidate. Never fill a missing strip with invented coverage.
    """
    if opacity.ndim != 2 or track.shape != opacity.shape:
        raise ValueError("Opacity and subject must share the sensor grid")
    h, w = opacity.shape
    extent = min(h, w)
    minimum = max(24, extent // 6)
    radius = max(8, extent // 12)
    active = (opacity >= 0.5).astype("uint8")
    selected = np.zeros((h, w), np.uint8)
    if not active.any() or not track.any():
        return selected.astype("i")
    outline = cv2.Canny(active * 255, 80, 160)
    lines = cv2.HoughLinesP(outline, 1, np.pi / 360, max(12, minimum // 2),
                            minLineLength=minimum, maxLineGap=radius // 2)
    if lines is None:
        return selected.astype("i")
    # An affine crop parameterizes distance along and across the candidate.
    track_distance = cv2.distanceTransform((~track.astype(bool)).astype("uint8"), cv2.DIST_L2, 5)
    rgba = np.ascontiguousarray(opacity, dtype="f")
    for x, y, end_x, end_y in lines.reshape(-1, 4):
        length = np.hypot(float(end_x - x), float(end_y - y))
        u, v = (end_x - x) / length, (end_y - y) / length
        frame = np.array([[u, -v, x + radius * v], [v, u, y - radius * u]])
        strip = cv2.warpAffine(rgba, frame, (int(length), 2 * radius + 1),
                               flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        profile = strip.mean(axis=1)
        changes = np.diff(np.pad((profile > 0.5).astype("i"), 1))
        for lo, hi in zip(np.where(changes == 1)[0], np.where(changes == -1)[0], strict=True):
            width = hi - lo
            if not (2 <= width <= length / 4 and lo >= 3 and hi <= len(profile) - 3):
                continue
            if min(abs(lo - radius), abs(hi - radius)) > 4:
                continue
            if profile[lo:hi].mean() < 0.75 or max(profile[lo-3:lo].mean(), profile[hi:hi+3].mean()) > 0.32:
                continue
            # Continue the same straight support through crossings. Only
            # observed pixels with high inferred opacity can become seeds.
            mid = (lo + hi - 1) * 0.5 - radius
            offsets = np.arange(-width / 2 - 2, width / 2 + 2.5)[:, None] + mid
            t = np.arange(-h - w, h + w)[None]
            xx = np.rint(x + u * t - v * offsets).astype("i")
            yy = np.rint(y + v * t + u * offsets).astype("i")
            inside = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
            ay, ax = yy[inside], xx[inside]
            good = active[ay, ax] > 0
            ay, ax = ay[good], ax[good]
            if (track_distance[ay, ax] <= width + 2).sum() >= 0.05 * width * minimum:
                selected[ay, ax] = 1
    return cv2.connectedComponents(selected, connectivity=8)[1]


def supported(estimate, components, *, constant=False):
    """Retain the soft matte through the outer three-pixel edge of each seed."""
    a, d = estimate.opacity, estimate.lead
    group = torch.as_tensor(components, device=a.device).float()[None, None]
    core = group > 0
    mask = F.max_pool2d(core.float(), 7, 1, 3)
    if not constant:
        return a * mask, d, mask
    # For near-contacting components do not use the other object's interior.
    grown = torch.where(core, group, F.max_pool2d(group, 7, 1, 3))
    weight = a.square() * core
    size = int(components.max()) + 1
    index = group.flatten().long()
    mass = d.new_zeros(size).scatter_add_(0, index, weight.flatten())
    dist = d.new_zeros(size).scatter_add_(0, index, (weight * d).flatten())
    shared = (dist / mass.clamp_min(1e-6))[grown.long()]
    return a * mask, shared, mask


def proposal(net, sensor, alignment, track, *, temporal=True, support="lines", relative=True, selected=None,
             prediction=None):
    """Return None for an uncertain decision so the caller can use the old camera."""
    from .ff_occluder_query import separate_motion

    pred = net(sensor, temporal=temporal) if prediction is None else prediction
    if selected is not None:
        # A clip selector can change eligibility, never radiance or depth.
        # Use the unquantized prediction and the same soft collar as usual.
        if selected.shape != track.shape or selected.dtype != np.bool_:
            raise ValueError("Expected current binary support")
        if not selected.any():
            return None
        opacity, lead, _ = supported(pred, selected)
        return pred, selected, opacity, lead
    if support is None and not relative:
        return pred, None, pred.opacity, pred.lead
    if support not in ("lines", "thin"):
        raise ValueError("Select lines or thin components to check relative motion")
    select = line_support if support == "lines" else thin_support
    components = select(pred.opacity[0, 0].cpu().numpy(), track)
    if relative:
        components = separate_motion(components, *alignment)
    if not components.any():
        return None
    opacity, lead, _ = supported(pred, components)
    return pred, components, opacity, lead


class MotionCover(nn.Module):
    """Infer the nearest layer's support, distance and Gaussian controls jointly."""

    def __init__(self):
        super().__init__()
        self.a = block(12 + TEMPORAL, 24)
        self.b = block(24, 32, 2)
        self.c = block(32, 48, 2)
        self.mid = nn.Sequential(block(48, 64, 2), block(64, 64))
        self.up2 = block(112, 48)
        self.up1 = block(80, 32)
        self.up0 = block(56, 24)
        self.last = nn.Conv2d(24, 11, 1)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, sensor, *, temporal=True):
        rgb, mask, z, motion = (sensor.float() / 255).split([3, 1, 1, TEMPORAL], 1)
        if not temporal:
            motion = torch.zeros_like(motion)
        guide = (z - 0.5) * 3.0
        features = torch.cat([
            2 * rgb - 1, (rgb - box(rgb, 3)) * 7, mask, guide,
            box(mask, 19), box(mask, 49), box(guide, 19), box(guide, 49), motion,
        ], 1)

        def joint(detail, context):
            return torch.cat([detail, F.interpolate(context, detail.shape[-2:], mode="bilinear", align_corners=False)], 1)

        a = self.a(features.clamp(-2, 2))
        b = self.b(a)
        c = self.c(b)
        u = self.up2(joint(c, self.mid(c)))
        y = self.last(self.up0(joint(a, self.up1(joint(b, u))))).float()
        logits = y[:, :1] - 1.5 + guide - 0.75 * mask
        prob = logits.sigmoid()
        alpha = prob * smooth((prob - 0.01) / 0.04)
        # Propagate distance over transparent edges without expanding opacity.
        local = 0.04 + 1.56 * y[:, 1:2].sigmoid()
        w = alpha.detach().square()
        total = box(torch.cat((w, w * local), 1), 33)
        lead = (total[:, 1:] + 0.001 * local) / (total[:, :1] + 0.001)
        guess = (box(rgb, 15) + 0.45 * y[:, 2:5].tanh()).clamp(0, 1)
        behind, pm = feasible(srgb_to_linear(rgb), srgb_to_linear(guess), alpha)
        axes = torch.cat([y[:, 5:10], y[:, 10:] - 1], 1).tanh()
        return Estimate(alpha, lead, behind, pm, axes, logits)
