"""Ordered scene queries for the discrete-depth video benchmark.

The application supplies byte disparities and a strength/focus pair. This is
a controlled task distinct from RGB-only video depth estimation. One shared
network predicts visibility and colours for every layer before seeing a lens
command. Normalized Gaussian interpolation is within a layer; transmittance
between layers is the product of their residual opacities.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .aperture_renderer import srgb_to_linear
from .ff_query_surfaces import conv, sheet, splat


@dataclass
class Stack:
    colors: torch.Tensor  # L,3,H,W in the selected working space
    alpha: torch.Tensor  # L,1,H,W
    d: torch.Tensor  # L,1,H,W
    axes: torch.Tensor  # L,6,H,W
    read: torch.Tensor  # L,1,H,W fraction of registered colour in the backing
    opening: torch.Tensor  # L,1,H,W effect of the occupancy observations


def transmittance(alpha):
    remain = torch.cat([torch.ones_like(alpha[:1]), 1.0 - alpha[:-1]], 0)
    return torch.cumprod(remain, 0)


def preserve_hidden(rgb, colors, alpha, seen):
    """Keep colours *behind* the measured surface intact on a closed pupil.

    R is the remaining weighted colour of all deeper surfaces. D is their
    weighted distance to white. Holding the hidden colours fixed, a legal
    observation must fall in [R, 1-D] per channel. Reduce the remaining
    transmission by the smallest *shared* factor that admits the observation.
    Only the opacity of the designated surface increases. It stays opaque on
    the last plane. No optical labels, colour thresholds or focal cues.
    """
    behind = (seen.cumsum(0) - seen).clamp(0.0, 1.0)
    w = transmittance(alpha) * alpha * behind
    black = (w * colors).sum(0, keepdim=True)
    white = (w * (1.0 - colors)).sum(0, keepdim=True)

    def limit(signal, extent):
        return torch.where(extent > signal, signal / extent.clamp_min(1.0e-9), torch.ones_like(extent))

    factor = torch.minimum(limit(rgb, black), limit(1.0 - rgb, white)).amin(1, keepdim=True)
    opacity = alpha + seen * (1.0 - alpha) * (1.0 - factor)
    corrected = sensor_exact(rgb, colors, opacity, seen, editable=1.0 - behind)
    return corrected, opacity


def sensor_exact(rgb, colors, alpha, seen, *, editable=None):
    """Prefer updating the layer that was measured on the central ray.

    The remaining error after box constraints on that single colour is
    distributed over the volume using the available radiance on either side.
    """
    weight = transmittance(alpha) * alpha
    start = (colors * weight).sum(0, keepdim=True)
    hint = (rgb - start) / (weight * seen).sum(0, keepdim=True).clamp_min(0.10)
    revised = (colors + hint * seen).clamp(0, 1)
    total = (revised * weight).sum(0, keepdim=True)
    err = rgb - total
    if editable is not None:
        slack = torch.where(err > 0, 1.0 - revised, revised) * editable
        norm = (slack * weight).sum(0, keepdim=True)
        return (revised + (err / norm.clamp_min(1.0e-8)).clamp(-1.0, 1.0) * slack).clamp(0.0, 1.0)
    scale = torch.where(err > 0, err / (1 - total).clamp_min(1e-6), err / total.clamp_min(1e-6))
    return (revised + scale.clamp(-1, 1) * torch.where(err > 0, 1.0 - revised, revised)).clamp(0, 1)


def sensor_grid(h, w, like):
    y, x = torch.meshgrid(
        torch.arange(h, device=like.device), torch.arange(w, device=like.device), indexing="ij"
    )
    return torch.stack([x, y], -1).float() + 0.5


def warp(img, offset, *, shape=None, origin=(0, 0), mode="bilinear", pad="zeros"):
    """Batched translation. Coordinates are absolute pixel-centre displacements."""
    h, w = img.shape[-2:]
    grid = sensor_grid(*(shape or (h, w)), img)
    delta = offset + grid.new_tensor(origin)
    pos = (grid + delta[:, None, None, :]) * grid.new_tensor([2 / w, 2 / h]) - 1
    return F.grid_sample(img, pos, mode=mode, padding_mode=pad, align_corners=False)


def witnesses(frames, ids, motion, *, shape=None, origin=(0, 0)):
    """For each layer and source, sample visible colour, free-space and trust.

    motion[S,L,3] is the measured xy shift from this frame, plus reliability.
    A nearer occluder is an unknown observation, never a background negative.
    """
    s, levels, _ = motion.shape
    h, w = frames.shape[-2:]
    size = shape or (h, w)
    index = torch.arange(levels, device=frames.device)[None, :, None, None]
    visible = (ids[:, None] == index).float()
    empty = (ids[:, None] > index).float()
    pure = -F.max_pool2d(-visible, 5, 1, 2)
    values = torch.cat(
        [frames[:, None] * visible[:, :, None], visible[:, :, None], empty[:, :, None], pure[:, :, None]], 2
    )
    warped = warp(values.flatten(0, 1), motion[:, :, :2].reshape(-1, 2), shape=size, origin=origin)
    x = warped.reshape(s, levels, 6, *size).transpose(0, 1)
    rgb = x[:, :, :3] / x[:, :, 3:4].clamp_min(0.001)
    conf = motion[:, :, 2].T[:, :, None, None, None].expand(-1, -1, -1, *size)
    shift = motion[:, :, :2].norm(dim=2).T[:, :, None, None, None]
    speed = (shift / (shift + 12)).expand_as(conf)
    return torch.cat([rgb, x[:, :, 3:], conf, speed], 2)


def local_fill(rgb, visible, empty):
    """Multi-scale masked averages, with unknown values kept out of the denominator."""
    clean = -F.max_pool2d(-visible, 5, 1, 2)
    support = clean + 0.04 * visible
    data = torch.cat([rgb * support, support, visible, empty], 1)
    size = rgb.shape[-2:]
    levels = [F.avg_pool2d(data, 7, 1, 3, count_include_pad=False)]
    for factor in [4, 12, 32]:
        if min(size) < factor:
            break
        down = F.avg_pool2d(data, factor, factor, ceil_mode=True, count_include_pad=False)
        blur = F.avg_pool2d(down, 3, 1, 1, count_include_pad=False)
        levels.append(F.interpolate(blur, size=size, mode="bilinear", align_corners=False))
    levels.append(data.mean(dim=(2, 3), keepdim=True))
    color = rgb.mean((-2, -1), keepdim=True)
    a = torch.zeros_like(levels[-1][:, 3:4])
    for level in reversed(levels):
        wt = level[:, 3:4]
        color = (level[:, :3] + 0.008 * color) / (wt + 0.008)
        a = (level[:, 4:5] + 0.025 * a) / (level[:, 4:5] + level[:, 5:6] + 0.025)
    return color, a, clean, levels[0][:, 4:6]


class LayerQuery(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(conv(17, 24), conv(24, 24, 2), conv(24, 24))
        self.query = nn.Conv2d(24, 10, 1)
        self.key = nn.Sequential(nn.Conv2d(14, 16, 1), nn.SiLU(), nn.Conv2d(16, 12, 1))
        self.decode = nn.Sequential(conv(24 + 10, 32), conv(32, 32, 2), conv(32, 24), nn.Conv2d(24, 12, 1))
        with torch.no_grad():
            self.decode[-1].weight.zero_()
            self.decode[-1].bias.zero_()
            self.query.weight.mul_(0.05)
            self.key[-1].weight.mul_(0.05)

    def forward(self, raw, index, d, bank, *, mode="full", linear=False, preserve=False):
        if raw.ndim != 3 or index.shape != raw.shape[-2:] or d.ndim != 1:
            raise ValueError("CHW RGB, HW visible indices, and L plane disparities required")
        levels, s = bank.shape[:2]
        if levels != len(d) or s < 1 or bank.shape[2] != 8:
            raise ValueError("Missing registered surfaces")
        h, w = index.shape
        rank = torch.arange(levels, device=d.device)[:, None, None, None]
        visible = (index[None, None] == rank).float()
        empty = (index[None, None] > rank).float()
        missing = (index[None, None] < rank).float()
        last = (rank == levels - 1).float().expand_as(visible)
        sensor = raw[None].expand(levels, -1, -1, -1)
        col, occ, inside, avg = local_fill(sensor, visible, empty)
        depth = d[:, None, None, None].expand_as(visible)
        near = d[index.long()][None, None]
        desc = torch.cat(
            [sensor, col, 3 * (sensor - col), visible, missing, last, occ, avg, depth, near - depth], 1
        )
        feats = self.encoder(desc.contiguous(memory_format=torch.channels_last))
        key = self.query(feats).float()
        rgb = bank[:, :, :3]
        vis, free, clean, conf = bank[:, :, 3:4], bank[:, :, 4:5], bank[:, :, 5:6], bank[:, :, 6:7]
        features = torch.cat([bank, 2 * (rgb - col[:, None]), 2 * (rgb - sensor[:, None])], 2)
        ctx = (
            self.key(features.flatten(0, 1).contiguous(memory_format=torch.channels_last))
            .float()
            .reshape(levels, s, 12, h, w)
        )
        dots = (ctx[:, :, :8] * key[:, None, :8]).sum(2, keepdim=True) * 0.353553
        support = 0.05 + 0.95 * conf
        good = vis * (0.12 + 0.88 * clean) * support
        clarity = (vis + free) * support

        # Softmax with a learned abstention weight. Fully blocked slots
        # receive an exact zero, including in all-unobserved regions.
        def attend(scores, amount, bias):
            weights = torch.exp((scores - bias[:, None]).clamp(-12, 12)) * amount
            return weights / (1 + weights.sum(1, keepdim=True))

        if mode == "none":
            good = torch.zeros_like(good)
            clarity = torch.zeros_like(clarity)
        if mode == "uniform":
            votes = good / (1 + good.sum(1, keepdim=True))
            presence = clarity / (1 + clarity.sum(1, keepdim=True))
        else:
            votes = attend(dots + ctx[:, :, 8:9] + 1, good, key[:, 8:9])
            presence = attend(ctx[:, :, 9:10] + 1, clarity, key[:, 9:10])
        mass = votes.sum(1)
        retrieved = (votes * rgb).sum(1) + (1 - mass) * col
        availability = presence.sum(1)
        visible_elsewhere = vis / (vis + free).clamp_min(0.001)
        covered = (presence * visible_elsewhere).sum(1) + (1 - availability) * occ
        stats = (votes * ctx[:, :, 10:12]).sum(1)
        variation = (votes * (rgb - retrieved[:, None]).abs().mean(2, keepdim=True)).sum(1)
        if mode == "no_color":
            retrieved = col
            mass = torch.zeros_like(mass)
            variation = torch.zeros_like(variation)
            stats = torch.zeros_like(stats)
        if mode == "no_presence":
            availability = torch.zeros_like(availability)
            covered = occ
        aggregate = torch.cat([feats, retrieved, mass, availability, covered, variation, stats, inside], 1)
        out = self.decode(aggregate).float()
        # A measured surface has at least half central coverage. An explicitly
        # farther visible surface places the converse constraint on this layer.
        certainty = (visible * avg[:, :1] + empty * avg[:, 1:]) * 0.65
        bias = (visible - empty) * (2.0 + 4 * certainty)
        extrapolated = torch.logit(covered.clamp(0.01, 0.99))
        logits = bias + extrapolated * missing + out[:, :1]
        alpha = logits.sigmoid()
        alpha = alpha.clamp(min=0.50 * visible, max=1.0 - 0.50 * empty)
        alpha = torch.where(last > 0, 1.0, alpha)
        # Restrict new opacity far outside a measured silhouette, except
        # where foreground obscures it and the registered bank can contribute.
        alpha = alpha * (1 - empty * (F.max_pool2d(visible, 13, 1, 6) == 0).float())
        gate = torch.sigmoid(out[:, 1:2] - 1.3) * visible
        color = torch.lerp(retrieved, sensor, inside + (1 - inside) * gate)
        color = (color + 0.16 * out[:, 2:5].tanh()).clamp(0, 1)
        if linear:
            color = srgb_to_linear(color)
            raw = srgb_to_linear(raw)
        if preserve:
            colour, alpha = preserve_hidden(raw[None], color, alpha, visible)
        else:
            colour = sensor_exact(raw[None], color, alpha, visible)
        axes = out[:, 5:11].tanh()
        # A disparity refinement can vary with measured confidence but not
        # with the requested focus. Do not reverse any adjacent planes.
        gap = (d[:-1] - d[1:]).clamp_min(0)
        ext = F.pad(gap, (1, 1), value=1.0)
        limit = 0.20 * torch.minimum(ext[:-1], ext[1:]).clamp_max(0.15)
        depth = depth + limit[:, None, None, None] * out[:, 11:12].tanh() * (1 - inside)
        return Stack(colour, alpha, depth, axes, mass, availability)


def pupil_filter(texture, radius, n, scale):
    """Approximate the area of each integration cell in its layer, in pixel units."""
    if n < 2 or scale <= 0:
        return texture
    # The camera command, not a parameter learned by the network.
    sigma = radius.abs() * scale / (2 * math.sqrt(n))
    tap = torch.arange(-8, 9, device=radius.device, dtype=radius.dtype)
    weight = F.softmax(-0.5 * (tap[None] / sigma.clamp_min(0.05)[:, None]).square(), 1)
    planes, channels, h, w = texture.shape
    wt = weight.repeat_interleave(channels, 0)
    u = texture.reshape(1, planes * channels, h, w)
    for pad, kernel in [((8, 8, 0, 0), wt[:, None, None, :]), ((0, 0, 8, 8), wt[:, None, :, None])]:
        z = F.pad(u, pad, mode="replicate")
        u = F.conv2d(z, kernel, groups=planes * channels)
    return u.view_as(texture)


def render_stack(
    scene,
    d,
    focus,
    strength,
    disk,
    *,
    method="adaptive",
    scale=1.25,
    chunk=8,
    fixed_disparity=False,
    show_weights=False,
    truncate=True,
):
    """Project every layer before integrating the pupil. All layers share lens samples."""
    levels, _, h, w = scene.colors.shape
    surface = scene.d[:, 0]
    if fixed_disparity:
        surface = d[:, None, None].expand(-1, h, w)
    targets = focus.expand(len(disk))
    points = disk * strength
    texture = torch.cat([scene.alpha * scene.colors, scene.alpha], 1)
    if show_weights:
        texture = torch.cat([texture, scene.read * scene.alpha, scene.opening * scene.alpha], 1)
    if scale:
        texture = pupil_filter(texture, (focus - d) * strength, len(disk), scale)
    rep = [sheet(surface[j], scene.axes[j], method) for j in range(levels)]
    grid = sensor_grid(h, w, d) if truncate else None
    num = 0
    den = 0
    for i in range(0, len(points), chunk):
        p, t = points[i : i + chunk], targets[i : i + chunk]
        trans = 1.0
        for j in range(levels):
            out = splat(surface[j], texture[j], scene.axes[j], rep[j], method, p, t)
            if truncate:
                # Renormalize rays leaving the sensor on the legacy public
                # proxy. We have no measurements outside the recorded image.
                location = grid[None] - 0.5 + p[:, None, None, :] * (d[j] - focus)
                good = ((location >= 0) & (location < d.new_tensor([w, h]))).all(-1)
                out = out * good[:, None]
            a = out[:, 3:4]
            combined = out[:, :3] if not show_weights else torch.cat([out[:, :3], out[:, 4:]], 1)
            num = num + (trans * combined).sum(0)
            den = den + (trans * a).sum(0)
            trans = trans * (1 - a)
    return num / den.clamp_min(1.0e-6)


def oracle_disk(colors, alpha, d, focus, strength, disk):
    """Independent planar backward integration used for synthetic training."""
    texture = torch.cat([colors * alpha, alpha], 1)
    offset = (d - focus)[None, :, None] * strength * disk[:, None, :]
    rays = warp(
        texture[None].expand(len(disk), -1, -1, -1, -1).flatten(0, 1), offset.flatten(0, 1), pad="border"
    ).unflatten(0, (len(disk), len(d)))
    t = torch.ones_like(rays[:, 0, 3:4])
    image = 0
    for z in rays.unbind(1):
        image = image + t * z[:, :3]
        t = t * (1 - z[:, 3:])
    return image.mean(0)
