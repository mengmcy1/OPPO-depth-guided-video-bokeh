"""Occlusion queries on measured video samples, with a reusable finite-aperture scene.

The encoder takes no camera command or truth. A query can accept a neighbour
for appearance, infer a different backing geometry, or abstain. Each surface
is projected on its own; no RGB residual is added after ray integration.
"""

from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from .aperture_renderer import srgb_to_linear
from .ff_optical_gs import (
    Layers,
    bounded_sheet,
    display,
    gaussian_sheet,
    project,
    pull_views,
    push_views,
)
from .ff_query_observations import WIDTH
from .ff_shutter import feasible


@dataclass
class SampledSurface:
    base: Layers
    rgb: torch.Tensor
    opacity: torch.Tensor
    disparity: torch.Tensor
    gs: torch.Tensor
    weights: torch.Tensor
    logits: torch.Tensor
    slopes: torch.Tensor | None = None

    def background(self):
        return torch.lerp(self.base.bg, self.rgb, self.opacity)

    def pinhole(self):
        return self.base.fg + (1 - self.base.alpha) * self.background()

    def merged(self):
        return replace(self.base, bg=self.background())


def protect_backing(raw, background, opacity):
    """Give nearly opaque foreground enough coverage to preserve rear colours.

    The visible RGB must lie between T*B and T*B + (1-T) channelwise.
    A continuous cap limits the change to at most one opacity percentage
    point, with no edit below the 98% opaque support used in training.
    """
    black = raw / background.clamp_min(1.0e-9)
    white = (1 - raw) / (1 - background).clamp_min(1.0e-9)
    upper = torch.minimum(
        torch.where(background > 0, black, 1.0), torch.where(background < 1.0, white, 1.0)
    )
    needed = 1.0 - upper.amin(1, keepdim=True)
    return opacity + torch.minimum((needed - opacity).clamp_min(0.0), (opacity - 0.98).clamp_min(0.0))


def allocate(base, raw, color, amount):
    """Keep a linear RGB decomposition with nonnegative premultiplied colours."""
    out = torch.lerp(base.bg, color, amount)
    safe, _front = feasible(raw, out, base.alpha)
    # Project into the line segment between each backing channel and its
    # measured alternative. Clamping one channel must not suppress the others.
    revised = base.bg + (safe - base.bg) / amount.clamp_min(1e-5)
    revised = torch.where(amount > 1e-5, revised, color).clamp(0, 1)
    bg = torch.lerp(base.bg, revised, amount)
    fg = raw - (1 - base.alpha) * bg
    return torch.where(amount > 0, fg, base.fg), revised


def conv(n, m, d=1):
    return nn.Sequential(nn.Conv2d(n, m, 3, padding=d, dilation=d), nn.SiLU())


class ValueConfidence(nn.Module):
    """Score individual colours with shared weights and pooled cross-view evidence.

    This auxiliary network only redistributes the colour mixture. It cannot
    change geometry, occupancy, the measured sources or the decision to fall
    back to the original single-frame estimate.
    """

    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(24, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU())
        self.rank = nn.Sequential(nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, sensor, bank):
        # sensor: [pixels,5], bank: [pixels,sources,10] in 8-bit units.
        src = bank.float() / 255
        here = sensor[:, None].float().expand(-1, src.shape[1], -1) / 255
        valid = (bank[:, :, 5] > 0) & (bank[:, :, :3] != sensor[:, None, :3]).any(-1)
        ix = src[:, :, :4] - here[:, :, :4]
        vector = torch.cat([src, here, 3 * ix, 3 * ix.abs(), 3 * (src[:, :, 3:4] - src[:, :, 4:5])], -1)
        local = self.embed(vector)
        use = valid.float().unsqueeze(-1)
        mean = (local * use).sum(1, keepdim=True) / use.sum(1, keepdim=True).clamp_min(1)
        return self.rank(torch.cat([local, mean.expand_as(local)], -1)).squeeze(-1)

    @staticmethod
    def redistribute(probability, logits, dim=1):
        factor = 0.05 + 0.95 * torch.sigmoid(logits)
        changes = probability * factor
        total = probability.sum(dim, keepdim=True)
        return changes * (total / changes.sum(dim, keepdim=True).clamp_min(1.0e-12))

    def colours(self, x, bank, initial):
        n, s, _, h, w = bank.shape
        features = bank.permute(0, 3, 4, 1, 2).reshape(n * h * w, s, -1)
        sensors = x[:, :5].permute(0, 2, 3, 1).reshape(n * h * w, 5)
        predictions = [self(a, b) for a, b in zip(sensors.split(32768), features.split(32768), strict=True)]
        logits = torch.cat(predictions).reshape(n, h, w, s).permute(0, 3, 1, 2).unsqueeze(2)
        return self.redistribute(initial, logits)


class Witness(nn.Module):
    """Shared candidate scorer and separate colour/geometry aggregation.

    Source types are not learned frame ids. Number and order can change.
    Correct source content must be available at test time. The output of
    the appearance path is a convex mixture, not generated RGB.
    """

    def __init__(self, *, update=False, allow_far=True, reducer="learned"):
        super().__init__()
        if reducer not in ("learned", "uniform"):
            raise ValueError(reducer)
        self.reducer = reducer
        self.update = update
        self.allow_far = allow_far
        self.q = nn.Sequential(conv(15, 32), conv(32, 32, 2), conv(32, 32))
        self.k = nn.Sequential(conv(WIDTH + 9, 20), conv(20, 24), nn.Conv2d(24, 25, 1))
        self.attend = nn.Conv2d(32, 17, 1)
        self.dec = nn.Sequential(
            conv(32 + 8 + 6, 40), conv(40, 32, 2), conv(32, 32), nn.Conv2d(32, 8 + (15 if update else 0), 1)
        )
        with torch.no_grad():
            self.attend.bias[-1] = 2.0
            self.dec[-1].weight.zero_()
            self.dec[-1].bias.zero_()

    def forward(self, base, x, bank, *, stop=None, confidence=None):
        if bank.ndim != 5 or bank.size(2) != WIDTH or bank.size(1) < 1:
            raise ValueError("Each observation needs a complete source descriptor")
        n, s, _, h, w = bank.shape
        rgb = x[:, :3].float() / 255
        raw = srgb_to_linear(rgb)
        plate = display(base.bg)
        alpha = base.alpha
        q = x[:, 3:4].float() / 255
        dist = (x[:, 4:5].float() - 128) / 128
        cue = torch.cat([rgb, plate, 3 * (rgb - plate), alpha, base.d, q, dist, q - base.d[:, 1:]], 1)
        state = self.q(cue)
        query = self.attend(state).float()
        obs = bank.float() / 255
        c = obs[:, :, :3]
        valid = obs[:, :, 5] > 0
        color_gap = c - rgb[:, None]
        diff = (color_gap.abs().amax(2) > 0) & valid
        key = torch.cat(
            [
                obs,
                3 * color_gap,
                3 * (c - plate[:, None]),
                3 * (obs[:, :, 3:4] - q[:, None]),
                3 * (obs[:, :, 3:4] - base.d[:, None, 1:]),
                color_gap.abs().mean(2, keepdim=True),
            ],
            2,
        )
        value = (
            self.k(key.flatten(0, 1).contiguous(memory_format=torch.channels_last))
            .reshape(n, s, 25, h, w)
            .float()
        )
        score = (value[:, :, :16] * query[:, None, :16]).sum(2) * 0.25 + value[:, :, 16]
        if self.reducer == "uniform" or stop == "uniform":
            # Retain candidate descriptors and a learned reject option.
            # Only selection *among* valid observations becomes uniform.
            score = torch.zeros_like(score)
        logits = torch.cat([score.masked_fill(~diff, -1e4), query[:, 16:]], 1)
        weights = F.softmax(logits, 1)[:, :s, None]
        use = weights.sum(1)
        effective = weights / use[:, None].clamp_min(1e-7)
        context = (effective * value[:, :, 17:]).sum(1)
        avg = (effective * c).sum(1)
        sample = (effective * obs[:, :, 3:4]).sum(1)
        spread = (effective * (avg[:, None] - c).abs().mean(2, keepdim=True)).sum(1)
        data = torch.cat([state, context, avg, sample, spread, use], 1)
        delta = self.dec(data).float()
        # Keep the measured surface intact when no distinct, valid source exists.
        if self.update and stop != "update":
            residual = delta[:, 8:].tanh() * use
            a = (alpha + residual[:, :1] * alpha * (1 - alpha) * 2).clamp(0, 1)
            rear = base.d[:, 1:] + 0.65 * residual[:, 2:3]
            front = torch.maximum(base.d[:, :1] + 0.65 * residual[:, 1:2], rear)
            gs = (base.gs + 0.75 * residual[:, 3:]).clamp(-1, 1)
            bg, fg = feasible(raw, base.bg, a)
            base = replace(
                base,
                fg=torch.where(use > 0, fg, base.fg),
                bg=torch.where(use > 0, bg, base.bg),
                d=torch.cat([front, rear], 1).clamp(-0.95, 4),
                alpha=a,
                gs=gs,
            )
            alpha = a
        # Refine the backing on rays where it is not directly observed.
        p = use * torch.sigmoid(delta[:, :1] + 2.0) * alpha.square()
        if stop == "color":
            p = torch.zeros_like(p)
        if confidence is not None:
            effective = confidence.colours(x, bank, effective)
            weights = effective * use[:, None]
        candidate = (effective * srgb_to_linear(c)).sum(1)
        if stop == "protected":
            new = protect_backing(raw, torch.lerp(base.bg, candidate, p), base.alpha)
            base = replace(base, alpha=torch.where(p > 1.0e-5, new, base.alpha))
        fg, color = allocate(base, raw, candidate, p)
        d = base.d[:, 1:] + 0.80 * delta[:, 1:2].tanh()
        if not self.allow_far:
            d = torch.maximum(d, base.d[:, 1:])
        d = torch.minimum(d.clamp(-0.95, 4), base.d[:, :1])
        shape = (base.gs[:, 6:] + delta[:, 2:8].tanh()).clamp(-1, 1)
        layers = replace(base, fg=fg, use=torch.cat([use, p], 1))
        # The merged two-layer directional model reuses four outputs of
        # the optional third-surface head, with no parameter count change.
        return SampledSurface(layers, color, p, d, shape, weights, logits, delta[:, 2:6] * use)


def directional_sheet(d, params, slopes):
    """Correlate position and axial extent, keeping pinhole and axial variance.

    Encoded in central ray coordinates before the perspective transform.
    Base factors are [sx e_x, sy e_y, sz ray]. A correlation vector h gives
    a new covariance R diag ... R^T with additional terms h_i*(i,z)+(z,i).
    The correlation block is positive definite for ||h|| < 1. The new cross
    terms cancel at the pinhole and swap signs across the pupil.
    """
    if slopes.shape != (2, *d.shape):
        raise ValueError("A correlation pair is required at each Gaussian")
    rep = bounded_sheet(d, params, "adaptive")
    xyz = rep[0]
    z = xyz[:, 2]
    tangent = bounded_sheet(d, params, "tangent")[4]
    ray = xyz / z[:, None]
    # Form the screen-plane variance without subtracting large axial entries.
    t = (0.0001 * z.square()).square()[:, None]
    xy_var = tangent[:, [0, 1], [0, 1]] - ray[:, :2].square() * t
    sd = xy_var.clamp_min(1.0e-12).sqrt()
    coeff = slopes.permute(1, 2, 0).reshape(-1, 2)
    corr = 0.95 * coeff / (1.0 + coeff.square().sum(1, keepdim=True)).sqrt()
    along = (rep[4][:, 2, 2].clamp_min(1.0e-12)).sqrt()
    shift = F.pad(corr * sd * along[:, None], (0, 1))
    cross = ray[:, :, None] * shift[:, None, :]
    return (*rep[:4], rep[4] + cross + cross.transpose(1, 2))


def sheet(d, params, mode):
    if mode in ("adaptive", "tangent", "aligned"):
        return bounded_sheet(d, params, mode)
    if mode == "fixed":
        return gaussian_sheet(d, torch.zeros_like(params))
    if mode in ("push", "pull", "push_param", "push_gated"):
        return None
    raise ValueError(mode)


def splat(d, texture, params, rep, method, p, t, *, sparse=False, far=None):
    if sparse:
        holes = texture.new_zeros(len(p), *texture.shape)
    else:
        holes = pull_views(*(far or (texture, d)), p, t)
    if method == "push":
        return push_views(texture, d, p, t, holes)
    if method in ("push_param", "push_gated"):
        # Same predicted 2D centres and density as bounded_sheet.
        params = torch.cat([params[:2] * (0.20 / 0.32), params[2:5], params[4:5]], 0)
        # A bare subpixel offset leaks into an adjacent pixel even at zero
        # aperture. Give the tent-kernel control a continuous origin.
        gain = p.norm(dim=1).clamp_max(1.0) if method == "push_gated" else None
        return push_views(texture, d, p, t, holes, params, offset_gain=gain)
    if method == "pull":
        return pull_views(texture, d, p, t)
    return project(rep, texture, p, t, holes)


def axial_variants(point):
    """Unit-thickness variances in image pixels. Same trace for all three."""
    a, b = point.unbind()
    c = a * b
    return torch.stack(
        (
            torch.stack((a * a, c, c, b * b)),
            torch.stack((b * b, -c, -c, a * a)),
            torch.stack((a * a + b * b, c * 0, c * 0, a * a + b * b)) * 0.5,
        )
    ).reshape(3, 2, 2)


def split_variance(d, params):
    """Separate the tangential covariance and the axial response in camera units."""
    native = bounded_sheet(d, params)
    means = native[0]
    z = means[:, 2]
    centre = means / z[:, None]
    # Remove the third factor, with its known covariance along the displaced ray.
    sd = 0.025 * torch.exp(2.5 * params[5].flatten())
    axis = centre * (sd * z.square())[:, None]
    lateral = (native[-1] - axis[:, :, None] * axis[:, None]).clone()
    lateral[:, 0, 1] = 0
    lateral[:, 1, 0] = 0
    lateral[:, :, 2] = 0
    lateral[:, 2, :] = 0
    # Retain a tiny positive thickness in the image-plane controls.
    lateral[:, 2, 2] = (1.0e-7 * z).square()
    if (lateral.diagonal(dim1=1, dim2=2) <= 0).any():
        raise ValueError("Invalid transverse variance")
    variance = (sd * z / d.shape[1]).square()
    return native, lateral, variance


def disk_average_sheet(d, params, radius):
    """Match the mean image covariance but remove its angular variation.

    A uniform unit disk has coordinate variance 1/4. In the same inverse
    depth gauge as bounded_sheet, add this mean variance tangentially.
    The baseline still learns a different radius response at every pixel.
    """
    t = bounded_sheet(d, params, "tangent")
    z = (2 + d).reciprocal()
    sigma = 0.025 * torch.exp(2.5 * params[5])
    v = (z / d.shape[1] * 0.5 * radius * sigma).square()
    diag = torch.stack([v, v, torch.zeros_like(v)], -1).reshape(-1, 3)
    return (*t[:4], t[4] + torch.diag_embed(diag))


def render(
    scene,
    settings,
    disk,
    *,
    base_mode="adaptive",
    obs_mode="adaptive",
    chunk=16,
    rays=False,
    per_ray=False,
    slopes=None,
    near_mode=None,
    near_axes=None,
):
    """Camera-space Gaussians reusable across all settings. Returns linear RGB.
    With rays=True also returns the per-ray foreground and the actual weight of
    the observations after foreground occlusion, before pupil integration.
    """
    if rays and per_ray:
        raise ValueError("Request either per-ray signals or averaged RGB and ownership weights")
    share = None
    if base_mode in ("slanted", "reversed"):
        if slopes is None:
            if not isinstance(scene, SampledSurface) or scene.slopes is None:
                raise ValueError("Directional GS requires per-pixel correlations")
            slopes = scene.slopes
        if base_mode == "reversed":
            slopes = -slopes
        sensor = scene.base if isinstance(scene, SampledSurface) else scene
        if slopes.shape != (1, 4, *sensor.d.shape[-2:]):
            raise ValueError("Invalid covariance field")
        slopes = slopes[0].reshape(2, 2, *slopes.shape[-2:])
    if isinstance(scene, Layers):
        base, obs = scene, None
    elif obs_mode == "merged":
        base, obs = scene.merged(), None
        share = scene.opacity[0]
    else:
        base, obs = scene.base, scene
    if len(base.d) != 1 or base.hidden is not None:
        raise ValueError("One scene at a time")
    m = len(settings)
    if disk.ndim == 2:
        disk = disk.expand(m, -1, -1)
    if base_mode == "isotropic" and m > 1:
        values = [
            render(
                scene,
                ctrl[None],
                u,
                base_mode=base_mode,
                obs_mode=obs_mode,
                near_mode=near_mode,
                near_axes=near_axes,
                chunk=chunk,
                rays=rays,
                per_ray=per_ray,
            )
            for ctrl, u in zip(settings, disk, strict=True)
        ]
        if rays:
            return tuple(torch.cat(v, 0) for v in zip(*values, strict=True))
        return torch.cat(values, 0)
    pts = (settings[:, None, 1:] * disk).flatten(0, 1).float()
    targets = settings[:, 0, None].expand(*disk.shape[:2]).flatten().float()
    h, w = base.d.shape[-2:]
    params = base.gs[0].reshape(2, 6, h, w)
    textures = [torch.cat([base.fg, base.alpha], 1)[0], base.bg[0]]
    if rays and share is not None:
        textures[1] = torch.cat([textures[1], share], 0)
    ds = list(base.d[0].unbind(0))
    modes = [base_mode, base_mode]
    vs = list(params.unbind(0))
    if obs is not None:
        textures.append(torch.cat([obs.rgb * obs.opacity, obs.opacity], 1)[0])
        ds.append(ds[1] if obs_mode == "tied" else obs.disparity[0, 0])
        vs.append(obs.gs[0])
        modes.append("adaptive" if obs_mode == "tied" else obs_mode)
    rep = [
        directional_sheet(d, v, slopes[j])
        if mode in ("slanted", "reversed")
        else disk_average_sheet(d, v, settings[0, 1])
        if mode == "isotropic"
        else sheet(d, v, mode)
        for j, (d, v, mode) in enumerate(zip(ds, vs, modes, strict=True))
    ]
    blocker = base.blocker
    if near_mode is None:
        near_mode = "adaptive" if base.blocker_axes is not None else "fixed"
    if near_axes is None:
        near_axes = base.blocker_axes
    if blocker is not None:
        top, depth = blocker
        if near_axes is None and near_mode != "fixed":
            raise ValueError("A non-default near surface needs its own Gaussian controls")
        near = params[0] if near_axes is None else near_axes
        if near.shape != (6, h, w):
            raise ValueError("Wrong nearest-layer control shape")
        wall = sheet(depth, near, near_mode)
    elif near_axes is not None:
        raise ValueError("Cannot attach controls to an absent surface")
    colors = []
    coverage = []
    for i in range(0, len(pts), chunk):
        p, t = pts[i : i + chunk], targets[i : i + chunk]
        maps = [
            splat(d, tex, v, r, mode, p, t, sparse=k == 2, far=base.far if k == 1 else None)
            for k, (d, tex, v, r, mode) in enumerate(zip(ds, textures, vs, rep, modes, strict=True))
        ]
        front, back = maps[:2]
        if rays and share is not None:
            back = back[:, :3]
        T = 1 - front[:, 3:4]
        if obs is not None:
            middle = maps[2]
            back = middle[:, :3] + (1 - middle[:, 3:]) * back
        rgb = front[:, :3] + T * back
        if blocker is not None:
            nearest = splat(depth, top, near, wall, near_mode, p, t)
            rgb = nearest[:, :3] + (1 - nearest[:, 3:]) * rgb
        colors.append(rgb)
        if rays:
            weight = maps[2][:, 3:] * T if obs is not None else torch.zeros_like(T)
            if share is not None:
                weight = maps[1][:, 3:4] * T
            if blocker is not None:
                weight = weight * (1 - nearest[:, 3:])
            coverage.append(torch.cat([1 - T, weight], 1))
    signals = torch.cat(colors, 0).reshape(m, disk.shape[1], 3, h, w)
    if per_ray:
        return signals
    result = signals.mean(1)
    if rays:
        return result, torch.cat(coverage, 0).reshape(m, disk.shape[1], 2, h, w)
    return result


def aperture_fields(scene, settings, disk, *, base_mode="adaptive", chunk=8):
    """Three *linear* attributes instead of RGB for individual pupil rays.

    Channel 0 is an opacity-weighted first moment of projected inverse depth
    (not the exact intersection with an ellipsoid). Channels 1 and 2 are
    near coverage and the post-occlusion mixture weight of donor radiance.
    Run the same layer projection, hole fallback and transmission operations
    used by the colour render. The field pass is not needed at deployment.
    """
    if not isinstance(scene, SampledSurface) or scene.base.blocker is not None:
        raise ValueError("Requires the two surfaces from a learned backing query")
    base = scene.base
    p = base.alpha
    zero = torch.zeros_like(p)
    front = torch.cat([p * base.d[:, :1], p, zero], 1)
    rear = torch.cat([base.d[:, 1:], zero, scene.opacity], 1)
    signals = replace(base, fg=front, bg=rear)
    return render(
        signals, settings, disk, base_mode=base_mode, chunk=chunk, per_ray=True, slopes=scene.slopes
    )
