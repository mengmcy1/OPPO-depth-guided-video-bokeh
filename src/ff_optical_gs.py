"""Lens-independent, two-surface Gaussian predictions from frozen RGB video controls.

Each example carries its intended signed focus separation, in pixels. A unit
disparity interval means the complete focus pull. The scene network cannot see
the requested focus, f-number, reference image, geometry labels or scene id.
"""

import math
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from .aperture_renderer import linear_to_srgb, srgb_to_linear
from .ff_shutter import ShutterPlate, box, donor, feasible


@dataclass
class ObservationLayer:
    """A camera-aligned bank with actual Gaussian opacity and a centre rendering."""

    sheet: tuple
    rgb: torch.Tensor
    depth: torch.Tensor
    center: torch.Tensor
    axes: torch.Tensor

    def over(self, back):
        return self.center[:, :3] + (1.0 - self.center[:, 3:]) * back


@dataclass
class Layers:
    # All fields NCHW, near and far packed in channels for spatial parameters.
    fg: torch.Tensor  # premultiplied linear RGB
    bg: torch.Tensor  # straight linear RGB
    alpha: torch.Tensor  # separate from Gaussian interpolation weight
    d: torch.Tensor  # near, far inverse depth in focus-pair units
    gs: torch.Tensor  # two sets of six controls interpreted by the chosen primitive family
    use: torch.Tensor  # two source-evidence fractions; diagnostics only

    blocker: tuple[torch.Tensor, torch.Tensor] | None = None

    hidden: ObservationLayer | None = None
    blocker_axes: torch.Tensor | None = None  # 6 x H x W, None keeps the original fixed occluder
    far: tuple[torch.Tensor, torch.Tensor] | None = None  # continued far side of the backing, for its gaps only

    def background(self):
        if self.hidden is not None:
            return self.hidden.over(self.bg)
        return self.bg

    def collapse(self):
        return replace(self, bg=self.background(), hidden=None)

    def pinhole(self):
        obs = self.fg + (1 - self.alpha) * self.background()
        if self.blocker is not None:
            top, _ = self.blocker
            obs = top[None, :3] + (1 - top[None, 3:]) * obs
        return obs


def unpack(x):
    """Byte input: RGB, normalized disparity, signed mask distance, optional groups of five source features."""
    v = x.float() / 255
    return v[:, :3], v[:, 3:4], (x[:, 4:5].float() - 128) / 5, v[:, 5:]


def signals(rgb, dist, q):
    # Source-only initialization shared with the deployed shutter model.
    fg, nf = donor(rgb, dist > 3)
    bg, nb = donor(rgb, dist < -3)
    diff = fg - bg
    prior = (0.5 + dist * 0.09).clamp(0, 1)
    conf = (torch.minimum(nf, nb) * 12).clamp(0, 1)
    occ = (((rgb - bg) * diff).sum(1, keepdim=True) + 0.005 * prior) / (
        diff.square().sum(1, keepdim=True) + 0.005
    )
    appearance = torch.cat(
        (
            2 * rgb - 1,
            10 * (rgb - box(rgb, 3)),
            2 * fg - 1,
            2 * bg - 1,
            4 * (rgb - bg),
            (dist / 12).clamp(-1, 1),
            2 * occ.clamp(0, 1) - 1,
            conf,
        ),
        1,
    ).clamp(-2, 2)
    # A soft minimum estimates the local surface behind a nearer sample.
    weight = torch.exp(-q * 7)
    stats = box(torch.cat([q * weight, weight], 1), 31)
    far = torch.minimum(q, stats[:, :1] / stats[:, 1:].clamp_min(1e-6))
    geometry = torch.cat(
        [
            2 * q - 1,
            2 * far - 1,
            3 * (q - far),
            5 * (q - box(q, 5)),
            5 * (q - box(q, 21)),
            (dist / 5).clamp(-1, 1),
        ],
        1,
    ).clamp(-2, 2)
    return appearance, geometry, bg, far


class SurfaceQuery(nn.Module):
    """Two target-keyed queries over the same four observations plus a null slot.

    The keys refer to local RGB/flow matches, not global learned scene IDs.
    Values retain disparity and reprojection confidence as well as colour.
    """

    def __init__(self):
        super().__init__()
        self.query = nn.Conv2d(24, 18, 1)
        self.keys = nn.Sequential(nn.Conv2d(10, 16, 1), nn.SiLU(), nn.Conv2d(16, 16, 1))
        self.decode = nn.Sequential(nn.Conv2d(24 + 2 * 13, 32, 1), nn.SiLU(), nn.Conv2d(32, 18, 1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, features, raw, q, bank):
        n, _, h, w = raw.shape
        obs = bank.reshape(n, 4, 5, h, w)
        color = obs[:, :, :3]
        confidence = obs[:, :, 4:5]
        v = torch.cat(
            [
                2 * color - 1,
                3 * (color - raw[:, None]),
                2 * obs[:, :, 3:4] - 1,
                3 * (obs[:, :, 3:4] - q[:, None]),
                confidence,
                (color - raw[:, None]).abs().mean(2, keepdim=True),
            ],
            2,
        )
        keys = self.keys(v.flatten(0, 1)).reshape(n, 4, 16, h, w).float()
        queries = self.query(features).float().reshape(n, 2, 9, h, w)
        logits = (queries[:, :, None, :8] * keys[:, None, :, :8]).sum(3) / math.sqrt(8)
        logits = logits.masked_fill(confidence[:, None, :, 0] == 0, -1e4)
        weights = torch.softmax(torch.cat([logits, queries[:, :, 8:]], 2), 2)[:, :, :4]
        values = torch.cat(
            [keys[:, :, 8:], color - raw[:, None], obs[:, :, 3:4] - q[:, None], confidence], 2
        )
        context = (weights[:, :, :, None] * values[:, None]).sum(2).flatten(1, 2)
        delta = self.decode(torch.cat([features, context], 1)).float()
        use = weights.sum(2)
        return delta * use.amax(1, keepdim=True), use


class EvidenceQuery(nn.Module):
    """A frozen predictor can be changed only by differences from actual neighbours.

    Each of two surface queries pools residual RGB and disparity samples.
    A null key handles absent observations. Bias-free layers applied to
    differences make the response to a self copy exactly zero.
    """

    def __init__(self):
        super().__init__()
        self.query = nn.Conv2d(24, 18, 1)
        self.keys = nn.Sequential(nn.Conv2d(10, 24, 1), nn.SiLU(), nn.Conv2d(24, 16, 1))
        self.value = nn.Sequential(
            nn.Conv2d(8, 20, 1, bias=False), nn.SiLU(), nn.Conv2d(20, 8, 1, bias=False)
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(32, 18, 3, padding=1, bias=False),
        )
        nn.init.zeros_(self.fuse[-1].weight)

    def forward(self, features, raw, q, bank):
        n, _, h, w = raw.shape
        if bank.shape[1] == 0 or bank.shape[1] % 5:
            raise ValueError("Missing or incomplete observations")
        sources = bank.shape[1] // 5
        obs = bank.reshape(n, sources, 5, h, w)
        conf = obs[:, :, 4:5]
        diff = torch.cat([obs[:, :, :3] - raw[:, None], obs[:, :, 3:4] - q[:, None]], 2)
        value = torch.cat((diff, diff * conf), 2)
        values = self.value((4 * value).flatten(0, 1)).float().reshape(n, sources, 8, h, w)
        info = torch.cat([obs, 4 * diff, 4 * diff.abs().mean(2, keepdim=True)], 2)
        keys = self.keys(info.flatten(0, 1)).reshape(n, sources, 2, 8, h, w).float()
        feat = self.query(features).float().reshape(n, 2, 9, h, w)
        logits = (keys.transpose(1, 2) * feat[:, :, None, :8]).sum(3) / math.sqrt(8)
        logits = logits.masked_fill(conf[:, None, :, 0] == 0, -1e4)
        weights = torch.softmax(torch.cat((logits, feat[:, :, 8:]), dim=2), dim=2)[:, :, :sources]
        context = (weights[:, :, :, None] * values[:, None]).sum(2).flatten(1, 2)
        return self.fuse(context).float(), weights.sum(2)


def with_thickness(gs, mode):
    """Preserve all other attributes while removing or misplacing the thickness."""
    n, _, h, w = gs.shape
    v = gs.reshape(n, 2, 6, h, w)
    s = v[:, :, 5:6]
    if mode == "average":
        # Mean thickness in physical parameter space, not the mean log.
        s = (2.5 * s).exp().mean((-2, -1), keepdim=True).log().div(2.5).expand_as(s)
    elif mode == "roll":
        s = s.roll(w // 2, -1)
    elif mode == "swap":
        s = s.flip(1)
    elif mode == "front_only":
        s = torch.cat([s[:, :1], torch.full_like(s[:, 1:], -1)], 1)
    elif mode == "back_only":
        s = torch.cat([torch.full_like(s[:, :1], -1), s[:, 1:]], 1)
    else:
        raise ValueError(mode)
    return torch.cat([v[:, :, :5], s], 2).reshape_as(gs)


class BackgroundQuery(nn.Module):
    """Fetch a measured background colour with the predicted sheet as a safe null slot.

    No free RGB correction. Every alternative uses a real source-frame colour.
    Non-overlapping and duplicate target slots have exactly zero effect. The
    update is continuous in predicted foreground coverage, including pinhole.
    """

    def __init__(self):
        super().__init__()
        self.q = nn.Sequential(nn.Conv2d(34, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, 17, 1))
        self.k = nn.Sequential(nn.Conv2d(12, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 16, 1))
        with torch.no_grad():
            self.q[-1].bias[-1] = 3.0

    def forward(self, features, raw, q, bank, layers):
        n, _, h, w = raw.shape
        if not bank.shape[1] or bank.shape[1] % 5:
            raise ValueError("No valid query slots")
        obs = bank.reshape(n, -1, 5, h, w)
        rgb = obs[:, :, :3]
        plate = display(layers.bg)
        conf = obs[:, :, 4:5]
        diff = rgb - raw[:, None]
        cue = torch.cat(
            [
                rgb,
                3 * diff,
                3 * (rgb - plate[:, None]),
                obs[:, :, 3:4],
                3 * (obs[:, :, 3:4] - q[:, None]),
                conf,
            ],
            2,
        )
        keys = self.k(cue.flatten(0, 1)).float().reshape(n, -1, 16, h, w)
        v = torch.cat([features, raw, q, layers.alpha, layers.d, plate], 1)
        query = self.q(v).float()
        logits = (keys * query[:, None, :16]).sum(2) * 0.25
        allowed = (conf[:, :, 0] > 0) & (diff.abs().amax(2) > 0)
        logits = logits.masked_fill(~allowed, -1e4)
        attention = torch.softmax(torch.cat([logits, query[:, 16:]], 1), 1)
        mass = attention[:, :-1, None] * layers.alpha[:, None].square()
        rgb_linear = srgb_to_linear(rgb)
        return self.decode(layers, features, keys, rgb_linear, mass, raw)

    def decode(self, layers, features, keys, rgb_linear, mass, raw):
        picked = layers.bg + (mass * (rgb_linear - layers.bg[:, None])).sum(1)
        bg, fg = feasible(srgb_to_linear(raw), picked, layers.alpha)
        weight = mass.sum(1)
        active = weight > 0
        bg = torch.where(active, bg, layers.bg)
        fg = torch.where(active, fg, layers.fg)
        return replace(layers, fg=fg, bg=bg, use=torch.cat([torch.zeros_like(weight), weight], 1))


class GaussianQuery(BackgroundQuery):
    """Decode a *separately projected* partial surface between the two base layers.

    Density is used directly in alpha compositing. It never goes through
    the sheet-normalization denominator. The color source and null slot
    follow BackgroundQuery. The base network can stay entirely frozen.
    """

    def __init__(self):
        super().__init__()
        self.placement = nn.Sequential(nn.Conv2d(24 + 16, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 5, 1))
        nn.init.zeros_(self.placement[-1].weight)
        nn.init.zeros_(self.placement[-1].bias)

    def decode(self, layers, features, keys, colors, mass, raw):
        strength = mass.sum(1)
        selected = mass / strength[:, None].clamp_min(1.0e-8)
        color = (selected * colors).sum(1)
        pooled = (selected * keys).sum(1)
        delta = self.placement(torch.cat([features, pooled], 1)).float()
        t = delta[:, :1].sub(2).sigmoid()
        depth = torch.lerp(layers.d[:, 1:], layers.d[:, :1], t)
        opacity = 0.94 * strength
        # Keep the centre radiance physically feasible even for dark edges.
        # Adding p(C-B) to the backing subtracts p*(1-a)*(C-B) from F_pm.
        move = (1 - layers.alpha) * (color - layers.bg)
        room = torch.where(move > 0, layers.fg, layers.alpha - layers.fg).clamp_min(0)
        limit = torch.where(move.abs() > 1.0e-7, room / move.abs().clamp_min(1.0e-7), torch.ones_like(room))
        opacity = torch.minimum(opacity, limit.amin(1, keepdim=True))
        if len(depth) != 1:
            raise ValueError("A scene holds one set of camera-space Gaussians")
        d = depth[0, 0]
        # The widest central-view sigma is .275. A nonzero axial axis
        # broadens only oblique rays. Subthreshold opacities have no support.
        narrow = delta[0, 1:].tanh()
        fields = torch.stack(
            (
                torch.zeros_like(d),
                torch.zeros_like(d),
                (-0.1 + 0.025 * narrow[0]) / 0.032,
                (-0.1 + 0.025 * narrow[1]) / 0.032,
                narrow[2],
                narrow[3],
            )
        )
        sheet = ray_sheet(d, fields, mode="axial")
        sheet = (*sheet[:3], opacity.flatten().contiguous(), sheet[4])
        center = project(sheet, color[0], d.new_zeros(1, 2), d.new_zeros(1), None)
        hidden = ObservationLayer(sheet, color[0], depth, center, fields)
        # Enforce the observed central pixel without changing aperture rays
        # or bypassing the pinhole check. The same F_pm is used on all rays.
        fg = layers.fg - (1.0 - layers.alpha) * (hidden.over(layers.bg) - layers.bg)
        return replace(
            layers, fg=fg, hidden=hidden, use=torch.cat([torch.zeros_like(strength), center[:, 3:]], 1)
        )


class OpticalGS(nn.Module):
    """Warm-start the exposure decomposition; gradients update encoder, decoders and GS."""

    def __init__(self, query="none"):
        super().__init__()
        if query not in ("none", "color", "joint", "delta", "select", "emit"):
            raise ValueError(query)
        self.mode = query
        self.shutter = ShutterPlate()
        self.condition = nn.Conv2d(6, 24, 3, padding=1)
        self.attributes = nn.Conv2d(24, 14, 1)
        reader = {
            "joint": SurfaceQuery,
            "color": SurfaceQuery,
            "delta": EvidenceQuery,
            "select": BackgroundQuery,
            "emit": GaussianQuery,
        }
        self.reader = reader[query]() if query != "none" else None
        for layer in [self.condition, self.attributes]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, *, evidence=None):
        raw, q, dist, bank = unpack(x)
        if evidence is None:
            evidence = "joint" if self.mode in ("delta", "select", "emit") else self.mode
        if evidence not in ("none", "color", "joint", "geometry"):
            raise ValueError(evidence)
        app, geo, bg, far = signals(raw, dist, q)
        net = self.shutter

        def cat(a, b):
            return torch.cat([a, F.interpolate(b, a.shape[-2:], mode="bilinear", align_corners=False)], 1)

        a = net.a(app) + self.condition(geo)
        b = net.b(a)
        f = net.u0(cat(a, net.u1(cat(b, net.c(b)))))
        base = net.out(f).float()
        params = self.attributes(f).float()
        use = torch.zeros_like(params[:, :2])
        if self.reader is not None and self.mode not in ("select", "emit") and evidence != "none":
            delta, use = self.reader(f, raw, q, bank)
            if evidence in ("joint", "geometry"):
                params = params + delta[:, :14]
                base = torch.cat([base[:, :1] + delta[:, 14:15], base[:, 1:]], 1)
            if evidence in ("joint", "color"):
                base = torch.cat([base[:, :2], base[:, 2:] + delta[:, 15:]], 1)
        # Soft prior; wrong coarse segmentations can be overridden.
        alpha = torch.sigmoid(0.35 * dist.clamp(-14, 14) + base[:, :1])
        guess = torch.lerp(raw, bg, torch.sigmoid(base[:, 1:2] + 0.24 * dist)) + 0.35 * base[:, 2:].tanh()
        linear = srgb_to_linear(raw)
        rear, fg = feasible(linear, srgb_to_linear(guess.clamp(0, 1)), alpha)
        # Two depths, not one depth mixed at an edge. Make the rear slot
        # the visible one where the near layer has negligible alpha.
        q_front = torch.maximum(q, 0.86 * alpha)
        q_back = torch.lerp(q, far, alpha)
        front = (q_front + 2.5 * (params[:, :1] / 2.5).tanh()).clamp(-0.95, 4)
        back = (q_back + 2.5 * (params[:, 1:2] / 2.5).tanh()).clamp(-0.95, 4)
        inv = torch.cat([torch.maximum(front, back), back], 1)
        layers = Layers(fg, rear, alpha, inv, params[:, 2:].tanh(), use)
        if self.mode in ("select", "emit") and evidence in ("joint", "color"):
            return self.reader(f, raw, q, bank, layers)
        return layers


def display(v):
    return linear_to_srgb(v.clamp(0, 1)).clamp(0, 1)


def pull_views(texture, d, points, targets):
    """Bilinear backward warp; identical input layers and lens positions."""
    _, h, w = texture.shape
    y, x = torch.meshgrid(torch.arange(h, device=d.device), torch.arange(w, device=d.device), indexing="ij")
    pos = torch.stack([x, y], -1).float() + 0.5
    shift = points[:, None, None, :] * (d[None, :, :, None] - targets[:, None, None, None])
    grid = (pos + shift) * pos.new_tensor([2 / w, 2 / h]) - 1
    return F.grid_sample(
        texture[None].expand(len(points), -1, -1, -1), grid, align_corners=False, padding_mode="border"
    )


def push_views(texture, d, points, targets, hole, params=None, *, offset_gain=None):
    """Bilinear forward splat with the same two layers, rays and empty-pixel fallback.

    No Gaussian kernels or sorting. Optional subpixel positions and weights
    give a stricter control for learned splat centres, independent of shape.
    """
    c, h, w = texture.shape
    y, x = torch.meshgrid(torch.arange(h, device=d.device), torch.arange(w, device=d.device), indexing="ij")
    u, v = points.T[:, :, None, None] * (targets[:, None, None] - d[None])[None]
    flow = torch.stack([x + u, y + v], 1)
    ramp = torch.ones_like(d)
    if params is not None:
        offset = 0.32 * params[:2]
        if offset_gain is not None:
            offset = offset * offset_gain[:, None, None, None]
        flow = flow + offset
        ramp = (0.8 * params[5]).exp()
    a = flow.floor()
    tx, ty = flow.unbind(1)
    ix, iy = a.unbind(1)
    val = torch.cat([texture * ramp, ramp[None]], 0).view(1, c + 1, -1)
    acc = d.new_zeros((len(points), c + 1, h * w))
    for j in (0, 1):
        for i in (0, 1):
            xx = ix + i
            yy = iy + j
            valid = (xx >= 0) & (yy >= 0) & (xx < w) & (yy < h)
            wt = (1 - (tx - xx).abs()) * (1 - (ty - yy).abs()) * valid
            idx = (xx + w * yy).flatten(1).long().clamp_(0, h * w - 1)[:, None, :]
            acc.scatter_add_(2, idx.expand(-1, c + 1, -1), wt.flatten(1)[:, None] * val)
    values = acc.reshape(-1, c + 1, h, w)
    weights = values[:, -1:]
    return torch.where(weights > 1e-6, values[:, :c] / weights.clamp_min(1e-6), hole)


def gaussian_sheet(d, params):
    """Backproject the sensor grid once, using a common positive inverse-depth gauge.

    fx=width and 1/Z=2+d. An aperture shift a/fx and the off-axis principal
    point adjustment give a net image displacement of a*(target-d), in pixels.
    """
    h, w = d.shape
    y, x = torch.meshgrid(torch.arange(h, device=d.device), torch.arange(w, device=d.device), indexing="ij")
    z = (2 + d).reciprocal()
    dx, dy, lx, ly, r, op = params.unbind(0)
    u = (x + 0.5 + 0.32 * dx - 0.5 * w) / w
    v = (y + 0.5 + 0.32 * dy - 0.5 * h) / w
    xyz = torch.stack([u * z, v * z, z], -1)
    # Thin ellipsoids with bounded in-plane aspect and learned orientation.
    sigma = 0.35 * z / w
    scales = torch.stack([sigma * (0.57 * lx).exp(), sigma * (0.57 * ly).exp(), sigma * 0.01], -1)
    half = r * (math.pi / 4)
    zero = torch.zeros_like(half)
    rotation = torch.stack([half.cos(), zero, zero, half.sin()], -1)
    density = 0.09 * (0.8 * op).exp()
    return tuple(v.flatten(0, 1).contiguous() for v in (xyz, rotation, scales, density))


def ray_factors(d, params, mode):
    """Three 3D axes in the basis of a pixel and its central ray.

    Projecting back to the source cancels all components parallel to the
    central ray. At lens position (a,b), those components project exactly
    to (a,b) * slope. This parameterizes angular anisotropy without a
    focus-dependent network or per-ray changes to any Gaussian.
    """
    h, w = d.shape
    y, x = torch.meshgrid(torch.arange(h, device=d.device), torch.arange(w, device=d.device), indexing="ij")
    z = (2 + d).reciprocal()
    ray = torch.stack([(x + 0.5 - 0.5 * w) / w, (y + 0.5 - 0.5 * h) / w, torch.ones_like(z)], -1)
    xyz = ray * z[..., None]
    gx, gy, lx, ly, r, s = params.unbind(0)
    zero = torch.zeros_like(z)
    # Maximum screen sigma is .382. At density .09 and eps2d=.0015 even
    # the nearest other centre remains below the gsplat alpha cutoff 1/255.
    sx = (0.35 + 0.032 * lx) * z / w
    sy = (0.35 + 0.032 * ly) * z / w
    angle = r * (math.pi / 2)
    left = torch.stack([sx * angle.cos(), sx * angle.sin(), zero], -1)
    top = torch.stack([-sy * angle.sin(), sy * angle.cos(), zero], -1)
    direction = ray * z.square()[..., None]
    if mode in ("ray", "slant"):
        left = left + direction * (0.20 * gx)[..., None]
        top = top + direction * (0.20 * gy)[..., None]
    thickness = 0.025 * (2.5 * s).exp() if mode in ("ray", "axial") else torch.full_like(z, 0.0001)
    third = direction * thickness[..., None]
    return xyz, torch.stack([left, top, third], -1)


def flat_sheet(d, params, radius):
    """2-D control. Retain the mean projected covariance, erase its directional change.

    For a uniform circular pupil E[a a^T] = (R^2/4) I. Replace the
    axial contribution of the Gaussian by this view-independent variance.
    Same predicted per-pixel thickness, depth, tangential widths and opacity.
    """
    z = (2 + d).reciprocal()
    w = d.shape[1]
    _, _, lx, ly, r, s = params.unbind(0)
    var = (0.5 * radius * 0.025 * (2.5 * s).exp()).square()
    sx = ((0.35 + 0.032 * lx).square() + var).sqrt() * z / w
    sy = ((0.35 + 0.032 * ly).square() + var).sqrt() * z / w
    angle = r * (math.pi / 2)
    zero = torch.zeros_like(z)
    x = torch.stack([sx * angle.cos(), sx * angle.sin(), zero], -1)
    y = torch.stack([-sy * angle.sin(), sy * angle.cos(), zero], -1)
    xyz, basis = ray_factors(d, params, "center")
    return sheet_from_basis(d, xyz, torch.stack([x, y, basis[..., 2]], -1))


def bounded_sheet(d, params, mode="adaptive"):
    """Subpixel centre and independent density, with a central-ray constraint.

    At the principal view a neighbouring pixel centre must miss every
    Gaussian. Bound the widest eigenaxis by the distance to the closest
    *other* pixel centre and the rasterizer's 1/255 alpha support. Keep
    the third direction aligned with the displaced ray, so axial bandwidth
    becomes visible only when looking from a point on the pupil.
    """
    h, w = d.shape
    y, x = torch.meshgrid(torch.arange(h, device=d.device), torch.arange(w, device=d.device), indexing="ij")
    z = (2 + d).reciprocal()
    dx, dy, lx, ly, log_weight, band = params.unbind(0)
    du, dv = 0.20 * dx, 0.20 * dy
    if mode == "aligned":
        du, dv = torch.zeros_like(du), torch.zeros_like(dv)
    ray = torch.stack([(x + du + 0.5 - 0.5 * w) / w, (y + dv + 0.5 - 0.5 * h) / w, torch.ones_like(z)], -1)
    xyz = ray * z[..., None]
    density = 0.09 * (0.8 * log_weight).exp()
    # Include the projected low-pass variance and a small fp32 margin.
    nearest = 1 - torch.maximum(du.abs(), dv.abs()) - 0.01
    cap = (nearest.square() / (2 * (255 * density).log()) - 0.0015).sqrt()
    sx = torch.minimum(0.35 * (0.42 * lx).exp(), cap) * z / w
    sy = torch.minimum(0.35 * (0.42 * ly).exp(), cap) * z / w
    zero = torch.zeros_like(z)
    u = torch.stack([sx, zero, zero], -1)
    v = torch.stack([zero, sy, zero], -1)
    thickness = 0.025 * (2.5 * band).exp() if mode != "tangent" else torch.full_like(z, 0.0001)
    third = ray * (z.square() * thickness)[..., None]
    out = sheet_from_basis(d, xyz, torch.stack([u, v, third], -1))
    return (*out[:3], density.flatten().contiguous(), out[4])


def ray_sheet(d, params, mode="ray"):
    xyz, U = ray_factors(d, params, mode)
    return sheet_from_basis(d, xyz, U)


def sheet_from_basis(d, xyz, U):
    # Form the six covariance entries in fp32 (avoid TF32 cancellation
    # between the tilted axes and camera projection at the image edge).
    v = U.reshape(-1, 3, 3)
    cov = (v[:, :, None, :] * v[:, None, :, :]).sum(-1).contiguous()
    return xyz.reshape(-1, 3), None, None, d.new_full((d.numel(),), 0.09), cov


def project(sheet, texture, points, targets, hole, *, attributes=None):
    from gsplat import rasterization

    n = len(points)
    c, h, w = texture.shape
    view = torch.eye(4, device=points.device)[None].repeat(n, 1, 1)
    view[:, :2, 3] = -points / w
    k = torch.eye(3, device=points.device)[None].repeat(n, 1, 1)
    k[:, 0, 0] = k[:, 1, 1] = w
    k[:, 0, 2] = 0.5 * w + points[:, 0] * (2 + targets)
    k[:, 1, 2] = 0.5 * h + points[:, 1] * (2 + targets)
    col = texture.permute(1, 2, 0).reshape(-1, c).contiguous() if attributes is None else attributes
    if col.shape != (len(sheet[0]), c):
        raise ValueError("One attribute vector per projected Gaussian required")
    cov = sheet[4] if len(sheet) == 5 else None
    y, alpha, _ = rasterization(
        *sheet[:4],
        col,
        view,
        k,
        w,
        h,
        packed=False,
        covars=cov,
        rasterize_mode="antialiased",
        eps2d=0.0015,
        near_plane=1e-4,
        far_plane=1e4,
    )
    if hole is None:
        return torch.cat((y, alpha), -1).permute(0, 3, 1, 2)
    # Preserve the denominator gradient. Detaching it biases density and
    # footprint learning even when the observed colour is constant.
    value = torch.where(alpha > 1e-6, y / alpha.clamp_min(1e-6), hole.permute(0, 2, 3, 1))
    return value.permute(0, 3, 1, 2)


def render_one(layers, settings, disk, method="gs", chunk=16, *, visibility=False):
    """Render all (normalized focus, radius) pairs with one set of Gaussians.

    settings is [cases,2]; disk is [samples,2] or [cases,samples,2].
    No post-render residual and no label-dependent replacement.
    """
    assert len(layers.d) == 1
    if method == "collapse":
        if layers.hidden is None:
            raise ValueError("Expected an extra observation layer")
        return render_one(layers.collapse(), settings, disk, "adaptive", chunk, visibility=visibility)
    middle_operator = "splat"
    middle_sheet = None if layers.hidden is None else layers.hidden.sheet
    if method in ("hidden_push", "hidden_pull", "coplane", "thin_middle"):
        if layers.hidden is None:
            raise ValueError("Separate observation layer required")
        middle_operator, method = method, "adaptive"
        if middle_operator in ("coplane", "thin_middle"):
            depth = layers.d[0, 1] if middle_operator == "coplane" else layers.hidden.depth[0, 0]
            mode = "axial" if middle_operator == "coplane" else "center"
            middle = ray_sheet(depth, layers.hidden.axes, mode)
            middle_sheet = (*middle[:3], layers.hidden.sheet[3], middle[4])
    cases = len(settings)
    disk = disk.expand(cases, -1, -1) if disk.ndim == 2 else disk
    if method == "flat" and cases > 1:
        results = [
            render_one(layers, s[None], q, method, chunk, visibility=visibility)
            for s, q in zip(settings, disk)
        ]
        if visibility:
            return tuple(torch.cat(seq, 0) for seq in zip(*results))
        return torch.cat(results, 0)
    pts = (settings[:, None, 1:] * disk).flatten(0, 1).float()
    f = settings[:, 0, None].expand(-1, disk.shape[1]).flatten().float()
    textures = [torch.cat([layers.fg, layers.alpha], 1)[0], layers.bg[0]]
    ds = layers.d[0]
    if method in ("average", "roll", "swap", "front_only", "back_only"):
        layers = replace(layers, gs=with_thickness(layers.gs, method))
        method = "ray"
    if method not in (
        "gs",
        "fixed",
        "pull",
        "push",
        "push_param",
        "adaptive",
        "tangent",
        "aligned",
        "flat",
        "ray",
        "axial",
        "slant",
        "center",
    ):
        raise ValueError(method)
    params = layers.gs[0].reshape(2, 6, *ds.shape[-2:])
    if method not in ("pull", "push", "push_param"):
        if method == "fixed":
            params = torch.zeros_like(params)
        if method in ("adaptive", "tangent", "aligned"):
            sheets = [bounded_sheet(ds[i], params[i], method) for i in (0, 1)]
        elif method == "flat":
            sheets = [flat_sheet(ds[i], params[i], settings[0, 1]) for i in (0, 1)]
        elif method in ("ray", "axial", "slant", "center"):
            sheets = [ray_sheet(ds[i], params[i], method) for i in (0, 1)]
        else:
            sheets = [gaussian_sheet(ds[i], params[i]) for i in (0, 1)]
    if layers.blocker is not None:
        color, at = layers.blocker
        extra = gaussian_sheet(at, torch.zeros_like(params[0]))
    out = []
    alphas = []
    for off in range(0, len(f), chunk):
        p, t = pts[off : off + chunk], f[off : off + chunk]
        views = []
        for i, texture in enumerate(textures):
            sampled = pull_views(texture, ds[i], p, t)
            if method in ("push", "push_param"):
                sampled = push_views(
                    texture, ds[i], p, t, sampled, params[i] if method == "push_param" else None
                )
            elif method != "pull":
                sampled = project(sheets[i], texture, p, t, sampled)
            views.append(sampled)
        near, far = views
        if visibility:
            alphas.append(near[:, 3])
        if layers.hidden is not None:
            if middle_operator in ("hidden_push", "hidden_pull"):
                depth = layers.hidden.depth[0, 0]
                texture = layers.hidden.center[0]
                if middle_operator == "hidden_pull":
                    middle = pull_views(texture, depth, p, t)
                else:
                    # An absent third-layer observation is transparent.
                    holes = torch.zeros_like(texture)[None].expand(len(p), -1, -1, -1)
                    middle = push_views(texture, depth, p, t, holes)
            else:
                middle = project(middle_sheet, layers.hidden.rgb, p, t, None)
            far = middle[:, :3] + (1 - middle[:, 3:]) * far
        composed = near[:, :3] + (1 - near[:, 3:4]) * far
        if layers.blocker is not None:
            # Hold the original third-layer projection fixed across operators.
            sampled = pull_views(color, at, p, t)
            top = project(extra, color, p, t, sampled)
            composed = top[:, :3] + (1 - top[:, 3:]) * composed
        out.append(composed)
    views = torch.cat(out, 0)
    rgb = views.reshape(cases, disk.shape[1], *views.shape[1:]).mean(1)
    if visibility:
        if layers.blocker is not None:
            raise ValueError("Native K16 supervision is for the B two-layer split only")
        return rgb, torch.cat(alphas).reshape(cases, disk.shape[1], *ds.shape[-2:])
    return rgb
