"""Learn a near occluder in front of the focused track.

This is an experimental foreground layer. Training pairs are generated
online with known pre- and post-aperture plates. At inference only
the working RGB image, single-click track and signed defocus are used.
"""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .aperture_renderer import linear_to_srgb, srgb_to_linear
from .ff_defocus import block, box, smooth
from .ff_shutter import feasible


def maximum(x, k):
    r = k // 2
    y = F.max_pool2d(x, (1, k), 1, (0, r))
    return F.max_pool2d(y, (k, 1), 1, (r, 0))


class Near(NamedTuple):
    opacity: torch.Tensor
    premultiplied: torch.Tensor
    sharp: torch.Tensor
    behind: torch.Tensor
    radius: torch.Tensor
    logits: torch.Tensor
    support: torch.Tensor


class NearLayer(nn.Module):
    # Set to ignore the subject's own depth beyond its outline. See ff_rack_near.
    skip_own_rim = False

    def __init__(self, *, infer_missing=False):
        super().__init__()
        self.infer_missing = infer_missing
        if infer_missing:
            # Reject accidentally loading these weights into a decoder with the
            # original hard support constraint, despite matching tensor shapes.
            self.register_buffer("missing_depth_decoder", torch.tensor(True))
        self.enc0 = block(22, 24)
        self.enc1 = block(24, 36, 2)
        self.enc2 = block(36, 52, 2)
        self.bottom = nn.Sequential(block(52, 64, 2), block(64, 64))
        self.up2 = block(116, 48)
        self.up1 = block(84, 32)
        self.up0 = block(56, 24)
        self.out = nn.Conv2d(24, 10, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, rgb, track, signed):
        # The predictor cannot change the sign of an isolated distant surface.
        pos = signed.clamp_min(0) * (1 - track)
        high = maximum(pos, 19)
        low = -maximum(-signed, 19)
        core = ((signed > 1.0) & (track < 0.5)).float()
        group = box(torch.cat((core, rgb * core, rgb), 1), 33)
        occupancy, near, total = group.split((1, 3, 3), dim=1)
        outer = 1 - occupancy
        far = (total - near + 0.01 * rgb) / (outer + 0.01)
        donor = (near + 0.01 * rgb) / (occupancy + 0.01)
        x = torch.cat(
            (
                2 * rgb - 1,
                (rgb - box(rgb, 3)) * 8,
                2 * far - 1,
                2 * donor - 1,
                4 * (rgb - far),
                track,
                core,
                signed / 12,
                high / 12,
                low / 12,
                occupancy,
                box(track, 13),
            ),
            dim=1,
        )

        def cat(a, b):
            return torch.cat([a, F.interpolate(b, size=a.shape[-2:], mode="bilinear", align_corners=False)], 1)

        e0 = self.enc0(x.clamp(-2, 2))
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        u1 = self.up2(cat(e2, self.bottom(e2)))
        u0 = self.up1(cat(e1, u1))
        y = self.out(self.up0(cat(e0, u0))).float()
        logits = y[:, :1] + (signed - 1).clamp(-3, 3) - track
        support = smooth((high - 0.35) / 1.15)
        if self.infer_missing:
            # A missed disparity is not evidence of a missing surface.
            # The same decoder can estimate positive radii from RGB and track gaps.
            probability = logits.sigmoid()
            support = smooth(probability / 0.02)
            a = probability * support
            rs = F.softplus(high + y[:, 1:2])
        else:
            a = logits.sigmoid() * support
            rs = high * torch.exp(0.55 * torch.tanh(y[:, 1:2]))
        # Estimate the radius on the layer interior and propagate it to both sides.
        mass = a.square()
        stats = box(torch.cat([mass, mass * rs], 1), 25)
        r = (stats[:, 1:] + 0.006 * rs) / (stats[:, :1] + 0.006)
        guess = torch.lerp(rgb, far, y[:, 2:3].sigmoid()) + 0.45 * y[:, 3:6].tanh()
        sharp, pm = feasible(srgb_to_linear(rgb), srgb_to_linear(guess.clip(0, 1)), a)
        behind = torch.lerp(linear_to_srgb(sharp), far, y[:, 6:7].sigmoid()) + 0.45 * y[:, 7:10].tanh()
        return Near(a, pm, sharp, srgb_to_linear(behind.clip(0, 1)), r, logits, support)


def integrate_local(rgba, radius, points):
    """Differentiable planar reference for training with a known depth per layer."""
    n, c, h, w = rgba.shape
    y, x = torch.meshgrid(
        torch.arange(h, device=rgba.device), torch.arange(w, device=rgba.device), indexing="ij"
    )
    grid = torch.stack([x, y], -1)[None, None].float() + 0.5
    uv = grid + radius[:, None].permute(0, 1, 3, 4, 2) * points[None, :, None, None, :]
    sampling = uv * rgba.new_tensor([2 / w, 2 / h]) - 1
    # Tile only the output grid to keep the input image in memory once.
    out = F.grid_sample(rgba, sampling.reshape(n, -1, w, 2), align_corners=False, padding_mode="border")
    return out.reshape(n, c, -1, h, w).mean(2)


def merge(premul, alpha, plate):
    return premul + (1 - alpha) * plate


def influence(estimate, cover):
    # A change is necessary at out-of-focus partial visibility. A wholly
    # opaque near layer or a fully uncovered pixel keeps the original result.
    region = maximum(estimate.opacity, 17)
    amount = smooth((cover - 0.005) / 0.13) * smooth((0.999 - cover) / 0.08)
    return amount * smooth((region - 0.35) / 0.4) * smooth((estimate.radius - 0.5) / 1.5)


def project_near(state, points, projector):
    """Render variable near opacity with the same 25-child Gaussians as the base."""
    from dataclasses import replace

    from .ff_coverage_splat import child_opacity
    from .ff_disparity import local_camera
    from .layered_aperture import pixel_layer

    if len(state.opacity) != 1:
        raise ValueError("Near projection requires one camera")
    a = state.opacity[0, 0]
    h, w = a.shape
    valid = a > 0.01
    if not bool(valid.any()):
        return torch.zeros_like(state.premultiplied), torch.zeros_like(state.opacity)
    k = torch.as_tensor(local_camera(w, h), device=a.device)
    lens = max(w, h) * 0.025 / 1.4
    # A common positive gauge fixes the focus. The source position and
    # predicted radius determine the depth of each emitting foreground pixel.
    anchor = 32.0
    focus = lens / anchor
    depth = lens / (anchor + state.radius[0, 0])
    color = (state.premultiplied[0] / a.clamp_min(0.01)[None]).clamp(0, 1).permute(1, 2, 0)
    surface = pixel_layer(color, depth, k, torch.eye(4, device=a.device), valid=valid, subdivisions=5)
    inverse = child_opacity(a.cpu().numpy(), 1.0)
    opacity = torch.as_tensor(inverse, device=a.device)

    def sub(x):
        return x.repeat_interleave(5, 0).repeat_interleave(5, 1)

    surface = replace(surface, opacities=sub(opacity)[sub(valid)].contiguous())
    rgb = torch.zeros_like(color)
    coverage = torch.zeros_like(a)
    for batch in (points * (0.025 / 1.4)).split(8):
        v, alpha = projector(surface, k, focus, batch, h, w, return_alpha=True)
        rgb += v.sum(0)
        coverage += alpha.sum(0)
    return rgb.permute(2, 0, 1)[None] / len(points), coverage[None, None] / len(points)


def compose(state, premul, cover, baseline):
    """Replace the active portion of the original exposure in linear light."""
    h, w = cover.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(h, device=cover.device), torch.arange(w, device=cover.device), indexing="ij"
    )
    edge = torch.minimum(torch.minimum(x, w - 1 - x), torch.minimum(y, h - 1 - y))
    weight = influence(state, cover) * smooth((edge - state.radius - 1) / 2)
    latent = merge(premul, cover, state.behind)
    merged = torch.lerp(srgb_to_linear(baseline), latent, weight)
    return torch.where(weight > 0, linear_to_srgb(merged).clamp(0, 1), baseline), weight


def render_ablation(net, bgr, mask, signed, baseline, projector, *, plates=False):
    from .ff_quadrature import pupil

    h, w = mask.shape
    rgb = (
        torch.as_tensor(bgr.copy(), device=baseline.device, dtype=torch.float32).flip(-1).permute(2, 0, 1)[None]
        / 255
    )
    if rgb.shape[-2:] != (h, w):
        raise ValueError("Pass the same rendering grid to both paths")
    m = torch.as_tensor(mask, device=rgb.device, dtype=rgb.dtype)[None, None]
    d = torch.as_tensor(signed, device=rgb.device, dtype=rgb.dtype)[None, None]
    state = net(rgb, m, d)
    points = pupil(32, 1.0, device=rgb.device, dtype=rgb.dtype, scheme="split")
    rgba = torch.cat([state.premultiplied, state.opacity], 1)
    lookup = integrate_local(rgba, state.radius, points)
    gs = project_near(state, points, projector)
    pull, wp = compose(state, lookup[:, :3], lookup[:, 3:], baseline)
    forward, wg = compose(state, *gs, baseline)
    if plates == "cross":
        paired = compare_crossing(state, gs, (lookup[:, :3], lookup[:, 3:]), m, d, baseline, points)
        return paired, state, (wp, wg)
    if plates in ("back", "support"):
        return (
            {
                "S32": baseline,
                "near_gs": forward,
                **compare_plates(state, gs, m, d, baseline, points, measured=plates == "support"),
            },
            state,
            (wp, wg),
        )
    return {"S32": baseline, "near_pull": pull, "near_gs": forward}, state, (wp, wg)


def compare_plates(state, gs, track, signed, baseline, points, *, measured=False):
    """Compare only backing rules. The projected near opacity and RGB are fixed."""
    from .ff_lens_controls import gaussian

    pm, cover = gs
    valid = (1 - smooth(state.opacity / 0.025)) * (1 - smooth(cover / 0.025))
    # Normalized continuation from both sides of the exposed region.
    inputs = torch.cat(
        [valid, track * valid, (-signed).clamp_min(0) * (1 - track) * valid, srgb_to_linear(baseline) * valid],
        1,
    )
    ag = gaussian(inputs[0], 6.0)[None]
    support = ag[:, :1]
    focus = ag[:, 1:2] / support.clamp_min(0.001)
    # No reliable donor => retain the learned estimate.
    color = (ag[:, 3:] + 0.001 * state.behind) / (support + 0.001)
    far = ag[:, 2:3] / support.clamp_min(0.001)
    radius = integrate_local(state.sharp, far, points)

    def apply(behind):
        return compose(state._replace(behind=behind), pm, cover, baseline)[0]

    choose = smooth(focus)
    # Restrict the replacement itself to the supported part of the track.
    base, weight = compose(state, pm, cover, baseline)
    gated = linear_to_srgb(torch.lerp(srgb_to_linear(baseline), srgb_to_linear(base), choose))
    if measured:
        src = 1 - state.opacity
        layers = torch.cat([src * state.sharp, src], 1)
        evidence = integrate_local(layers, far, points)
        amount = evidence[:, 3:].clamp(0, 1)
        background = evidence[:, :3] / amount.clamp_min(1.0e-5)
        backed = merge(pm, cover, background)
        previous = srgb_to_linear(baseline)

        def change(reliability, final):
            w = weight * reliability
            prediction = linear_to_srgb(torch.lerp(previous, final, w))
            return torch.where(w > 0, prediction.clamp(0, 1), baseline)

        return {
            "subject": torch.where(weight > 0, gated, baseline),
            "aperture": apply(radius),
            "central": change(src, merge(pm, cover, radius)),
            "visible": change(amount, backed),
            "focused": change(amount * choose, backed),
        }
    return {
        "subject": torch.where(weight > 0, gated, baseline),
        "extension": apply(color),
        "aperture": apply(radius),
        "two_plates": apply(torch.lerp(color, state.behind, choose)),
    }


def crossing_confidence(opacity, track, signed):
    """Look for a visible track split by a nearer untracked patch.

    Opposite rays have to terminate inside the same selected object, with
    lower signed radii than the occluder. The criterion is deliberately
    conservative: an object entering from one side may have no such witness.
    """
    n, _, h, w = opacity.shape
    scale = max(w, h) / 1280.0
    small = F.avg_pool2d(torch.cat([track, track * signed, opacity * (1 - track), signed], 1), 4)
    m, md, near, d = small.split(1, dim=1)
    a, b = d.shape[-2:]
    y, x = torch.meshgrid(torch.arange(a, device=d.device), torch.arange(b, device=d.device), indexing="ij")
    xy = torch.stack((x, y), -1).float()[None, None] + 0.5
    angle = torch.arange(8, device=d.device, dtype=d.dtype) * (torch.pi / 8)
    u = torch.stack([angle.cos(), angle.sin()], 1)
    # The full span is 1.25 to 10 percent of the long image dimension.
    r = d.new_tensor([2, 4, 8, 16])[:, None, None] * scale
    shift = (u[None] * r).reshape(1, 32, 1, 1, 2)
    field = torch.cat([m, md], dim=1)

    def sample(delta):
        indices = (xy + delta) * d.new_tensor([2.0 / b, 2.0 / a]) - 1
        pair = F.grid_sample(
            field, indices.expand(n, -1, -1, -1, -1).reshape(n, 32 * a, b, 2), align_corners=False
        )
        weight, rad = pair.view(n, 2, 32, a, b).unbind(1)
        return weight * smooth((d - rad / weight.clamp_min(0.01) - 0.5) / 1.5)

    confidence = torch.minimum(sample(shift), sample(-shift)).amax(1, keepdim=True)
    # Subtract same-cell support to reject a single straight silhouette.
    confidence = (confidence - m).clamp_min(0) / (1 - m).clamp_min(0.01)
    witness = near * smooth((d - 0.5) / 1.5)
    # Propagate only nearby evidence and taper it through unsupported edges.
    k = 2 * max(1, round(6 * scale)) + 1
    sums = box(torch.cat([witness, witness * confidence], dim=1), k)
    score = sums[:, 1:] / (sums[:, :1] + 0.01)
    return F.interpolate(score, size=(h, w), mode="bilinear", align_corners=False)


def compare_crossing(state, gs, lookup, track, signed, baseline, points):
    """Hold the evidence fixed and switch only the front projection."""
    v = compare_plates(state, gs, track, signed, baseline, points, measured=True)["visible"]
    p = compare_plates(state, lookup, track, signed, baseline, points, measured=True)["visible"]
    c = crossing_confidence(state.opacity, track, signed)

    def blend(out):
        final = linear_to_srgb(torch.lerp(srgb_to_linear(baseline), srgb_to_linear(out), c))
        return torch.where(c > 0, final.clamp(0, 1), baseline)

    return {"S32": baseline, "visible": v, "cross_gs": blend(v), "cross_pull": blend(p)}
