"""Use only input-side evidence to decide how to fill transmitted light."""

import torch
from torch import nn


def evidence(frame, rendered, probability, focus, stop, focal_length=0.05):
    """Inputs CHW. RGB outputs are in linear light, CoC radii in sensor pixels."""
    aperture = frame.K[0, 0] * focal_length / (2 * stop)
    fg = (frame.front_depth.reciprocal() - 1.0 / float(focus)) * aperture
    bg = (frame.back_depth.reciprocal() - 1.0 / float(focus)) * aperture
    return torch.cat(
        (
            rendered["plate"].movedim(-1, 0),
            rendered["layers"].movedim(-1, 0),
            frame.rgb.movedim(-1, 0),
            frame.back_rgb.movedim(-1, 0),
            torch.stack((fg, bg, probability, rendered["weight"])),
        )
    )


def blend(x, gate):
    return torch.lerp(x[:, :3], x[:, 3:6], gate)


class RearGate(nn.Module):
    """Choose a continuous blend of two aperture integrals, shared across RGB."""

    def __init__(self):
        super().__init__()
        layers = []
        width = 24
        for n, dilation in enumerate((1, 1, 2, 4, 2, 1)):
            layers.extend(
                [nn.Conv2d(width if n else 13, width, 3, padding=dilation, dilation=dilation), nn.SiLU()]
            )
        layers.append(nn.Conv2d(width, 1, 1))
        self.network = nn.Sequential(*layers)

    def logits(self, x):
        base, back, rgb, rear = x[:, :3], x[:, 3:6], x[:, 6:9], x[:, 9:12]
        fg, bg, prob, t = x[:, 12:16].unbind(1)

        # Channel-symmetric residuals avoid relying on particular scene palettes.
        def contrast(a, b):
            return (a.sqrt() - b.sqrt()).abs().mean(1)

        features = torch.stack(
            [
                fg.asinh(),
                bg.asinh(),
                (fg - bg).asinh(),
                fg.abs().clamp_max(1),
                bg.abs().clamp_max(1),
                prob,
                t,
                t.sqrt(),
                contrast(base, back) * 10,
                contrast(rgb, rear),
                contrast(rgb, base) * 4,
                contrast(rgb, back) * 4,
                contrast(rear, back) * 4,
            ],
            1,
        )
        return self.network(features).float()

    def forward(self, x):
        gate = self.logits(x).sigmoid()
        return blend(x, gate), gate


def coefficient(plate, layers, truth):
    """RGB least squares for the linear-light segment. Training supervision only."""
    delta = layers - plate
    denom = delta.square().sum(1, keepdim=True)
    return ((delta * (truth - plate)).sum(1, keepdim=True) / denom.clamp_min(1e-12)).clamp(0.0, 1.0)


def load_gate(path, device="cuda"):
    model = RearGate()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["ema"])
    return model.to(device).eval().requires_grad_(False)


def apply_gate(model, frame, rendered, probability, focus, stop, focal_length=0.05):
    x = evidence(frame, rendered, probability, focus, stop, focal_length)[None]
    output, gate = model(x)
    return output[0].movedim(0, -1), gate[0, 0]


def focus_context(x):
    """A fixed-size summary of where the focal plane cuts the predicted surfaces."""
    return scene_statistics(x[:, 12:15])


def scene_statistics(geometry):
    f, b, p = geometry[:, :, ::4, ::4].unbind(1)
    gap = (f - b).clamp_min(0.0)
    mass = p * gap

    def mean(z):
        return z.mean((1, 2))

    def weighted(z):
        return mean(z * mass) / mean(mass).clamp_min(1.0e-6)

    def signs(z):
        return z.clamp(0, 1), (-z).clamp(0, 1)

    return torch.stack(
        [
            *[mean(z) for z in signs(f)],
            *[mean(z) for z in signs(b)],
            *[weighted(z) for z in signs(f)],
            *[weighted(z) for z in signs(b)],
        ],
        1,
    )


class CenterBlend(nn.Module):
    """An optional radiance blend after lens integration, not a depth correction."""

    def __init__(self, global_evidence):
        super().__init__()
        self.global_evidence = global_evidence
        layers = []
        for j, d in enumerate((1, 1, 2, 4, 2, 1)):
            layers.extend((nn.Conv2d(24, 24, 3, padding=d, dilation=d), nn.SiLU()))
        layers.append(nn.Conv2d(24, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x, context=None):
        f, b, p, t = x[:, 12:16].unbind(1)
        rgb = x[:, 6:9].sqrt()
        optical = x[:, 3:6].sqrt()

        def diff(a, b):
            return (a - b).abs().mean(1)

        def texture(y):
            return diff(y, torch.nn.functional.avg_pool2d(y, 5, stride=1, padding=2, count_include_pad=False))

        evidence = torch.stack(
            [
                f.asinh(),
                b.asinh(),
                (f - b).asinh(),
                f.abs().clamp_max(1),
                b.abs().clamp_max(1),
                p,
                t,
                t.sqrt(),
                diff(optical, rgb) * 5,
                diff(optical, x[:, :3].sqrt()) * 10,
                diff(rgb, x[:, 9:12].sqrt()),
                texture(rgb) * 5,
                texture(optical) * 5,
                rgb.mean(1),
                rgb.amax(1) - rgb.amin(1),
                optical.mean(1),
            ],
            1,
        )
        if not self.global_evidence:
            context = x.new_zeros((len(x), 8))
        elif context is None:
            context = focus_context(x)
        inp = torch.cat((evidence, context[:, :, None, None].expand(-1, -1, *x.shape[-2:])), 1)
        logits = self.net(inp.contiguous(memory_format=torch.channels_last)).float()
        return torch.lerp(x[:, 3:6], x[:, 6:9], logits.sigmoid()), logits


def load_center(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = CenterBlend(ck["config"]["global_evidence"])
    net.load_state_dict(ck["ema"])
    return net.to(device).eval().requires_grad_(False)


def use_center(model, frame, rendered, probability, focus, stop, focal_length=0.05):
    x = evidence(frame, rendered, probability, focus, stop, focal_length)[None]
    output, logit = model(x)
    # Smoothly turn off the post-render change for pupils smaller than f/2.
    # Standard f/1.4 and f/2 remain identical to the training path.
    u = min(1.0, 2.0 / float(stop))
    if u == 0.0:
        return rendered["layers"], torch.zeros_like(probability)
    strength = u * u * (3.0 - 2.0 * u)
    weight = logit.sigmoid()[0, 0] * strength
    if strength == 1.0:
        return output[0].movedim(0, -1), weight
    return torch.lerp(rendered["layers"], frame.rgb, weight[..., None]), weight


def center_policy(frame, rendered, alpha, policy):
    """Restrict an estimated blend without changing the lens geometry or focus."""
    if policy == "common":
        alpha = alpha * rendered["common_support"]
    elif policy == "center":
        alpha = alpha * rendered["center_support"]
    elif policy == "confident":
        alpha = (2 * alpha - 1).clamp_min(0)
    elif policy != "soft":
        raise ValueError(f"Unknown center policy {policy}")
    return torch.lerp(rendered["layers"], frame.rgb, alpha[..., None]), alpha
