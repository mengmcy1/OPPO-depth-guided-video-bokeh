"""Motion-aware joint layer and Gaussian refinement for a tracked focus pull."""

from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from .aperture_renderer import srgb_to_linear
from .ff_background_match import colour_distance, credible, exposure_match
from .ff_optical_gs import display, unpack
from .ff_query_surfaces import conv, protect_backing
from .ff_shutter import donor, feasible


class ExposureQuery(nn.Module):
    """Retrieve measured backing radiance and infer foreground coverage from it.

    The camera command is deliberately absent. Edits require both a query
    acceptance and spatial support of the moving silhouette. The same edited
    scene is subsequently re-used by every lens and focus.
    """

    # Carry retrieved backgrounds over to the light of the current frame.
    match_exposure = False

    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(conv(20, 28), conv(28, 32, 2), conv(32, 32))
        self.candidate = nn.Sequential(conv(17, 20), conv(20, 16), nn.Conv2d(16, 17, 1))
        self.query = nn.Conv2d(32, 9, 1)
        self.fuse = nn.Sequential(conv(32 + 8 + 8, 48), conv(48, 40, 2), conv(40, 32), nn.Conv2d(32, 17, 1))
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)
        self.clear = None
        self._register_load_state_dict_pre_hook(self._match)
        with torch.no_grad():
            self.query.bias[-1] = 2.0

    def _match(self, state, prefix, *_):
        """Later exports carry an extra output. Build it only for them."""
        if prefix + "clear.weight" in state and self.clear is None:
            self.add_clear()

    def add_clear(self):
        """Let retrieved background remove false opacity completely.

        The other two terms lower the opacity by about 0.24 at most. This one acts
        only where the pixel's colour is found in another frame, so fine hair in
        front of a different background is out of its reach. Starts near zero, so
        an existing network behaves as before.
        """
        self.clear = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.clear.weight)
        nn.init.constant_(self.clear.bias, -0.5)
        self.clear.to(self.query.weight.device)
        return self.clear

    def forward(self, layer, x, bank, *, mode="full"):
        rgb, q, distance, _ = unpack(x)
        p = layer.alpha
        h, w = rgb.shape[-2:]
        # Use the image represented beneath a third, nearer object. Reusing
        # the unseparated source here would introduce a second copy of it.
        obs = layer.fg + (1 - p) * layer.bg
        if self.clear is not None:
            # A broken flow returns unrelated pieces. Drop candidates that already
            # disagree with the picture where the background is visible.
            with torch.no_grad():
                keep = credible(display(obs), bank, distance).to(bank.dtype)
            bank = torch.cat([bank[:, :, :5], bank[:, :, 5:6] * keep, bank[:, :, 6:]], 2)
        source, bank = bank, bank.float() / 255
        color = bank[:, :, :3]
        contrast = color - rgb[:, None]
        back = display(layer.bg)
        front, n = donor(obs, distance > 4, 25)
        app = torch.cat(
            [
                rgb,
                back,
                display(front),
                3 * (rgb - back),
                q,
                p,
                (distance / 12).clamp(-1, 1),
                layer.d.clamp(-2, 2),
                n,
                3 * (q - F.avg_pool2d(q, 9, 1, 4, count_include_pad=False)),
                p * (1 - p) * 4,
            ],
            1,
        )
        feature = self.image(app.contiguous(memory_format=torch.channels_last))
        query = self.query(feature).float()
        src = torch.cat(
            [bank, 3 * contrast, 3 * (color - back[:, None]), 3 * (bank[:, :, 3:4] - q[:, None])], 2
        )
        key = self.candidate(src.flatten(0, 1).contiguous(memory_format=torch.channels_last)).float()
        key = key.reshape(rgb.size(0), -1, 17, h, w)
        prior = bank[:, :, 5]
        valid = (prior > 0) & (contrast.abs().amax(2) > 0)
        score = (query[:, None, :8] * key[:, :, :8]).sum(2) / 8**0.5 + key[:, :, 16]
        if mode == "uniform":
            score = torch.zeros_like(score)
            query = torch.zeros_like(query)
        logits = torch.cat([score.masked_fill(~valid, -1e4), query[:, 8:]], 1)
        prob = F.softmax(logits, 1)[:, :-1, None]
        strength = prob.sum(1)
        weights = prob / strength[:, None].clamp_min(1e-7)
        context = (weights * key[:, :, 8:16]).sum(1)
        alternative = (weights * srgb_to_linear(color)).sum(1)
        if self.match_exposure:
            with torch.no_grad():
                visible = (p < 0.05) & (distance < -2) & (strength > 0.2)
                gain = exposure_match(obs, alternative, visible)
            alternative = (alternative * gain).clamp(0, 1)
        # Least-squares alpha from an independently seen background. It is a
        # feature, not a compulsory replacement when the two colours overlap.
        diff = front - alternative
        a = (((obs - alternative) * diff).sum(1, keepdim=True) + 0.004 * p) / (
            diff.square().sum(1, keepdim=True) + 0.004
        )
        spread = (weights * (color - display(alternative)[:, None]).abs().mean(2, keepdim=True)).sum(1)
        mix = torch.cat(
            [
                feature,
                context,
                display(alternative),
                strength,
                a.clamp(0, 1),
                spread,
                (alternative - layer.bg).abs().mean(1, keepdim=True),
                diff.abs().mean(1, keepdim=True),
            ],
            1,
        )
        hidden = self.fuse[:-1](mix)
        delta = self.fuse[-1](hidden).float()
        available = strength * ((distance + 16.0) / 10.0).clamp(0, 1)
        if layer.blocker is not None:
            available = available * (1.0 - layer.blocker[0][None, 3:4])
        blend = available * torch.sigmoid(1 + delta[:, :1])
        width = 1 - (distance.abs() - 8).clamp(0, 10) / 10
        confidence = width * available
        revised = (
            p
            + confidence
            * (0.24 * delta[:, 1:2].tanh() + 0.5 * delta[:, 2:3].sigmoid() * (a.clamp(0, 1) - p))
        ).clamp(0, 1)
        if self.clear is not None:
            with torch.no_grad():
                found = torch.exp(-(colour_distance(display(obs), source) / 0.06).square())
            revised = revised * (1 - confidence * found * (8 * self.clear(hidden).float()).sigmoid())
        if mode == "fixed_coverage":
            revised = p
        if mode == "shape_only":
            revised = p
            blend = torch.zeros_like(blend)
        preferred = torch.lerp(layer.bg, alternative, blend)
        if mode == "protected":
            revised = torch.where(blend > 0, protect_backing(obs, preferred, revised), revised)
        updated, fg = feasible(obs, preferred, revised)
        use = available > 0
        updated = torch.where(use, updated, layer.bg)
        fg = torch.where(use, fg, layer.fg)
        # Only the underdetermined backing may move significantly. Preserve
        # measured geometry in the visible background and the tracked plane.
        geom = delta[:, 3:5].tanh() * torch.cat([0.20 * confidence, 0.6 * p * available], 1)
        depth = (layer.d + geom).clamp(-1.8, 4.0)
        depth = torch.where(use, depth, layer.d)
        gs = delta[:, 5:17].reshape(rgb.size(0), 2, 6, h, w)
        gs = torch.cat([gs[:, :, :5].tanh(), (gs[:, :, 5:6] - 1.5).tanh()], 2).flatten(1, 2)
        axes = torch.lerp(layer.gs, gs, available)
        if mode in ("no_shape", "colors"):
            axes = layer.gs
        if mode in ("no_depth", "colors"):
            depth = layer.d
        result = replace(
            layer, alpha=revised, bg=updated, fg=fg, d=depth, gs=axes, use=torch.cat([available, blend], 1)
        )
        return result, logits


def motion_consensus(current, neighbours):
    """Support a proposed update, without importing any neighbouring RGB.

    Each neighbour provides its own delta field, the sampling grid from here
    to there, and a confidence map. The one-dimensional regression coefficient
    along the current correction keeps its sign and cannot enlarge it. Missing
    correspondences have no effect. Use both sides on offline interior frames.
    """
    mass = 0.0
    value = 0.0
    scale = current.square().sum(1, keepdim=True)
    floor = 0.01**2
    for candidate, grid, trust in neighbours:
        aligned = F.grid_sample(
            candidate, grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        support = ((current * aligned).sum(1, keepdim=True) + floor) / (scale + floor)
        weight = trust.clamp(0, 1)
        mass = mass + weight
        value = value + weight * support.clamp(0, 1)
    if not neighbours:
        return torch.ones_like(scale)
    # Half a vote for the current prediction. The coefficients do not depend
    # on the scene, the aperture, the user focus, or any reference labels.
    return (0.5 + value) / (0.5 + mass)


def adjustment(base, revision):
    """Use the evidence for colour, coverage and relative depth jointly."""
    return torch.cat([revision.alpha - base.alpha, revision.bg - base.bg, 0.5 * (revision.d - base.d)], 1)


def limit_update(base, revision, amount):
    """Move towards the original scene while preserving the central ray."""
    alpha = torch.lerp(base.alpha, revision.alpha, amount)
    wanted = torch.lerp(base.bg, revision.bg, amount)
    raw = base.fg + (1 - base.alpha) * base.bg
    bg, fg = feasible(raw, wanted, alpha)

    # The feasible projection is only needed in the interior of the blend.
    def exact(x, left, right):
        return torch.where(amount <= 0.0, left, torch.where(amount >= 1.0, right, x))

    return replace(
        base,
        fg=exact(fg, base.fg, revision.fg),
        bg=exact(bg, base.bg, revision.bg),
        alpha=alpha,
        d=torch.lerp(base.d, revision.d, amount),
        gs=torch.lerp(base.gs, revision.gs, amount),
        use=revision.use * amount,
    )
