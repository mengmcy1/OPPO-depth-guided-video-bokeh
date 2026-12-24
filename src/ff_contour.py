"""Predict the two surfaces at a silhouette together.

Behind a blurred outline the picture depends on four things at once: how deep the
subject's rim is, how much of each pixel it covers, and the colour and depth of the
scenery behind it. Truth for one of them alone can make the picture worse, because
the others were fitted to its error. On held-out scenes the truth for all four gains
far more than the sum of the single gains. So one network revises them jointly.

It starts from the current scene and changes nothing at first. It acts near the
silhouette only. The closed-aperture picture is kept exactly by construction.
"""

from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from .aperture_renderer import srgb_to_linear
from .ff_optical_gs import display
from .ff_query_surfaces import conv
from .ff_relief import SCALES, measured
from .ff_shutter import feasible

PARTS = ("front", "back", "colour", "cover")


def window(distance, full=12.0, end=22.0):
    t = ((end - distance.abs()) / (end - full)).clamp(0, 1)
    return t * t * (3 - 2 * t)


class ContourNet(nn.Module):
    """parts selects which of the four are revised, for ablations of the same size."""

    hidden_only = True

    def __init__(self, width=40, key=16, parts=PARTS):
        super().__init__()
        self.parts = tuple(parts)
        self.image = conv(24 + 3 * len(SCALES), width)
        self.candidate = nn.Sequential(conv(16, 28), conv(28, 28))
        self.key = nn.Conv2d(28, key + 1, 1)
        self.ask = nn.Conv2d(width, key, 1)
        self.enter = conv(width + 28 + 28, width)
        self.down1 = conv(width, 64, 2)
        self.down2 = nn.Sequential(conv(64, 96, 2), conv(96, 96), conv(96, 96))
        self.up1 = conv(160, 64)
        self.up0 = conv(64 + width, width)
        self.head = nn.Conv2d(width, 8, 1)
        self.pick = nn.Conv2d(width, key, 1)
        for m in (self.head, self.pick):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, scene, rgb, signed, distance, scale, bank, radius):
        v, _, cues = measured(signed, distance, radius)
        a, back = scene.alpha, display(scene.bg)
        x = torch.cat([
            2 * rgb - 1, (distance / 16).clamp(-1, 1), (distance / 64).clamp(-1, 1), 2 * a - 1, 4 * a * (1 - a),
            scene.d.clamp(-2, 3), 2 * back - 1, 3 * (rgb - back), 4 * (rgb - F.avg_pool2d(rgb, 5, 1, 2, count_include_pad=False)),
            4 * (scene.d - F.avg_pool2d(scene.d, 9, 1, 4, count_include_pad=False)).clamp(-1, 1), v, cues,
            scale.clamp(0, 1.5).expand(-1, -1, *rgb.shape[-2:]),
        ], 1)
        b, k, _, h, w = bank.shape
        c = bank.float() / 255
        seen = (c[:, :, 5:6] > 0).float()
        colour = c[:, :, :3]
        # Where the scenery is visible a candidate can be checked. Carry its error inwards.
        out = ((distance < -2) & (a < 0.05)).float()[:, None] * seen
        miss = (colour - rgb[:, None]).abs().mean(2, keepdim=True)
        pool = lambda t: F.avg_pool2d(t.flatten(0, 1), 31, 1, 15, count_include_pad=False).unflatten(0, (b, k))
        level = pool(miss * out) / pool(out).clamp_min(1e-3)
        f = torch.cat([2 * colour - 1, 3 * (colour - rgb[:, None]), 3 * (colour - back[:, None]), 4 * (c[:, :, 3:4] - c[:, :, 4:5]), c[:, :, 5:9], 5 * level, seen], 2)
        f = self.candidate((f * seen).flatten(0, 1).contiguous(memory_format=torch.channels_last))
        keys = self.key(f).float().unflatten(0, (b, k))
        f = f.unflatten(0, (b, k))
        base = self.image(x.contiguous(memory_format=torch.channels_last))
        block = (1 - seen) * -1e4
        first = ((self.ask(base).float()[:, None] * keys[:, :, :-1]).sum(2, keepdim=True) / keys.shape[2] ** 0.5 + keys[:, :, -1:] + block).softmax(1)
        m0 = self.enter(torch.cat([base, (first * f).sum(1), f.amax(1)], 1))
        m1 = self.down1(m0)
        up = lambda s, t: torch.cat([s, F.interpolate(t, s.shape[-2:], mode="bilinear", align_corners=False)], 1)
        y = self.up0(up(m0, self.up1(up(m1, self.down2(m1)))))
        o = self.head(y).float()
        score = (self.pick(y).float()[:, None] * keys[:, :, :-1]).sum(2, keepdim=True) / keys.shape[2] ** 0.5 + 0.5 * keys[:, :, -1:].tanh() + block
        weights = torch.cat([4 + 4 * o[:, None, 3:4], score], 1).softmax(1)
        return o, weights, srgb_to_linear(colour)

    def revise(self, scene, rgb, signed, distance, scale, bank, radius):
        o, weights, colours = self(scene, rgb, signed, distance, scale, bank, radius)
        near, on = window(distance), lambda p: float(p in self.parts)
        raw = scene.fg + (1 - scene.alpha) * scene.bg
        front = scene.d[:, :1] + on("front") * near * 0.8 * o[:, :1].tanh()
        # Depth of visible scenery is measured. Only what the subject covers is open.
        hidden = (scene.alpha / 0.6).clamp(0, 1)
        hidden = hidden * hidden * (3 - 2 * hidden) if self.hidden_only else 1.0
        back = scene.d[:, 1:] + on("back") * near * hidden * 0.8 * o[:, 1:2].tanh()
        logit = torch.logit(scene.alpha.clamp(0.002, 0.998))
        cover = (scene.alpha + on("cover") * near * ((logit + 8 * o[:, 2:3].tanh()).sigmoid() - logit.sigmoid())).clamp(0, 1)
        mixed = weights[:, 0] * scene.bg + (weights[:, 1:] * colours).sum(1) + 0.1 * o[:, 4:7].tanh()
        backing = torch.lerp(scene.bg, mixed.clamp(0, 1), on("colour") * near)
        bg, fg = feasible(raw, backing, cover)
        # Neither surface may pass the other because of this network.
        front = torch.maximum(front, torch.minimum(scene.d[:, 1:] + 0.02, scene.d[:, :1]))
        back = torch.minimum(back, torch.maximum(front.detach() - 0.02, scene.d[:, 1:]))
        keep = lambda new, old: torch.where(near > 0, new, old)
        d = torch.cat((front, back), 1).clamp(-1.8, 4.0)
        return replace(scene, d=keep(d, scene.d), alpha=keep(cover, scene.alpha), bg=keep(bg, scene.bg), fg=keep(fg, scene.fg))


def video_scene(net, scene, rgb, signed, distance, scale, bank, radius, focus):
    """Revise one finished video scene and fill its gaps. focus is 1 on the subject.

    With the focus on the subject its rim keeps the common depth, so a wrong depth
    cannot blur what the viewer looks at. The predicted depth enters as focus leaves.
    """
    from .ff_gap_fill import fill_gaps
    from .ff_relief import lens_scene

    out = net.revise(replace(scene, far=None), rgb, signed, distance, scale, bank, radius)
    if scene.blocker is not None:
        # What a nearer object covers was not part of the training scenes.
        clear = 1 - F.max_pool2d(scene.blocker[0][None, 3:4], 15, 1, 7).clamp(0, 1)
        raw = scene.fg + (1 - scene.alpha) * scene.bg
        alpha, d = torch.lerp(scene.alpha, out.alpha, clear), torch.lerp(scene.d, out.d, clear)
        bg, fg = feasible(raw, torch.lerp(scene.bg, out.bg, clear), alpha)
        out = replace(out, alpha=alpha, d=d, bg=bg, fg=fg)
    plane = replace(out, d=torch.cat((scene.d[:, :1], out.d[:, 1:]), 1))
    return fill_gaps(lens_scene(out, plane, focus, radius))


def load_contour(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    parts = tuple(p for p, used in zip(PARTS, state.pop("parts").tolist()) if used)
    net = ContourNet(parts=parts)
    net.load_state_dict(state, strict=True)
    return Reader(net.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last))


class Reader:
    """Apply a trained network to a record of contour_data."""

    def __init__(self, net):
        self.net = net

    def refine(self, scene, r):
        from .ff_query_inference import RADIUS

        c = lambda k: r[k].cuda().float()
        return self.net.revise(scene, c("rgb") / 255, c("signed"), c("dist"), c("scale"), r["bank"].cuda(), RADIUS)
