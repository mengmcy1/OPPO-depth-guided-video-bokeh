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
from .ff_background_match import colour_distance, credible, exposure_match
from .ff_optical_gs import display
from .ff_query_surfaces import conv
from .ff_relief import SCALES, measured
from .ff_shutter import donor, feasible

PARTS = ("front", "back", "colour", "cover")


def window(distance, full=12.0, end=22.0):
    t = ((end - distance.abs()) / (end - full)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def local_error(colour, seen, shown, visible, *, size=31, unknown=0.1):
    """How badly each retrieved background misses the scenery that is visible nearby.

    A flow error of two pixels is forgiven. The error is carried inwards, since
    nothing can be compared behind the subject. Without scenery nearby it is unknown.
    """
    b, k = colour.shape[:2]
    miss = torch.full_like(seen, 1.0)
    for y, x in ((0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)):
        miss = torch.minimum(miss, (torch.roll(colour, (y, x), (-2, -1)) - shown[:, None]).abs().mean(2, keepdim=True))
    out = visible[:, None] * seen
    pool = lambda t: F.avg_pool2d(t.flatten(0, 1), size, 1, size // 2, count_include_pad=False).unflatten(0, (b, k))
    return (pool(miss * out) + 0.01 * unknown) / (pool(out) + 0.01)


def measured_cover(raw, front, back, alpha, floor=0.004):
    """Opacity that explains the pixel as a mix of the two colours. Linear RGB.

    A rim that motion has softened cannot be told from a false halo by its shape.
    Once another frame shows the scenery behind it, it can be measured.
    """
    axis = front - back
    return (((raw - back) * axis).sum(1, keepdim=True) + floor * alpha).div(axis.square().sum(1, keepdim=True) + floor).clamp(0, 1)


def fronts(raw, distance):
    """Subject colour next to each pixel, taken 4 and 10 pixels inside the outline.

    Where motion softens the rim over many pixels, only the deeper one is free of scenery.
    A limb may be too thin for it, then the shallow one takes over.
    """
    near, mass = donor(raw, distance > 4, 25)
    deep, held = donor(raw, distance > 10, 49)
    share = held / (held + 0.02)
    return near, share * deep + (1 - share) * near, mass


def front_spread(raw, distance, front):
    """Variance of the subject colours behind the deeper estimate of fronts."""
    near, deep = donor(raw.square(), distance > 4, 25)[0], donor(raw.square(), distance > 10, 49)
    share = deep[1] / (deep[1] + 0.02)
    return (share * deep[0] + (1 - share) * near - front.square()).clamp_min(0).mean(1, keepdim=True)


def opacity_error(raw, front, back, alpha, spread_front, spread_back, *, noise=0.01):
    """Standard error of measured_cover, from the spread of both colours.

    As in Bayesian matting, subject and scenery are distributions and not two known
    colours. The error grows where they are alike, where retrieved backgrounds
    disagree or are missing, where the subject is patterned, and where the pixel
    does not lie between the two colours at all. Linear RGB, variances per channel.
    """
    t = measured_cover(raw, front, back, alpha)
    off = (raw - t * front - (1 - t) * back).square().mean(1, keepdim=True)
    step = ((back - back.roll(1, -1)).square() + (back - back.roll(1, -2)).square()).mean(1, keepdim=True)
    behind = spread_back + F.avg_pool2d(step, 3, 1, 1)  # a pixel of misalignment
    axis = (front - back).square().sum(1, keepdim=True)
    return ((noise**2 + off + t.square() * spread_front + (1 - t).square() * behind) / axis.clamp_min(1e-5)).sqrt().clamp(max=2)


def agree(values, error, distance, size=5, noise=0.1):
    """Average decisions over the neighbours, weighted by how well each was measured.

    The network may adopt the measured opacity on one pixel and refuse it on the
    next. Dark scenery that touches the outline then stays behind as a sharp line.
    Inside the subject nothing changes, or solid parts would open.
    """
    pool = lambda t: F.avg_pool2d(t, size, 1, size // 2, count_include_pad=False)
    weight = 1 / (error.square() + noise**2)
    outside = ((2 - distance) / 3).clamp(0, 1)
    return torch.lerp(values, pool(values * weight) / pool(weight), outside)


def attached(old, new, reach=30):
    """Let opacity rise only where it grows out of the subject.

    A post next to the subject may have the subject's colour, and is then measured
    as covered. It is an island, though. Rebuild the new opacity from the old one
    step by step, never above the new one, and keep what is reached.
    """
    grown = torch.minimum(old, new)
    for _ in range(reach):
        grown = torch.minimum(F.max_pool2d(grown, 3, 1, 1), new)
    return torch.where(new > old, torch.maximum(grown, old), new)


def context(scene, rgb, signed, distance, scale, radius):
    """What one frame knows about its own layers, 24 channels and three for each of SCALES."""
    v, _, cues = measured(signed, distance, radius)
    a, back = scene.alpha, display(scene.bg)
    return torch.cat([
        2 * rgb - 1, (distance / 16).clamp(-1, 1), (distance / 64).clamp(-1, 1), 2 * a - 1, 4 * a * (1 - a),
        scene.d.clamp(-2, 3), 2 * back - 1, 3 * (rgb - back), 4 * (rgb - F.avg_pool2d(rgb, 5, 1, 2, count_include_pad=False)),
        4 * (scene.d - F.avg_pool2d(scene.d, 9, 1, 4, count_include_pad=False)).clamp(-1, 1), v, cues,
        scale.clamp(0, 1.5).expand(-1, -1, *rgb.shape[-2:]),
    ], 1)


class ContourNet(nn.Module):
    """parts selects which of the four are revised, for ablations of the same size.

    evidence=False is the first version. It took every retrieved background as it
    came, and could invent colour. With evidence a candidate has to agree with the
    scenery around the subject, and every backing colour has been observed. Opacity
    is then mostly measured against the backing chosen here: the network decides where
    the measurement holds, and may add a small correction only. Left free, it learns
    to cut soft rims with a hard edge, or draws a second one next to them. bound
    limits the correction to that many standard errors of the measurement, so it
    acts where nothing was measured well. calm lets both decisions about opacity
    follow the better measured neighbours (agree). It needs no new weights.
    """

    hidden_only = True
    covered = (0.0, 0.6)  # opacity from which, and above which fully, the depth behind is open
    calm = False

    def __init__(self, width=40, key=16, parts=PARTS, evidence=False, bound=0.0):
        super().__init__()
        self.parts, self.evidence, self.bound = tuple(parts), evidence, bound
        self.knows_error = bound > 0
        if evidence:
            # Half covered, the scenery still shows and its depth was measured. Moving it
            # there puts sharper scenery next to a soft rim, which then looks cut out.
            self.covered = (0.5, 1.0)
        self.image = conv(24 + 3 * len(SCALES) + ((17 if bound else 15) if evidence else 0), width)
        self.candidate = nn.Sequential(conv(16, 28), conv(28, 28))
        self.key = nn.Conv2d(28, key + 1, 1)
        self.ask = nn.Conv2d(width, key, 1)
        self.enter = conv(width + 28 + 28, width)
        self.down1 = conv(width, 64, 2)
        self.down2 = nn.Sequential(conv(64, 96, 2), conv(96, 96), conv(96, 96))
        self.up1 = conv(160, 64)
        self.up0 = conv(64 + width, width)
        self.head = nn.Conv2d(width, 6 if evidence else 8, 1)
        self.pick = nn.Conv2d(width, key, 1)
        for m in (self.head, self.pick):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, scene, rgb, signed, distance, scale, bank, radius):
        a, back = scene.alpha, display(scene.bg)
        x = context(scene, rgb, signed, distance, scale, radius)
        b, k, _, h, w = bank.shape
        c = bank.float() / 255
        seen = (c[:, :, 5:6] > 0).float()
        colour = c[:, :, :3]
        if self.evidence:
            with torch.no_grad():
                seen = seen * credible(rgb, bank, distance)
                level = local_error(colour, seen, rgb, ((distance < -2) & (a < 0.05)).float())
                self.trust = seen * torch.exp(-((level / 0.08) ** 2))
                x = torch.cat([x, self.measure(scene, rgb, distance, bank, colour, seen, level)], 1)
            return self.solve(x, c, colour, seen, level, rgb, back, scene)
        # Where the scenery is visible a candidate can be checked. Carry its error inwards.
        out = ((distance < -2) & (a < 0.05)).float()[:, None] * seen
        miss = (colour - rgb[:, None]).abs().mean(2, keepdim=True)
        pool = lambda t: F.avg_pool2d(t.flatten(0, 1), 31, 1, 15, count_include_pad=False).unflatten(0, (b, k))
        level = pool(miss * out) / pool(out).clamp_min(1e-3)
        return self.solve(x, c, colour, seen, level, rgb, back, scene)

    @staticmethod
    def back_spread(colours, trust, backing, *, unknown=0.15):
        """Mean squared distance of the accepted backgrounds from the backing, or a wide guess without any."""
        total = trust.sum(1)
        seen = (trust * (colours - backing[:, None]).square().mean(2, keepdim=True)).sum(1) / total.clamp_min(1e-4)
        known = total / (total + 0.3)
        return known * seen + (1 - known) * unknown**2

    def measure(self, scene, rgb, distance, bank, colour, seen, level):
        """What the accepted backgrounds say together, and the opacity that follows."""
        raw = scene.fg + (1 - scene.alpha) * scene.bg
        front, deep, mass = fronts(raw, distance)
        trust = seen * torch.exp(-((level / 0.08) ** 2))
        total = trust.sum(1)
        mean = torch.where(total > 0.02, (trust * colour).sum(1) / total.clamp_min(1e-4), display(scene.bg))
        spread = (trust * (colour - mean[:, None]).abs().mean(2, keepdim=True)).sum(1) / total.clamp_min(1e-4)
        plain = torch.exp(-((colour_distance(rgb, torch.cat((bank[:, :, :5].float(), seen), 2), shift=2) / 0.06) ** 2))
        found = srgb_to_linear(mean)
        a, b = (measured_cover(raw, f, found, scene.alpha) for f in (front, deep))
        # Off the line between the two colours, the pixel is something else and the measure means nothing.
        off = lambda f, t: 5 * (display(f * t + found * (1 - t)) - rgb).abs().mean(1, keepdim=True)
        extra = []
        if self.knows_error:
            behind = self.back_spread(srgb_to_linear(colour), trust, found)
            spread_front = front_spread(raw, distance, deep)
            extra = [opacity_error(raw, deep, v, scene.alpha, spread_front, behind) for v in (found, scene.bg)]
        return torch.cat([
            *extra, 2 * a - 1, 2 * b - 1, off(front, a), off(deep, b), 3 * (display(deep) - display(front)).abs().mean(1, keepdim=True),
            2 * measured_cover(raw, deep, scene.bg, scene.alpha) - 1,
            3 * (display(front) - mean).abs().mean(1, keepdim=True), 3 * (display(deep) - mean).abs().mean(1, keepdim=True), (4 * mass).clamp(0, 1), 5 * spread, total / 4, plain, 3 * (mean - display(scene.bg)),
        ], 1)

    def solve(self, x, c, colour, seen, level, rgb, back, scene):
        b, k, _, h, w = c.shape
        f = torch.cat([2 * colour - 1, 3 * (colour - rgb[:, None]), 3 * (colour - back[:, None]), 4 * (c[:, :, 3:4] - c[:, :, 4:5]), c[:, :, 5:9], 5 * level, seen], 2)
        f = self.candidate((f * seen).flatten(0, 1).contiguous(memory_format=torch.channels_last))
        keys = self.key(f).float().unflatten(0, (b, k))
        f = f.unflatten(0, (b, k))
        base = self.image(x.contiguous(memory_format=torch.channels_last))
        # A candidate that misses the scenery around the subject is unlikely to be right behind it.
        block = (1 - seen) * -1e4 - ((level / 0.1) ** 2 if self.evidence else 0)
        first = ((self.ask(base).float()[:, None] * keys[:, :, :-1]).sum(2, keepdim=True) / keys.shape[2] ** 0.5 + keys[:, :, -1:] + block).softmax(1)
        m0 = self.enter(torch.cat([base, (first * f).sum(1), f.amax(1)], 1))
        m1 = self.down1(m0)
        up = lambda s, t: torch.cat([s, F.interpolate(t, s.shape[-2:], mode="bilinear", align_corners=False)], 1)
        y = self.up0(up(m0, self.up1(up(m1, self.down2(m1)))))
        o = self.head(y).float()
        score = (self.pick(y).float()[:, None] * keys[:, :, :-1]).sum(2, keepdim=True) / keys.shape[2] ** 0.5 + 0.5 * keys[:, :, -1:].tanh() + block
        weights = torch.cat([4 + 4 * o[:, None, 3:4], score], 1).softmax(1)
        return o, weights, srgb_to_linear(colour)

    def found(self, weights, colours, raw, distance, alpha):
        """The retrieved share of the backing, carried over to the light of this frame."""
        mix = (weights[:, 1:] * colours).sum(1)
        if not self.evidence:
            return mix
        with torch.no_grad():
            share = weights[:, 1:].sum(1)
            gain = exposure_match(raw, mix / share.clamp_min(1e-4), (alpha < 0.05) & (distance < -2) & (share > 1e-3))
        return (mix * gain).clamp(0, 1)

    def revise(self, scene, rgb, signed, distance, scale, bank, radius):
        o, weights, colours = self(scene, rgb, signed, distance, scale, bank, radius)
        near, on = window(distance), lambda p: float(p in self.parts)
        raw = scene.fg + (1 - scene.alpha) * scene.bg
        front = scene.d[:, :1] + on("front") * near * 0.8 * o[:, :1].tanh()
        # Depth of visible scenery is measured. Only what the subject covers is open.
        low, high = self.covered
        hidden = ((scene.alpha - low) / (high - low)).clamp(0, 1)
        hidden = hidden * hidden * (3 - 2 * hidden) if self.hidden_only else 1.0
        back = scene.d[:, 1:] + on("back") * near * hidden * 0.8 * o[:, 1:2].tanh()
        mixed = weights[:, 0] * scene.bg + self.found(weights, colours, raw, distance, scene.alpha)
        if not self.evidence:
            mixed = mixed + 0.1 * o[:, 4:7].tanh()
        backing = torch.lerp(scene.bg, mixed.clamp(0, 1), on("colour") * near)
        start, reach, far = scene.alpha, 8, near
        if self.evidence:
            with torch.no_grad():
                shallow, deep, _ = fronts(raw, distance)
            subject = torch.lerp(shallow, deep, o[:, 5:6].sigmoid())
            far = window(distance, 16.0, 30.0)
            reach = 3
            if self.bound:
                with torch.no_grad():
                    behind = self.back_spread(colours, self.trust, backing)
                    error = opacity_error(raw, deep, backing, start, front_spread(raw, distance, deep), behind)
                if self.calm:
                    o = agree(o, error, distance)
            start = torch.lerp(start, measured_cover(raw, subject, backing.detach(), start), on("cover") * far * (3 * o[:, 4:5] - 3).sigmoid())
        logit = torch.logit(start.clamp(0.002, 0.998))
        change = (logit + reach * o[:, 2:3].tanh()).sigmoid() - logit.sigmoid()
        if self.evidence and self.bound:
            limit = 0.02 + self.bound * error
            change = limit * (change / limit).tanh()
        self.measured = start  # before the correction, supervised on its own
        cover = (start + on("cover") * near * change).clamp(0, 1)
        if self.evidence:
            cover = attached(scene.alpha, cover)
        bg, fg = feasible(raw, backing, cover)
        # Neither surface may pass the other because of this network.
        front = torch.maximum(front, torch.minimum(scene.d[:, 1:] + 0.02, scene.d[:, :1]))
        back = torch.minimum(back, torch.maximum(front.detach() - 0.02, scene.d[:, 1:]))
        keep = lambda new, old: torch.where(far > 0, new, old)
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
    net = ContourNet(parts=parts, evidence=bool(state.pop("evidence", False)), bound=float(state.pop("bound", 0.0)))
    net.calm = bool(state.pop("calm", False))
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
