"""Update the two layers of a scene from neighbouring frames, with a network instead of an optimisation.

ff_parallax.fit renders the layers at the places where neighbouring frames stand on the
lens and descends on the mismatch, some ninety steps for every frame. Here a small
network reads the same mismatch and answers in a few rounds. Every Gaussian looks up
where each neighbour shows it, at its own depth, and collects three kinds of evidence:

  sweep     how well the neighbours agree with this frame, or behind the subject with
            each other, for every depth it might have
  step      the depth step that the mismatch asks for, as in one step of Gauss-Newton
  opacity   where the same rim stands before different scenery, the opacity that explains
            the colours, as in matting against several known backgrounds. And, for subjects
            that bend, where this pixel lies between the subject's colour and the scenery
            that other frames show here, which needs no second look at the subject

A rendered picture mixes both layers in one pixel. Looked up from the Gaussian, the
evidence already belongs to the layer it corrects.
The picture through the closed aperture stays as it is.
"""

from dataclasses import dataclass, fields, replace

import torch
from torch import nn
from torch.nn import functional as F

from .aperture_renderer import srgb_to_linear
from .ff_contour import attached, context, front_spread, fronts, local_error, measured_cover, opacity_error, window
from .ff_optical_gs import display
from .ff_query_surfaces import conv
from .ff_relief import SCALES, _box
from .ff_shutter import feasible

PARTS = ("front", "back", "colour", "cover")
WIDE = (1, 5, 17)  # neighbourhoods in which a depth step is measured


@dataclass
class Views:
    """Neighbours on the pixel grid of this frame for the plane d=0. A point of depth d appears at x - place * d + shift.

    A subject that moves by itself has a shift of its own and no place on the lens: its
    motion says nothing about its depth, and the depth evidence vanishes by itself. What
    remains is that its rim stands before other scenery.
    """

    pictures: torch.Tensor  # n x 3 x H x W, display colours
    seen: torch.Tensor  # n x 1 x H x W, 0 where the neighbour ends
    place: torch.Tensor  # n x 2 x 1 x 1 in pixels, of the scenery and of a subject at rest
    margin: int = 0  # how much further the pictures reach than the scene, on every side
    subject_place: torch.Tensor | None = None  # n x 2 x 1 x 1, of the subject where it differs
    subject_shift: torch.Tensor | None = None  # n x 2 x h x w
    shift: torch.Tensor | None = None  # n x 2 x h x w, of the scenery
    subject_trust: torch.Tensor | None = None  # n x 1 x h x w, 0 where the motion of the subject is not known
    trust: torch.Tensor | None = None  # n x 1 x h x w, of the scenery
    covered: torch.Tensor | None = None  # n x 1 x H x W, 1 where the neighbour's own mask shows the subject or its rim

    def halved(self):
        small = lambda v: None if v is None else (F.avg_pool2d(v, 2) if v.shape[-1] > 1 else v) / 2
        return Views(F.avg_pool2d(self.pictures, 2), (F.avg_pool2d(self.seen, 2) > 0.99).float(), self.place / 2, self.margin // 2, small(self.subject_place), small(self.subject_shift), small(self.shift),
                     *(None if v is None else F.avg_pool2d(v, 2) for v in (self.subject_trust, self.trust, self.covered)))

    def hidden(self):
        """Where the neighbours show the subject by their own account. It holds even if the motion of the subject was misjudged."""
        return torch.zeros_like(self.seen) if self.covered is None else self.covered

    def sure(self, front):
        v = self.subject_trust if front else self.trust
        return 1.0 if v is None else v

    def layer(self, front):
        """Place and shift of one of the two layers."""
        if front:
            return self.place if self.subject_place is None else self.subject_place, 0.0 if self.subject_shift is None else self.subject_shift
        return self.place, 0.0 if self.shift is None else self.shift

    def offset(self, d, front):
        """Where the pixels of a layer at depth d stand in every neighbour, less their place here."""
        place, shift = self.layer(front)
        return shift - place * d


def aligned(pictures, planes, margin, corner=(0, 0), size=None, bend=None):
    """Neighbours n x 3 x H x W in display colours on the grid of this frame, or of a part of it, and what they cover.

    bend moves the lookup, n x 2 on the grid with its margin. With place * relief every depth grows by relief.
    """
    h, w = pictures.shape[-2:]
    a, b = size or (h, w)
    y, x = torch.meshgrid(torch.arange(-margin, a + margin, device=pictures.device) + corner[0], torch.arange(-margin, b + margin, device=pictures.device) + corner[1], indexing="ij")
    at = torch.stack([x, y, torch.ones_like(x)], -1).double().expand(len(pictures), -1, -1, -1).clone()
    if bend is not None:
        at[..., :2] += bend.permute(0, 2, 3, 1)
    at = at @ torch.as_tensor(planes, device=pictures.device, dtype=torch.float64).mT[:, None]
    g = ((at[..., :2] / at[..., 2:]).float() + 0.5) * pictures.new_tensor([2 / w, 2 / h]) - 1
    return F.grid_sample(pictures, g, align_corners=False, padding_mode="border", mode="bicubic").clamp(0, 1), (g.abs() <= 1).all(-1)[:, None].float()


def listed(views):
    """(picture, valid pixels, pupil position) of every neighbour without the margin, as fit and left_out read them."""
    m = views.margin
    cut = (..., slice(m, -m or None), slice(m, -m or None))
    return [(p[cut], s[0][cut] > 0.5, q[:, 0, 0]) for p, s, q in zip(views.pictures, views.seen, views.place)]


def readable(views):
    """The neighbours that a correction may read. Every fourth stays out for the self-check."""
    keep = [i for i in range(len(views.pictures)) if i % 4 != 1]
    part = lambda v: v[keep] if torch.is_tensor(v) else v
    return Views(**{f.name: part(getattr(views, f.name)) for f in fields(views)})


def grid_of(h, w, device, margin=0):
    y, x = torch.meshgrid(torch.arange(-margin, h + margin, device=device), torch.arange(-margin, w + margin, device=device), indexing="ij")
    return torch.stack([x, y]).float()[None]


def look(image, at, margin=0):
    """Colours of image (one or n) at n x 2 x h x w pixel places."""
    h, w = image.shape[-2:]
    g = (at.movedim(1, -1) + margin + 0.5) * at.new_tensor([2 / w, 2 / h]) - 1
    return F.grid_sample(image.expand(len(at), -1, -1, -1), g, align_corners=False, padding_mode="border")


def inside(at, h, w, margin=0):
    x, y = at[:, :1] + margin, at[:, 1:] + margin
    return ((x >= 0) & (x <= w + 2 * margin - 1) & (y >= 0) & (y <= h + 2 * margin - 1)).float()


def meet(offset, at, rounds=3, margin=0):
    """Pixels of a layer that a neighbour shows at the given places, when offset leads from here to there."""
    found = at - look(offset, at, margin)
    for _ in range(rounds):
        found = at - look(offset, found, margin)
    return found


def slopes(image):
    x = F.pad(image[..., 2:] - image[..., :-2], (1, 1)) / 2
    y = F.pad(image[..., 2:, :] - image[..., :-2, :], (0, 0, 1, 1)) / 2
    return torch.cat([x, y], 1)


def along(slope, place):
    c = slope.shape[1] // 2
    return slope[:, :c] * place[:, :1] + slope[:, c:] * place[:, 1:]


@torch.no_grad()
def sweep(rgb, alpha, front, views, planes, *, worst=0.3):
    """Agreement at every depth of planes, k x 4 x h x w: with this frame, the same over the
    better half of the neighbours, among the neighbours that see past the subject, and their share."""
    n, m = len(views.pictures), views.margin
    h, w = rgb.shape[-2:]
    xy, wide = grid_of(h, w, rgb.device), grid_of(h, w, rgb.device, m)
    cover = torch.maximum(look(alpha, meet(views.offset(front, True).expand(n, -1, h, w), wide.expand(n, -1, -1, -1))), views.hidden())
    own = views.subject_place is not None or views.subject_shift is not None or views.shift is not None
    if own:  # every pixel moves with the layer it shows, and what is hidden moves with the scenery
        (p, q), (u, v) = views.layer(True), views.layer(False)
        shown = (alpha > 0.5).float()
        full = lambda t, c=1: torch.as_tensor(t, device=rgb.device, dtype=rgb.dtype).expand(n, c, h, w)
        ways = [(torch.lerp(u, p, shown), torch.lerp(full(v, 2), full(q, 2), shown), torch.lerp(full(views.sure(False)), full(views.sure(True)), shown)), (u, v, full(views.sure(False)))]
    else:
        ways = [(*views.layer(False), 1.0)]
    stack = torch.cat([views.pictures, views.seen, cover], 1)
    out = []
    for d in planes.split(max(1, 6_000_000 // (n * h * w))):
        k = len(d)
        found = []
        for place, shift, sure in ways:
            at = (xy + shift - place * d[:, None, None, None, None]).flatten(0, 1).expand(-1, -1, h, w)
            o = look(stack[None].expand(k, -1, -1, -1, -1).flatten(0, 1), at, m)
            found.append([v.unflatten(0, (k, n)) for v in (o, o[:, 3:4] * inside(at, h, w, m) * (sure.repeat(k, 1, 1, 1) if torch.is_tensor(sure) else sure))])
        o, seen = found[0]
        e = (o[:, :, :3] - rgb).abs().mean(2, keepdim=True).clamp(max=worst)
        mean = (e * seen).sum(1) / seen.sum(1).clamp_min(1e-3) + worst * (seen.sum(1) < 0.5)
        half = torch.where(seen > 0.5, e, torch.full_like(e, worst)).sort(1).values[:, : (n + 1) // 2].mean(1)
        o, seen = found[-1]
        free = seen * (1 - o[:, :, 4:]).square()
        total = free.sum(1)
        middle = (free * o[:, :, :3]).sum(1, keepdim=True) / total[:, None].clamp_min(1e-3)
        apart = ((free * (o[:, :, :3] - middle).square().mean(2, keepdim=True)).sum(1) / total.clamp_min(1e-3)).sqrt()
        out.append(torch.cat([mean, half, torch.where(total > 1.2, apart.clamp(max=worst), torch.full_like(apart, worst)), total / n], 1))
    return torch.cat(out)


def excess(cost, share=0.12, floor=0.003):
    """Cost above the best depth, in units of its own range. Weak texture would else pull towards the middle."""
    low = cost.amin(0, keepdim=True)
    return (cost - low) / (share * (cost.mean(0, keepdim=True) - low) + floor)


def lowest(cost, planes, size=5):
    """Depth of the best agreement, how good it is, and how far it stands out. cost is k x h x w."""
    c = _box(cost[None], size)[0]
    weight = (-excess(c)).softmax(0)
    d = (weight * planes[:, None, None]).sum(0)
    return torch.stack([d, c.amin(0), c.mean(0) - c.amin(0), (weight * (planes[:, None, None] - d).square()).sum(0).sqrt()])[None]


def extended(colour, alpha, sizes=(7, 19, 51)):
    """Visible scenery continued behind the subject, and how close it is. The nearest samples count first."""
    weight = (1 - alpha / 0.1).clamp(0, 1)
    out, left, near = torch.zeros_like(colour), torch.ones_like(alpha), torch.zeros_like(alpha)
    for i, k in enumerate(sizes):
        mass = _box(weight, k)
        use = left * (mass / 0.06).clamp(0, 1)
        out, left, near = out + use * _box(colour * weight, k) / mass.clamp_min(1e-5), left - use, near + use * (1 - i / len(sizes))
    return out + left * colour, near


def _step(gain, miss, weight, floor=2e-3):
    """Depth steps and how firmly they are measured, in neighbourhoods of several sizes."""
    top, bottom = -(weight * gain * miss).sum((0, 1))[None, None], (weight * gain.square()).sum((0, 1))[None, None]
    out = []
    for k in WIDE:
        a, b = (_box(top, k), _box(bottom, k)) if k > 1 else (top, bottom)
        out += [(a / (b + floor)).clamp(-1, 1), b / (b + floor)]
    return out


FEEDBACK = 12 + 2 * 2 * len(WIDE) + 4 + 4 + 5 + 1


@dataclass
class Evidence:
    """What the neighbours say about the current layers."""

    features: torch.Tensor
    cover: torch.Tensor  # opacity from the same rim before other scenery, and how firm it is
    sure: torch.Tensor
    between: tuple  # opacity from the place between scenery and subject colour, taken near the rim and deeper
    error: torch.Tensor  # its standard error
    found: torch.Tensor  # linear colour of the scenery behind, and how firm it is
    known: torch.Tensor
    apart: torch.Tensor  # how far the neighbours disagree about it, standard deviation in linear light


@torch.no_grad()
def feedback(scene, rgb, views, tilt, distance, fill=None, *, strict=False, support=0.3, narrow=0.1, floor=1e-3):
    """Compare the current layers with every neighbour. tilt is slopes(views.pictures), distance
    is positive on the subject. fill is what extended returns, for scenery that no neighbour shows.
    With strict a neighbour has no say behind the rim where it misses the scenery that is visible
    next to it. Another person walks there, for example, and nothing was learned about the hidden part."""
    m, n = views.margin, len(views.pictures)
    h, w = rgb.shape[-2:]
    xy, a, front, back = grid_of(h, w, rgb.device), scene.alpha, scene.d[:, :1], scene.d[:, 1:]
    raw = scene.fg + (1 - a) * scene.bg
    stack, shown = torch.cat([views.pictures, views.seen, tilt, views.hidden()], 1), display(scene.bg)
    mean = lambda v, k: (v * k).sum(0, keepdim=True) / k.sum(0, keepdim=True).clamp_min(1e-3)

    fore, rear = views.offset(front, True).expand(n, -1, h, w), views.offset(back, False).expand(n, -1, h, w)
    p, r = views.layer(True)[0], views.layer(False)[0]
    # The scenery: only neighbours that see past the subject have a say.
    at = xy + rear
    o = look(stack, at, m)
    before = meet(fore, at)
    f = look(torch.cat([scene.fg, a], 1), before)
    free = o[:, 3:4] * views.sure(False) * inside(at, h, w, m) * inside(before, h, w) * (1 - f[:, 3:]).square() * (1 - o[:, 10:])
    miss = o[:, :3] - display(f[:, :3] + (1 - f[:, 3:]) * scene.bg)
    k = free / (1 + (miss.abs().mean(1, keepdim=True) / narrow) ** 2)
    behind_out = [4 * mean(miss, free), 4 * mean(miss.abs().mean(1, keepdim=True), free)]
    behind_out += _step(-along(o[:, 4:10], r), miss, k)
    clear = free * (f[:, 3:] < 0.5)
    if strict:
        plain = ((distance < -2) & (a < 0.05)).float()
        off = local_error(o[None, :, :3], (o[:, 3:4] * inside(at, h, w, m) * (1 - f[:, 3:]) * (1 - o[:, 10:]))[None], rgb, plain)[0]
        clear = clear * torch.exp(-((off / 0.05) ** 2))
    colour = ((srgb_to_linear(o[:, :3]) - f[:, :3]) / (1 - f[:, 3:]).clamp_min(0.4)).clamp(0, 1)
    found, total = mean(colour, clear), clear.sum(0, keepdim=True)
    for _ in range(2):  # a neighbour that shows something else there is outvoted
        other = clear / (1 + ((display(colour) - display(found)).abs().mean(1, keepdim=True) / 0.06) ** 2)
        found = mean(colour, other)
    apart = mean((colour - found).square().mean(1, keepdim=True), other)
    behind_out += [3 * (display(found) - shown) * (total > 0.2), total / n]
    known = total / (total + (support if strict else 0.3))
    # Behind the subject the current colours are a guess and often carry its own. Measure opacity against what was seen.
    near, reach = extended(raw, a) if fill is None else fill
    clean = torch.lerp(scene.bg, found, (1.5 * known).clamp(max=1) * ((a - 0.02) / 0.1).clamp(0, 1))
    behind_out += [3 * (display(near) - shown), reach]
    rim, deep, mass = fronts(raw, distance)
    between = [measured_cover(raw, c, clean, a) for c in (rim, deep)]
    error = opacity_error(raw, deep, clean, a, front_spread(raw, distance, deep), torch.lerp(torch.full_like(apart, 0.02), apart, known))
    behind_out += [*(2 * (t - a) for t in between), 2 * error.clamp(max=1), 3 * (display(deep) - display(rim)).abs().mean(1, keepdim=True), (4 * mass).clamp(0, 1)]
    # Water and crowds move by themselves. Neighbours that contradict each other there blur the scenery.
    behind_out += [(4 * apart.sqrt()).clamp(max=1) * (total > 0.2)]

    # The subject: where each neighbour shows it, and the scenery that then lies behind it.
    at = xy + fore
    o = look(stack, at, m)
    behind = meet(rear, at)
    b = look(torch.cat([scene.bg, slopes(shown), clean], 1), behind)
    ok = o[:, 3:4] * views.sure(True) * inside(at, h, w, m) * inside(behind, h, w)
    miss = o[:, :3] - display(scene.fg + (1 - a) * b[:, :3])
    k = ok / (1 + (miss.abs().mean(1, keepdim=True) / narrow) ** 2)
    out = [4 * mean(miss, ok), 4 * mean(miss.abs().mean(1, keepdim=True), ok)]
    out += _step((1 - a) * along(b[:, 3:9], p) - along(o[:, 4:10], p), miss, k)
    other, change = b[:, 9:] - clean, srgb_to_linear(o[:, :3]) - raw
    top, bottom = (k * other * change).sum((0, 1))[None, None], (k * other.square()).sum((0, 1))[None, None]
    for size in (1, 5):
        s, t = (_box(top, size), _box(bottom, size)) if size > 1 else (top, bottom)
        cover, sure = (1 - (s + floor * (1 - a)) / (t + floor)).clamp(0, 1), t / (t + floor)
        out += [2 * (cover - a), sure]
        if size == 1:
            first = cover, sure
    return Evidence(torch.cat(out + behind_out, 1), *first, tuple(between), error, found, known, apart.sqrt())


def solid(raw, backing, alpha, low=0.8, full=0.9):
    """Opacity high enough to keep a backing colour behind a nearly solid subject.

    The closed-aperture picture fixes what the two layers add up to. Behind a white shirt
    0.2 % of transparency can only be explained by white scenery, and that shows as a
    sharp line once the lens looks past the rim. There the opacity is wrong, not the scenery.
    """
    least = 1 - torch.minimum(raw / backing.clamp_min(1e-4), (1 - raw) / (1 - backing).clamp_min(1e-4)).amin(1, keepdim=True)
    return alpha + ((alpha.detach() - low) / (full - low)).clamp(0, 1) * (least.clamp(0, 1).detach() - alpha).clamp_min(0)


def halve(n, m):
    return nn.Sequential(nn.Conv2d(n, m, 3, 2, 1), nn.SiLU())


class UpdateNet(nn.Module):
    """parts selects what may change. With neighbours=False the evidence is blank and nothing else
    differs, which tells how much a network of this size improves without new observations.
    With contradiction=False it is not told how far the neighbours disagree about the scenery."""

    low, high, count = -1.5, 3.0, 28
    seen_only = False  # colour and opacity change only where neighbours agree on the scenery, see settle
    tolerance = 0.06  # their disagreement that takes most of their say, in linear light
    support = 0.3  # clear looks that carry half the weight

    def __init__(self, width=40, memory=24, parts=PARTS, rounds=3, neighbours=True, contradiction=True):
        super().__init__()
        self.parts, self.rounds, self.neighbours, self.memory, self.contradiction = tuple(parts), rounds, neighbours, memory, contradiction
        self.enter = conv(24 + 3 * len(SCALES) + FEEDBACK - (not contradiction) + memory, width)
        self.volume = nn.Sequential(conv(4 * self.count + 8, 64), conv(64, 48))
        self.down1 = halve(width, 64)
        self.down2 = nn.Sequential(halve(112, 96), conv(96, 96), conv(96, 96, 2), conv(96, 96))
        self.up1 = nn.Sequential(conv(208, 64), conv(64, 64))
        self.up0 = conv(64 + width, width)
        self.plane = nn.Conv2d(64, 2 * self.count, 1)
        self.head = nn.Conv2d(width, 10, 1)
        self.keep = nn.Conv2d(width, 2 * memory, 1)
        for layer in (self.plane, self.head):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        with torch.no_grad():
            self.head.bias[2:4] = -2.0
            self.head.bias[5:9] = -2.0
        self.register_buffer("planes", torch.linspace(self.low, self.high, self.count), persistent=False)

    def scan(self, scene, rgb, views):
        small = lambda v: F.avg_pool2d(v, 2)
        cost = sweep(small(rgb), small(scene.alpha), small(scene.d[:, :1]), views.halved(), self.planes)
        best = torch.cat([lowest(cost[:, 1], self.planes), lowest(cost[:, 2], self.planes)], 1)
        scaled = cost.clone()
        scaled[:, :3] = 6 * (cost[:, :3] - cost[:, :3].mean(0, keepdim=True))
        best = torch.cat([best[:, :1], 8 * best[:, 1:3], best[:, 3:5], 8 * best[:, 5:7], best[:, 7:]], 1)
        return cost, torch.cat([scaled.flatten(0, 1)[None], best], 1)

    def forward(self, scene, rgb, signed, distance, scale, views, radius):
        """The scene after every round."""
        h, w = rgb.shape[-2:]
        near, first = window(distance), scene
        raw = scene.fg + (1 - scene.alpha) * scene.bg
        if self.neighbours:
            cost, seen = self.scan(scene, rgb, views)
            tilt = slopes(views.pictures)
        else:
            cost, seen = None, rgb.new_zeros(1, 4 * self.count + 8, h // 2, w // 2)
        volume = self.volume(seen)
        state, out = rgb.new_zeros(1, self.memory, h, w), []
        up = lambda s, t: torch.cat([s, F.interpolate(t, s.shape[-2:], mode="bilinear", align_corners=False)], 1)
        for turn in range(self.rounds):
            now = replace(scene, d=scene.d.detach(), alpha=scene.alpha.detach(), bg=scene.bg.detach(), fg=scene.fg.detach())
            fill = extended(raw, now.alpha)
            if self.neighbours:
                evidence = feedback(now, rgb, views, tilt, distance, fill, strict=self.seen_only, support=self.support)
            else:
                none = torch.zeros_like(now.alpha)
                features = torch.cat([rgb.new_zeros(1, FEEDBACK - 10, h, w), 3 * (display(fill[0]) - display(now.bg)), fill[1], none.expand(-1, 6, -1, -1)], 1)
                evidence = Evidence(features, now.alpha, none, (now.alpha, now.alpha), none + 0.15, now.bg, none, none)
            features = evidence.features if self.contradiction else evidence.features[:, :-1]
            m0 = self.enter(torch.cat([context(now, rgb, signed, distance, scale, radius), features, state], 1).contiguous(memory_format=torch.channels_last))
            m1 = torch.cat([self.down1(m0), volume], 1)
            half = self.up1(up(m1, self.down2(m1)))
            y = self.up0(up(m0, half))
            o = self.head(y).float()
            new, gate = self.keep(y).float().chunk(2, 1)
            state = torch.lerp(state, new.tanh(), gate.sigmoid())
            d = scene.d
            if turn == 0:
                logits = self.plane(half).float()[0].unflatten(0, (2, self.count))
                if cost is not None:
                    visible, hidden = _box(cost[None, :, 1], 5)[0], _box(cost[None, :, 2], 5)[0]
                    logits = logits - torch.stack([excess(visible), excess(torch.minimum(visible, hidden))])
                planes = (logits.softmax(1) * self.planes[:, None, None]).sum(1)[None]
                d = d + o[:, 2:4].sigmoid() * (F.interpolate(planes, (h, w), mode="bilinear", align_corners=False) - d)
            d = d + 0.3 * o[:, :2].tanh()
            scene = self.settle(scene, first, d, raw, near, o, evidence, fill)
            out.append(scene)
        return out

    def settle(self, scene, first, d, raw, near, o, seen, fill):
        """Apply one round within what the parts, the closed aperture and the order of the layers allow."""
        on = lambda p: p in self.parts
        agreed = torch.exp(-((seen.apart / self.tolerance) ** 2)) if self.seen_only else 1.0
        alpha, bg, fg = scene.alpha, scene.bg, scene.fg
        front = d[:, :1] if on("front") else first.d[:, :1]
        back = d[:, 1:] if on("back") else first.d[:, 1:]
        if on("cover"):
            # What a rim looks like is learned from composites, and real ones differ. Without a new
            # observation the network would replace one guess by another.
            firm = seen.known * agreed * torch.exp(-((seen.error / 0.35) ** 2)) if self.seen_only else 1.0
            start = torch.lerp(alpha, torch.lerp(*seen.between, o[:, 9:10].sigmoid()), near * firm * o[:, 8:9].sigmoid())
            start = torch.lerp(start, seen.cover, near * seen.sure * o[:, 5:6].sigmoid())
            logit = torch.logit(start.clamp(0.002, 0.998))
            change = (logit + 3 * o[:, 4:5].tanh()).sigmoid() - logit.sigmoid()
            # Left free, networks cut soft rims with a hard edge. No further than the measurement may be off.
            limit = 0.02 + seen.error.clamp(max=1)
            alpha = attached(first.alpha, (start + near * firm * limit * (change / limit).tanh()).clamp(0, 1))
        if on("colour"):
            covered = ((alpha.detach() - 0.02) / 0.1).clamp(0, 1)
            bg = torch.lerp(bg, fill[0], near * covered * (fill[1] > 0) * o[:, 7:8].sigmoid())
            bg = torch.lerp(bg, seen.found, near * covered * seen.known * agreed * o[:, 6:7].sigmoid())
        if on("cover") or on("colour"):
            bg = bg.clamp(0, 1)
            alpha = solid(raw, bg, alpha)
            bg, fg = feasible(raw, bg, alpha)
        # Behind the subject the scenery stays behind. Beside it, it may be nearer than the subject.
        room = torch.maximum(front.detach() - 0.02, first.d[:, 1:]) + 4 * (1 - 20 * alpha.detach()).clamp(0, 1)
        return replace(scene, d=torch.cat([front, torch.minimum(back, room)], 1).clamp(-1.8, 4.0), alpha=alpha, bg=bg, fg=fg)


def load_update(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    parts = tuple(p for p, used in zip(PARTS, state.pop("parts").tolist()) if used)
    support = float(state.pop("support", 0.3))
    net = UpdateNet(parts=parts, rounds=int(state.pop("rounds")), neighbours=bool(state.pop("neighbours")), contradiction=bool(state.pop("contradiction", False)))
    net.load_state_dict(state, strict=True)
    net.support = support
    return net.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
