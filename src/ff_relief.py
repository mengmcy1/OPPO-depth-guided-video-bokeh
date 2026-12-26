"""Surface relief for the tracked subject in the video Gaussian scene.

The deployed scene places every subject pixel on one plane. The video depth
prior does measure most of a solid subject's relief, but on thin or badly tracked
shapes it mixes in the background. Predict where the measurement can be
trusted, and move only the front Gaussians along their central rays.

Coverage, colours and the backing are untouched, so the image through a closed
aperture is the same for any network output.
"""

from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from .ff_query_surfaces import conv

SCALES = (5, 17, 49)
LIMIT = 1.5
# Share of the relief read from one frame that a real lens is given. Against photographs through
# a real large aperture 0.7 keeps 85 % of the gain, and no subject in focus gets worse. In full,
# a wrong depth, such as the dark breast of a swan, blurs what should be sharp.
MODEST = 0.7


def _box(x, k):
    return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)


def measured(signed, distance, radius):
    """Relief cues in the scene gauge (subject mean 0, backing median about -1).

    signed is the calibrated disparity offset from the focus anchor in pixels of
    blur radius, distance the signed distance to the silhouette (inside positive).
    """
    v = (signed / radius).clamp(-LIMIT, LIMIT)
    inside = (distance > 0).float()
    core = (distance > 2.5).float()
    # The prior blends subject and backing within a few pixels of the silhouette.
    # Continue the interior to the rim, trusting deeper samples more, and hand
    # over gradually. A hard switch leaves a dashed step along the contour.
    depth = ((distance - 4) / 6).clamp(0, 1)
    total = _box(depth, 21)
    rim = _box(v * depth, 21) / total.clamp_min(1e-5)
    rim = torch.where(total > 0.004, rim, v)
    take = ((distance - 3) / 7).clamp(0, 1)
    clean = torch.lerp(rim, v, take * take * (3 - 2 * take)) * inside
    out = [clean]
    for k in SCALES:
        # Interior samples first. Fall back to all subject samples on thin parts.
        weight = core + 0.02 * inside
        total = _box(weight, k)
        mean = _box(v * weight, k) / total.clamp_min(1e-5)
        spread = (_box(v.square() * weight, k) / total.clamp_min(1e-5) - mean.square()).clamp_min(0).sqrt()
        known = (total > 1e-5).float()
        out += [mean * known, spread * known, _box(core, k)]
    return v, inside, torch.cat(out, 1)


def scale_cues(signed, distance, radius):
    """Global evidence about the depth gauge: subject spread and visible backing share.

    When the subject hides nearly all of the backing, the two-point calibration
    has nothing to hold on to and stretches the relief without bound. On the B
    training scenes a spread above 0.7 of the subject-backing gap was unreliable.
    """
    inside = (distance > 2.5).float()
    n = inside.sum((-2, -1), keepdim=True).clamp_min(1)
    v = signed / radius
    mean = (v * inside).sum((-2, -1), keepdim=True) / n
    spread = (((v - mean).square() * inside).sum((-2, -1), keepdim=True) / n).sqrt()
    backing = (distance < -4).float().mean((-2, -1), keepdim=True)
    return torch.cat([spread, backing], 1)


def reliable(cues):
    t = ((cues[:, :1] - 0.55) / 0.25).clamp(0, 1)
    return 1 - t * t * (3 - 2 * t)


class ReliefNet(nn.Module):
    """Mixture over smoothed measurements, a trust gate, and a small bounded residual."""

    def __init__(self, width=32):
        super().__init__()
        self.enter = conv(9 + 1 + 3 * len(SCALES) + 2, width)
        self.down1 = conv(width, 48, 2)
        self.down2 = nn.Sequential(conv(48, 64, 2), conv(64, 64, 2), conv(64, 64))
        self.up1 = conv(112, 48)
        self.up0 = conv(48 + width, width)
        self.head = nn.Conv2d(width, 3 + len(SCALES), 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[0] = -4.0  # start from the deployed single plane

    def forward(self, scene, rgb, signed, distance, radius, scale):
        v, inside, cues = measured(signed, distance, radius)
        alpha = scene.alpha
        x = torch.cat(
            [
                2 * rgb - 1,
                (distance / 16).clamp(-1, 1),
                (distance / 64).clamp(-1, 1),
                2 * alpha - 1,
                scene.d.clamp(-2, 2),
                v,
                cues,
                scale.clamp(0, 1.5).expand(-1, -1, *rgb.shape[-2:]),
            ],
            1,
        )

        def cat(a, b):
            return torch.cat([a, F.interpolate(b, a.shape[-2:], mode="bilinear", align_corners=False)], 1)

        a = self.enter(x.contiguous(memory_format=torch.channels_last))
        b = self.down1(a)
        out = self.head(self.up0(cat(a, self.up1(cat(b, self.down2(b)))))).float()
        gate = out[:, :1].sigmoid() * reliable(scale)
        options = torch.cat([cues[:, :1], cues[:, 1::3]], 1)
        mix = (out[:, 2:].softmax(1) * options).sum(1, keepdim=True)
        height = (gate * (mix + 0.25 * out[:, 1:2].tanh())).clamp(-LIMIT, LIMIT)
        return height, gate


def apply(scene, height, amount=1.0):
    """Shift front Gaussians in depth. They never pass behind their own backing."""
    front = scene.d[:, :1] + amount * height
    front = torch.maximum(front, torch.minimum(scene.d[:, 1:] + 0.02, scene.d[:, :1]))
    return replace(scene, d=torch.cat([front.clamp(-1.8, 4.0), scene.d[:, 1:]], 1))


class Steady:
    """Relief that keeps its value from frame to frame, so that blur inside the subject does not breathe.

    Every place takes part of the relief it had one frame earlier, found by optical flow,
    as far as the flow can be trusted and the place was on the subject then too.
    """

    def __init__(self, raft, keep=0.7):
        self.raft, self.keep, self.last = raft, keep, None

    def __call__(self, rgb, height, distance):
        """rgb is h x w x 3 in bytes, height and distance are 1 x 1 x h x w."""
        from .ff_background_store import agreement, pixels, sample
        from .ff_query_flow import raw_flow

        if self.last is not None:
            before, old, where = self.last
            cuda = lambda v: torch.as_tensor(v.copy(), device=height.device).permute(2, 0, 1).float() / 255
            uv = pixels(*rgb.shape[:2], height.device)
            forward, backward = raw_flow(*self.raft, rgb, before[None], pairs=1)[0].double()
            trust = agreement(cuda(rgb), cuda(before), forward, backward, uv).float()
            came = sample(torch.cat([old[0], (where[0] > 0).float()]), uv + forward)
            # A limb blurred by motion is hard to follow. Its surroundings on the subject move alike.
            inside = (distance > 0).float()
            share = _box(trust[None, None] * inside * came[1:2][None], 15) / _box(inside, 15).clamp_min(1e-3)
            height = torch.lerp(height, came[:1][None], self.keep * share.clamp(0, 1).sqrt() * (came[1:2][None] > 0.5))
        self.last = rgb.copy(), height, distance
        return height


def focus_depths(signed, distance, radius, *, point=None, share=0.85, spread=3.0):
    """Depth above the subject's mean to focus on in every frame, for a subject with MODEST relief.

    A flat subject is sharp wherever the focus lies in it. With relief the mean depth is the
    flank of a dog that walks towards the camera, and its face is blurred. Cameras take what
    is closest, so without a point the near part of the subject is used: the depth above
    share of it. A point, x and y in pixels of the first frame, gives the share instead, and
    the focus keeps this rank between front and rear while the subject moves. signed and
    distance hold 1 x 1 x h x w per frame.
    """
    found = []
    for s, d in zip(signed, distance):
        relief = measured(s, d, radius)[2][:, :1]
        inside = d > 4 if (d > 4).sum() > 200 else d > 0
        value = relief[inside]
        if not len(value):
            found.append(found[-1] if found else 0.0)
            continue
        if point is not None:
            x, y = (int(v) for v in point)
            here = (..., slice(max(0, y - 8), y + 9), slice(max(0, x - 8), x + 9))
            if inside[here].any():
                share = float((value < relief[here][inside[here]].median()).float().mean())
            point = None
        order = value.sort().values
        found.append(float(order[min(len(order) - 1, int(share * len(order)))]))
    t = torch.arange(len(found), dtype=torch.float32)
    weight = torch.exp(-((t[:, None] - t[None]) ** 2) / (2 * spread**2))
    return (MODEST * weight @ torch.tensor(found) / weight.sum(1)).tolist()


def lens_scene(relief, plane, focus, radius, *, keep=1.0, fade=4.0):
    """The scene as seen by a lens that keeps a tracked subject sharp.

    relief and plane differ in front depth only. With the focus on the subject
    the whole subject stays in focus, as on the deployed path. Relief enters as
    the focus leaves the subject by fade pixels of blur. keep=0 is the physical lens.
    """
    away = abs(1.0 - float(focus)) * radius
    t = min(1.0, max(0.0, away / fade))
    weight = 1 - keep * (1 - t * t * (3 - 2 * t))
    return replace(relief, d=torch.lerp(plane.d, relief.d, weight))


def predict(net, scene, rgb, signed, distance, span, radius, *, factor=2):
    """Relief for a deployed scene whose depth unit is radius and whose backing is span away.

    The network was trained on 512-pixel views, where the prior mixes surfaces
    over about four pixels. Run the 1024-pixel video at that scale and enlarge
    the smooth height field. Pixel distances shrink with the image.
    """
    h, w = rgb.shape[-2:]

    def small(x):
        return F.avg_pool2d(x, factor) if factor > 1 else x

    unit = replace(scene, alpha=small(scene.alpha), d=small(1 + (scene.d - 1) * (radius / span)))
    signed, distance = small(signed), small(distance) / factor
    height, gate = net(unit, small(rgb), signed, distance, span, scale_cues(signed, distance, span))

    def large(x):
        return F.interpolate(x, (h, w), mode="bilinear", align_corners=False) if factor > 1 else x

    return large(height) * (span / radius), large(gate)
