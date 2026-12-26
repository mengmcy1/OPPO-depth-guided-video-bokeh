"""Neighbouring frames as pupil samples of the current one, to correct its two layers.

In the scene gauge the subject is at disparity 1 and the backing near 0. Rectify another
frame on the plane d=0. A point of disparity d then appears moved by p d, which is what
a ray through pupil position p shows with the focus on that plane. So a neighbour that
moved by less than about a lens radius has photographed part of what the aperture sees.
Rendering the two layers at p and comparing with that photograph tests their depth,
opacity and backing where they matter.

The motion comes from optical flow and the predicted depth, without poses. The scene,
subject included, has to be static between the frames used here.
"""

from dataclasses import replace

import numpy as np
import torch
from torch.nn import functional as F

from .ff_optical_gs import display
from .ff_relief_shape import render
from .ff_shutter import feasible

SPREAD = dict(front=0.15, back=0.10, alpha=0.35, colour=0.08)  # how far each part is expected to be off
STEEP = dict(front=(0.02, 2), back=(0.02, 2), alpha=(0.25, 1), colour=(0.05, 1))  # change per pixel, grid step
RATE = dict(front=0.02, back=0.02, alpha=0.15, colour=0.03)


def soften(image, times=1):
    k = image.new_tensor([1.0, 2.0, 1.0])
    k = (k[:, None] * k / 16)[None, None].expand(len(image), 1, 3, 3)
    for _ in range(times):
        image = F.conv2d(F.pad(image[None], (1, 1, 1, 1), mode="replicate"), k, groups=len(image))[0]
    return image


def rectify(image, plane):
    """Another frame on the pixel grid of this one, for the plane d=0. plane is a 3 x 3 array."""
    h, w = image.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=image.device), torch.arange(w, device=image.device), indexing="ij")
    p = torch.stack([x, y, torch.ones_like(x)], -1).double() @ torch.as_tensor(plane, device=image.device, dtype=torch.float64).T
    grid = ((p[..., :2] / p[..., 2:]).float() + 0.5) * image.new_tensor([2 / w, 2 / h]) - 1
    return F.grid_sample(image[None], grid[None], align_corners=False, padding_mode="border", mode="bicubic")[0].clamp(0, 1), (grid.abs() <= 1).all(-1)


def offset(plane, direction, centre):
    """Pupil position of a view at one image point, from x' ~ plane x + d direction."""
    g = np.linalg.inv(plane) @ direction
    return -(g[:2] - np.asarray(centre) * g[2])


def solve_view(d, flow, weight, uv, subject, *, rounds=24, stride=3, pull=1e-5, coarse=8.0):
    """x' ~ plane x + d direction from flow. Returns plane, direction, residual in pixels, or None.

    Over flat scenery the subject alone tells how large the parallax is. Both therefore
    get the same total weight, and points are only called outliers step by step.
    """
    h, w = d.shape
    centre, s = uv.new_tensor([(w - 1) / 2, (h - 1) / 2]), 2 / max(h, w)
    grid = slice(stride // 2, None, stride)
    pick = lambda v: v[grid, grid].reshape(-1, *v.shape[2:]).double()
    p, t, q, k, front = pick((uv - centre) * s), pick((uv + flow - centre) * s), pick(d), pick(weight), pick(subject.double()) > 0.5
    good = k > 0.05
    p, t, q, k, front = p[good], t[good], q[good], k[good], front[good]
    if front.sum() < 40 or (~front).sum() < 200:
        return None
    sure = [k[g] > 0.3 for g in (front, ~front)]
    weight = torch.where(front, k / k[front].sum(), k / k[~front].sum())
    weight = weight / weight.max()
    x = torch.stack([p[:, 0], p[:, 1], torch.ones_like(q), q], 1)
    zero, use, scale = torch.zeros_like(x), weight.clone(), torch.ones_like(weight)
    rest = torch.eye(3, 4, device=x.device, dtype=x.dtype).flatten()
    free = torch.arange(12, device=x.device) != 10
    for turn in range(rounds):
        root = (use.sqrt() / scale.abs().clamp_min(0.05))[:, None]
        a = torch.cat([torch.cat([x, zero, -t[:, :1] * x], 1) * root, torch.cat([zero, x, -t[:, 1:] * x], 1) * root])
        miss, a = -a @ rest, a[:, free]
        v = rest.clone()
        v[free] += torch.linalg.solve(a.T @ a + pull * use.sum() * torch.eye(11, device=x.device, dtype=x.dtype), a.T @ miss)
        m = v.view(3, 4)
        z = x @ m.T
        scale = z[:, 2]
        error = (z[:, :2] / scale[:, None] - t).norm(dim=1) / s
        width = max([float(error[g][ok].median()) for g, ok in zip((front, ~front), sure) if ok.sum() > 20] + [0.15])
        use = weight / (1 + (error / (2 * max(width, coarse * 0.6**turn))) ** 2)
    if not torch.isfinite(m).all():
        return None
    to = torch.tensor([[s, 0, -centre[0] * s], [0, s, -centre[1] * s], [0, 0, 1]], device=x.device, dtype=x.dtype)
    back = torch.linalg.inv(to)
    plane, direction = back @ m[:, :3] @ to, back @ m[:, 3]
    return (plane / plane[2, 2]).cpu().numpy(), (direction / plane[2, 2]).cpu().numpy(), width


def _unit(like):
    return torch.tensor([[0.0, 1.0]], device=like.device)


def register(scene, views, region, *, rounds=((8, 40), (4, 40), (2, 40), (1, 40))):
    """Refine pupil position and alignment of every view by rendering, coarse to fine, with fixed layers."""
    n, start = len(views), torch.stack([v[2] for v in views])
    size = start.norm(dim=1).median().clamp_min(0.5)
    shift, bend = torch.zeros(n, 2, device=start.device, requires_grad=True), torch.zeros(n, 2, 3, device=start.device, requires_grad=True)
    h, w = views[0][0].shape[-2:]
    y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=start.device), torch.linspace(-1, 1, w, device=start.device), indexing="ij")
    base = torch.stack([x, y, torch.ones_like(x)], -1)

    def moved(i):
        grid = base @ (torch.eye(2, 3, device=start.device) + bend[i] * (2 / w)).T
        return F.grid_sample(views[i][0][None], grid[None], align_corners=True, padding_mode="border")[0]

    for k, steps in rounds:
        opt = torch.optim.Adam([dict(params=[shift], lr=0.06 * size * min(1.0, k / 4 + 0.25)), dict(params=[bend], lr=0.12 * min(2.0, k / 2 + 0.25))], betas=(0.8, 0.95))
        pool = (lambda v, k=k: F.avg_pool2d(v[None], k, k)[0]) if k > 1 else (lambda v: soften(v, 2))
        for _ in range(steps):
            loss = 0.0
            for i in torch.randperm(n)[:4].tolist():
                shown = display(render(scene, _unit(start), (start[i] + shift[i])[None], fill=True)[0])
                m = pool((region * views[i][1])[None])[0]
                e = (pool(shown) - pool(moved(i))).square().mean(0)
                loss = loss + ((e + 1e-4).sqrt() * m).sum() / m.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return [(moved(i), views[i][1], start[i] + shift[i]) for i in range(n)]


def carry(scene, change, flow):
    """Bring the depth correction of another frame to this one, for frames with too few close neighbours.

    change is what fit added to the two depths there, flow leads from this frame to that one.
    Without it a clip would jump back to the flat subject wherever the camera paused or began.
    """
    h, w = scene.d.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=flow.device), torch.arange(w, device=flow.device), indexing="ij")
    grid = (torch.stack([x, y], -1) + flow + 0.5) * flow.new_tensor([2 / w, 2 / h]) - 1
    moved = F.grid_sample(change, grid[None].to(change), align_corners=False, padding_mode="border")
    front = scene.d[:, :1] + moved[:, :1]
    back = torch.minimum(scene.d[:, 1:] + moved[:, 1:], torch.maximum(front - 0.02, scene.d[:, 1:]))
    return replace(scene, d=torch.cat([front, back], 1))


def verdict(before, after):
    """The pair that decides the self-check: the worst zone if any got worse, else the one that gained most.

    Averaged over the whole picture a repaired rim hardly counts, so rim and picture are judged apart.
    """
    share = [b / a for a, b in zip(before, after)]
    i = int(np.argmax(share) if max(share) > 1 else np.argmin(share))
    return before[i], after[i]


def mismatch(layers, view, region, noise=None):
    """Mean difference between a rendered and a photographed neighbour. noise makes it robust, for fitting."""
    picture, ok, p = view
    m = region * ok
    e = (soften(display(render(layers, _unit(picture), p[None], fill=True)[0]), 2) - soften(picture, 2)).square().mean(0)
    e = 2 * ((1 + e / noise**2).sqrt() - 1) if noise else (e + 1e-4).sqrt()
    return (e * m).sum() / m.sum()


def left_out(scene, views, distance, whole=False):
    """Mismatch of the views that no correction may read, every fourth, near the rim and with whole also everywhere."""
    region = (distance.abs() <= 24).float()[0, 0]
    zones = [region, torch.ones_like(region)] if whole else [region]
    with torch.no_grad():
        return [float(np.mean([float(mismatch(scene, u, z)) for u in views[1::4]])) for z in zones]


def fit(scene, views, distance, parts=("front", "back", "alpha", "colour"), *, steps=90, prior=0.01, noise=0.012, seed=0, whole=False):
    """Correct the layers near the silhouette, or with whole everywhere. Returns them with the errors of the views left out, before and after.

    views holds (rectified picture, valid pixels, pupil position). The picture through
    the closed aperture stays as it is. Every fourth view is never fitted. The subject
    comes in as a flat plate. Corrected near its rim only, it would turn from soft to
    sharp at some distance from the rim, so whole also gives its inside and the visible
    scenery their depth. The errors are then those of verdict.
    """
    torch.manual_seed(seed)
    h, w = scene.alpha.shape[-2:]
    near, region = ((22 - distance.abs()) / 10).clamp(0, 1), (distance.abs() <= 24).float()[0, 0]
    raw = (scene.fg + (1 - scene.alpha) * scene.bg).detach()
    hidden = ((scene.alpha - 0.05) / 0.5).clamp(0, 1)
    deep = hidden
    if whole:
        near, region, deep = torch.ones_like(near), torch.ones_like(region), torch.ones_like(hidden)
    area, start = (near > 0).float().mean(), torch.logit(scene.alpha.clamp(0.003, 0.997))
    v = {k: torch.zeros(1, 3 if k == "colour" else 1, h // STEEP[k][1], w // STEEP[k][1], device=raw.device, requires_grad=True) for k in parts}
    opt = torch.optim.Adam([dict(params=[v[k]], lr=RATE[k]) for k in parts], betas=(0.9, 0.99))

    def build():
        get = lambda k: F.interpolate(v[k], (h, w), mode="bilinear", align_corners=False) if k in parts else 0.0
        alpha = (scene.alpha + (start + 3 * near * get("alpha")).sigmoid() - start.sigmoid()).clamp(0, 1)
        bg, fg = feasible(raw, (scene.bg + near * hidden * get("colour")).clamp(0, 1), alpha)
        front = scene.d[:, :1] + near * get("front")
        back = torch.minimum(scene.d[:, 1:] + near * deep * get("back"), torch.maximum(front - 0.02, scene.d[:, 1:]))
        return replace(scene, fg=fg, bg=bg, alpha=alpha, d=torch.cat([front, back], 1))

    def cost():
        total = 0.0
        for k in parts:
            q, n = STEEP[k]
            total = total + v[k].square().mean() / SPREAD[k] ** 2 + (v[k].diff(dim=-1).square().mean() + v[k].diff(dim=-2).square().mean()) / (q * n) ** 2
        return total / area

    train, before = [u for i, u in enumerate(views) if i % 4 != 1], left_out(scene, views, distance, whole)
    for _ in range(steps):
        layers = build()
        chosen = torch.randperm(len(train))[:3]
        loss = sum(mismatch(layers, train[i], region, noise) for i in chosen) / len(chosen) + prior * cost()
        opt.zero_grad()
        loss.backward()
        opt.step()
        for g in opt.param_groups:
            g["lr"] *= 0.985
    with torch.no_grad():
        layers = build()
    return layers, *verdict(before, left_out(layers, views, distance, whole))
