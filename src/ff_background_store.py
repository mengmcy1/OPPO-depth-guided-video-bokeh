"""Background Gaussians kept over a whole clip and carried into each frame.

The per-frame retrieval looks at four frames at most twelve steps away. What the
subject covers for longer is lost to it. Here every scenery pixel of a key frame is a
small Gaussian at (x, y, relative disparity). One 4 x 4 projective motion per step moves
all of them, the hidden ones included, so no flow has to be guessed behind the subject.
It is solved from visible flow and relative depth. No pose or focal length is needed.

Each place keeps its most reliable observation, not its latest one: scenery seen right
next to the subject carries subject colour. The result is handed to the Query as extra
candidates in the format of ff_query_observations.
"""

import numpy as np
import torch
from torch.nn import functional as F

STEP = 4  # frames between two key frames, one of the distances the retrieval uses too


def pixels(h, w, device):
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    return torch.stack((x, y), -1).double()


def sample(image, uv):
    """Bilinear lookup of a C x H x W image at zero-based pixel centres."""
    h, w = image.shape[-2:]
    grid = (uv.to(image.dtype) + 0.5) * image.new_tensor([2 / w, 2 / h]) - 1
    return F.grid_sample(image[None], grid[None], align_corners=False, padding_mode="border")[0]


def agreement(a, b, forward, backward, uv):
    """How far a flow can be trusted: inside the picture, consistent both ways, same colour."""
    h, w = a.shape[-2:]
    t = uv + forward
    inside = ((t >= 0) & (t <= t.new_tensor([w - 1, h - 1]))).all(-1)
    cycle = (forward.permute(2, 0, 1).float() + sample(backward.permute(2, 0, 1).float(), t)).norm(dim=0)
    photo = (a - sample(b, t)).abs().mean(0) * 255
    return torch.where(inside, 1 / (1 + cycle**2) / (1 + photo / 12), torch.zeros_like(cycle)).double()


def _frame(uv, h, w):
    return uv.new_tensor([(w - 1) / 2, (h - 1) / 2]), 2 / max(h, w)


def solve_motion(q, other, flow, weight, uv, *, rounds=10, stride=6, pull=1e-5, planar=False):
    """The matrix T with (x', y', 1, q') ~ T (x, y, 1, q), robust to moving things.

    Relative disparity is affine in inverse depth, so camera motion, focal length and
    the unknown gauge of the depth estimate all end up in T. On a single plane, such as
    open ground, depth and image position say the same and T is not unique. A weak pull
    towards no motion then keeps other depths from flying off. planar ignores depth, as
    a 2D control. Returns None without enough support.
    """
    h, w = q.shape
    centre, s = _frame(uv, h, w)
    grid = slice(stride // 2, None, stride)
    pick = lambda v: v[grid, grid].reshape(-1, *v.shape[2:]).double()
    p, t = pick((uv - centre) * s), pick((uv + flow - centre) * s)
    d, e, k = pick(q), pick(sample(other[None], uv + flow)[0]), pick(weight)
    good = k > 0.05
    if good.sum() < 200:
        return None
    p, t, d, e, k = p[good], t[good], d[good], e[good], k[good]
    x = torch.stack([p[:, 0], p[:, 1], torch.ones_like(d), d], 1)
    y = torch.stack([t[:, 0], t[:, 1], e], 1)
    zero, use, scale = torch.zeros_like(x), k.clone(), torch.ones_like(k)
    free = torch.ones(16, dtype=torch.bool, device=x.device)
    free[[3, 7, 11]] = not planar
    free[10] = False  # the overall scale
    rest = torch.eye(4, device=x.device, dtype=x.dtype).flatten()
    for _ in range(rounds):
        rows = (
            torch.cat([x, zero, -y[:, :1] * x, zero], 1),
            torch.cat([zero, x, -y[:, 1:2] * x, zero], 1),
            torch.cat([zero, zero, -y[:, 2:] * x, x], 1),
        )
        root = use.sqrt() / scale.abs().clamp_min(0.05)
        a = torch.cat([r * (c * root)[:, None] for r, c in zip(rows, (1.0, 1.0, 0.15))])
        miss, a = -a @ rest, a[:, free]
        v = rest.clone()
        v[free] += torch.linalg.solve(a.T @ a + pull * use.sum() * torch.eye(a.shape[1], device=x.device, dtype=x.dtype), a.T @ miss)
        motion = v.view(4, 4)
        z = x @ motion.T
        scale = z[:, 2]
        error = (z[:, :2] / scale[:, None] - y[:, :2]).norm(dim=1) / s
        sure = error[k > 0.3]
        width = (sure if len(sure) > 50 else error).median().clamp_min(0.25)
        use = k / (1 + (error / (2 * width)) ** 2)
    return motion if torch.isfinite(motion).all() else None


def carry(motion, uv, q):
    """Positions and disparities after the motion, and which points stay in front of the camera."""
    centre, s = _frame(uv, *q.shape)
    p = (uv - centre) * s
    z = torch.stack([p[..., 0], p[..., 1], torch.ones_like(p[..., 0]), q.double()], -1) @ motion.T
    return z[..., :2] / z[..., 2:3] / s + centre, z[..., 3] / z[..., 2], z[..., 2] > 1e-3


def splat(position, q, value, keep, shape, *, sigma=0.4):
    """Normalised isotropic Gaussians, nearer ones first. Returns value, disparity, coverage."""
    h, w = shape
    p, d, v = position[keep].float(), q[keep].float(), value[:, keep].float()
    total, cover = torch.zeros(v.shape[0] + 2, h * w, device=p.device), torch.zeros(h * w, device=p.device)
    order = torch.exp(12 * d.clamp(0, 1))
    for y in (-1, 0, 1):
        for x in (-1, 0, 1):
            t = p.round() + p.new_tensor([x, y])
            ok = ((t >= 0) & (t <= p.new_tensor([w - 1, h - 1]))).all(1)
            g = torch.exp(-((t - p) ** 2).sum(1) / (2 * sigma**2))[ok]
            i, m = (t[ok, 1] * w + t[ok, 0]).long(), g * order[ok]
            cover.index_add_(0, i, g)
            total.index_add_(1, i, torch.cat([v[:, ok] * m, (d[ok] * m)[None], m[None]]))
    out = total[:-1] / total[-1].clamp_min(1e-9)
    return out[:-1].view(-1, h, w), out[-1].view(h, w), (cover / (2 * np.pi * sigma**2)).clamp(max=1).view(h, w)


def spacing(mask, limit=8):
    """Distance from the subject in pixels, up to limit."""
    m = mask[None, None].float()
    return sum((F.max_pool2d(m, 2 * r - 1, 1, r - 1)[0, 0] < 0.5).float() for r in range(1, limit + 1))


class BackgroundStore:
    def __init__(self, rgb, q, mask, raft, transform, *, step=STEP, planar=False):
        """rgb T x H x W x 3 bytes, q float in [0, 1], mask bool, all on one grid."""
        from .ff_query_flow import raw_flow

        self.rgb = torch.as_tensor(rgb, device="cuda").permute(0, 3, 1, 2)
        self.q, self.mask = torch.as_tensor(q, device="cuda").float(), torch.as_tensor(mask, device="cuda")
        self.step, self.uv, self.motion = step, pixels(*q.shape[1:], "cuda"), {}
        for a in range(len(rgb) - step):
            b = a + step
            there, back = raw_flow(raft, transform, rgb[a], rgb[b : b + 1], pairs=1)[0].double()
            x, y = self.colour(a), self.colour(b)
            for i, j, u, v, f, g in ((a, b, x, y, there, back), (b, a, y, x, back, there)):
                self.motion[i, j] = solve_motion(self.q[i], self.q[j], f, agreement(u, v, f, g, self.uv) * ~self.mask[i], self.uv, planar=planar)

    def colour(self, j):
        return self.rgb[j].float() / 255

    def sources(self, j, reach=None):
        """Motion into frame j from every frame that a chain of steps connects to it."""
        out = {}
        for sign in (-1, 1):
            total, k = torch.eye(4, device="cuda", dtype=torch.float64), j
            while 0 <= k + sign * self.step < len(self.q) and (reach is None or abs(k + sign * self.step - j) <= reach):
                motion = self.motion[k + sign * self.step, k]
                if motion is None:
                    break
                total, k = total @ motion, k + sign * self.step
                out[k] = total
        return out

    def recall(self, j, *, slots=2, size=31, least=0.1, reach=None):
        """The most reliable observations per pixel: colour, disparity, trust (0 where none).

        A source that disagrees with the visible scenery keeps a low trust and only
        fills places that nothing better covers. least rejects it altogether.
        """
        h, w = self.q.shape[1:]
        shown = self.colour(j)
        clear = (F.max_pool2d(self.mask[j][None, None].float(), 5, 1, 2)[0, 0] < 0.5).float()
        pool = lambda v: F.avg_pool2d(v[None, None], size, 1, size // 2)[0, 0]
        best = [torch.zeros(slots, h, w, device="cuda"), torch.zeros(slots, 3, h, w, device="cuda"), torch.zeros(slots, h, w, device="cuda"), torch.zeros(slots, h, w, device="cuda")]
        for k, motion in self.sources(j, reach).items():
            room = spacing(self.mask[k])
            position, d, front = carry(motion, self.uv, self.q[k])
            value, d, cover = splat(position, d, torch.cat([self.colour(k), room[None]]), (room >= 1) & front, (h, w))
            colour, room, there = value[:3], value[3], (cover > 0.35).float()
            error = torch.stack([(torch.roll(colour, (y, x), (-2, -1)) - shown).abs().mean(0) for y in (-1, 0, 1) for x in (-1, 0, 1)]).amin(0)
            seen = clear * there
            # Compared where the scenery is visible. With nothing to compare the source is taken as it is.
            level = (pool(error * seen) + 0.0005) / (pool(seen) + 0.01)
            trust = torch.exp(-((level / 0.08) ** 2)) * there
            score = there * (trust >= least) * (0.02 + trust) * ((room - 0.5) / 4).clamp(0.05, 1) * max(0.2, 1 - 0.002 * abs(k - j))
            pile = [torch.cat([a, b[None]]) for a, b in zip(best, (score, colour, d, trust))]
            _, order = pile[0].topk(slots, 0)
            best = [torch.gather(v, 0, order if v.dim() == 3 else order[:, None].expand(-1, 3, -1, -1)) for v in pile]
        score, colour, d, trust = best
        return colour, d, torch.where(score > 0, trust.clamp_min(1e-3), torch.zeros_like(trust))

    def candidates(self, j, bank, *, slots=2, reach=None):
        """The same in the ten channels of the retrieval bank, to be appended to it."""
        colour, d, trust = self.recall(j, slots=slots, reach=reach)
        far, quality = bank[0, 0, 4].float(), bank[0, 0, 6].float()
        d = d.clamp(0, 1) * 255
        rows = [
            torch.stack([*(colour[s] * 255), d[s], far, torch.where(trust[s] > 0, 1 + 254 * trust[s], trust[s]), quality,
                         255 / (1 + (d[s] - far).abs() / 255 * 12), torch.full_like(far, 128.0), torch.full_like(far, 200.0)])
            for s in range(slots)
        ]
        return torch.stack(rows)[None].round().clamp(0, 255).to(bank.dtype)
