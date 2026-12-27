"""Relief of a subject that moves as one piece, from its own motion.

A car that drives past turns its side to the camera. Seen from the car, the camera walks
around it, which is the case of a subject at rest. So the motion of the subject against
the camera is solved from flow inside the subject alone (the camera model of
ff_joint_motion), and every pixel then gets the depth that explains its flow in all
neighbouring frames together. Scenery takes no part, so it does not matter who moves.

Motion gives the relief as a share of the distance to the camera. The lens needs it as a
share of the step from the subject to the scenery, and how far away the scenery is, the
subject's own motion cannot tell. A single frame can: one number for two large areas is far
easier than the relief itself. ratio is that number.

A hollow shape that turns the other way moves nearly like the true one. The single-frame
relief decides between them. And whether anything was learned is seen on frames that took
no part (explained): without parallax, as when the camera travels along, or when limbs
bend, the new relief explains them no better than before, and the old one stays.
"""

from dataclasses import dataclass

import torch

from .ff_joint_motion import _Model, _robust


@dataclass
class Rigid:
    frames: list
    pose: torch.Tensor  # n x 6, rotation and translation of the subject against the camera
    shared: torch.Tensor  # log focal length, log depth offset
    gain: float  # single-frame gauge = gain * solved depth + low
    low: float
    doubt: torch.Tensor  # n, relative standard error of the translation
    residual: float  # pixels
    match: float  # correlation of the solved depth with the single-frame relief


def _points(distance, most=3000):
    y, x = (distance > 3).nonzero(as_tuple=True)
    step = max(1, int((len(y) / most) ** 0.5))
    keep = (y % step == step // 2) & (x % step == step // 2)
    return y[keep], x[keep]


def _camera(model, shared, dep, aim, trust, start, noise):
    """Pose of one other frame for points of known depth, from their flow."""
    x, weight = start, trust / trust.sum() * len(dep)
    for t in range(14):
        y, jac, _, _, ok = model.project(x[None], shared, dep)
        e = (aim - y[0]).norm(dim=1)
        # A frame far away starts far off. Too narrow a view of the flow would lock on to a part of it.
        width = max(2 * noise, 12 * 0.6**t, 1.5 * float(e.median()) if t < 5 else 0.0)
        use, _ = _robust(e, weight, width, ok[0])
        k = torch.einsum("mai,m,maj->ij", jac[0], use, jac[0])
        x = x + torch.linalg.solve(k + torch.diag(1e-6 * k.diagonal() + 1e-9), torch.einsum("mai,m,ma->i", jac[0], use, aim - y[0]))
    return x, weight


def explained(relief, flows, weights, distance, centre, shared=None, *, noise=0.3, least=150):
    """Flow in pixels, one mean per frame, that a subject of this depth leaves unexplained however it moves as one piece.

    For frames that were not used to find the depth. shared is the lens and the depth offset, of the solution
    or the usual start. Without texture or trust a place does not count.
    """
    h, w = relief.shape
    row, col = _points(distance)
    p = torch.stack([col, row], 1).double() - torch.tensor([(w - 1) / 2, (h - 1) / 2], device=relief.device, dtype=torch.float64)
    q, out = relief[row, col].double(), {}
    model = _Model(p, q, 1.2 * max(h, w), 1.2 * max(h, w), 1.0)
    shared, last = model.first if shared is None else shared, {}
    for j in sorted(flows, key=lambda j: (abs(j - centre), j)):
        trust, aim = weights[j][row, col].double(), p + flows[j][row, col].double()
        if (trust > 0.05).sum() < least:
            continue
        side = j > centre
        last[side], _ = _camera(model, shared, q, aim, trust, last.get(side, torch.zeros(6, device=relief.device, dtype=torch.float64)), noise)
        e = (aim - model.project(last[side][None], shared, q)[0][0]).norm(dim=1).clamp(max=10)
        out[j] = float((trust * e).sum() / trust.sum())
    return out


def left_over(relief, flows, weights, distance, centre, *, noise=0.3, least=150):
    """Flow per pixel, h x w, that the subject leaves unexplained when it moves as one piece with this very depth.

    The fit is robust, so it follows the largest part that does so, and shows the others.
    """
    h, w = relief.shape
    middle = torch.tensor([(w - 1) / 2, (h - 1) / 2], device=relief.device, dtype=torch.float64)
    row, col = _points(distance)
    p, q = torch.stack([col, row], 1).double() - middle, relief[row, col].double()
    ys, xs = (distance > 0).nonzero(as_tuple=True)
    everywhere = torch.stack([xs, ys], 1).double() - middle
    few, model = (_Model(a, b, 1.2 * max(h, w), 1.2 * max(h, w), 1.0) for a, b in ((p, q), (everywhere, relief[ys, xs].double())))
    last, total, amount = {}, 0.0, 0.0
    for j in sorted(flows, key=lambda j: (abs(j - centre), j)):
        trust = weights[j][row, col].double()
        if (trust > 0.05).sum() < least:
            continue
        start = last.get(j > centre, torch.zeros(6, device=relief.device, dtype=torch.float64))
        last[j > centre], _ = _camera(few, few.first, q, p + flows[j][row, col].double(), trust, start, noise)
        e = (everywhere + flows[j][ys, xs].double() - model.project(last[j > centre][None], model.first, model.q)[0][0]).norm(dim=1)
        total, amount = total + weights[j][ys, xs] * e, amount + weights[j][ys, xs]
    out = torch.zeros(h, w, device=relief.device)
    if last:
        out[ys, xs] = (total / amount.clamp_min(1e-3)).float()
    return out


def solve(relief, flows, weights, distance, centre, *, focal=None, spread=0.15, noise=0.3, least=150):
    """Motion of the subject. relief is its single-frame depth, h x w, about 1. flows and weights map frame numbers
    to the flow from this frame, h x w x 2, and its trust. Returns None without enough of the subject in two frames."""
    h, w = relief.shape
    row, col = _points(distance)
    if len(row) < least:
        return None
    like = dict(device=relief.device, dtype=torch.float64)
    p = torch.stack([col, row], 1).double() - torch.tensor([(w - 1) / 2, (h - 1) / 2], **like)
    q = relief[row, col].double()
    model, alone = _Model(p, q, focal, float(focal or 1.2 * max(h, w)), spread), {}
    for j in sorted(flows, key=lambda j: (abs(j - centre), j)):
        near = [i for i in alone if (i - centre) * (j - centre) > 0]
        x = alone[max(near, key=lambda i: abs(i - centre))][0] if near else torch.zeros(6, **like)
        aim, trust = p + flows[j][row, col].double(), weights[j][row, col].double()
        if (trust > 0.05).sum() < least:
            continue
        x, weight = _camera(model, model.first, q, aim, trust, x, noise)
        if torch.isfinite(x).all():
            alone[j] = x, aim, weight, trust
    if len(alone) < 2:
        return None
    names = list(alone)
    x, target, base, trust = (torch.stack(v) for v in zip(*alone.values()))

    def by_flow(width):
        def measure(state):
            y, jp, js, jd, ok = model.project(*state)
            use, cost = _robust((target - y).norm(dim=2), base, width, ok)
            return [(target - y, jp, js, jd, use / noise**2)], cost / noise**2
        return measure

    state = (x, model.first, q.clone())
    for width in (4.0, 2.0, 1.0, 0.5):
        state, _, s = model.descend(state, by_flow(width), 10)
    x, shared, dep = state
    y, _, _, _, ok = model.project(*state)
    sure = (trust > 0.3) & ok
    n, i = len(names), torch.arange(len(names), device=relief.device)
    cov = torch.linalg.pinv(s, hermitian=True)[: 6 * n, : 6 * n].reshape(n, 6, n, 6)[i, :, i][:, 3:, 3:]
    size = x[:, 3:].norm(dim=1).clamp_min(1e-12)
    doubt = torch.einsum("ni,nij,nj->n", x[:, 3:], cov, x[:, 3:]).clamp_min(0).sqrt() / size**2
    a, b = dep - dep.mean(), q - q.mean()
    gain = float((a @ b) / (a @ a).clamp_min(1e-12))
    return Rigid(names, x, shared, gain, float(q.mean() - gain * dep.mean()), doubt, float((target - y).norm(dim=2)[sure].median()) if sure.any() else float("inf"),
                 float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-12)))


def depth(rigid, flows, weights, start, distance, *, noise=0.5, width=1.5, spread=0.15, rounds=6):
    """Depth of every pixel of the subject in the solver's own gauge, its standard error, and the flow left over.

    start is the depth to begin from in the same gauge. spread is how far it may be off.
    """
    h, w = start.shape
    row, col = (distance > 0).nonzero(as_tuple=True)
    p = torch.stack([col, row], 1).double() - torch.tensor([(w - 1) / 2, (h - 1) / 2], device=start.device, dtype=torch.float64)
    q = start[row, col].double()
    f, _ = rigid.shared.exp()
    model = _Model(p, q, float(f), float(f), spread)
    aim = torch.stack([p + flows[j][row, col].double() for j in rigid.frames])
    trust = torch.stack([weights[j][row, col].double() for j in rigid.frames])
    dep = q.clone()
    for _ in range(rounds):
        y, _, _, jd, ok = model.project(rigid.pose, rigid.shared, dep)
        e = aim - y
        use = trust * ok / (1 + (e.norm(dim=2) / width) ** 2) ** 2 / noise**2
        info = (use[..., None] * jd.square()).sum((0, 2))
        dep = dep + ((use[..., None] * jd * e).sum((0, 2)) + (q - dep) / spread**2) / (info + spread**-2)
    y, _, _, jd, ok = model.project(rigid.pose, rigid.shared, dep)
    e = (aim - y).norm(dim=2)
    out = torch.zeros(3, h, w, device=start.device)
    out[0] = start
    left = (trust * e).sum(0) / trust.sum(0).clamp_min(1e-3)
    out[:, row, col] = torch.stack([dep, info.clamp_min(1e-9).rsqrt(), left]).float()
    return out


def scaled(rigid, found, zone, ratio):
    """Depth of the subject in the gauge of the lens, mean 1 over zone, scenery 0.

    found is the first map of depth(). ratio is the inverse depth of the scenery over that of the subject.
    """
    mean = found[zone].mean()
    return 1 + (found - mean) / ((mean + float(rigid.shared[1].exp())) * (1 - ratio))


def adopted(plane, single, motion, doubt, match, *, share=0.7, least=0.5, most=2.0, trust=0.12, alike=0.3):
    """Whether relief from motion is better founded than what was there.

    plane, single and motion are the pixels that a flat subject, the single-frame relief and the
    new one leave unexplained on frames that took no part. If a flat subject misses them by less
    than half a pixel there was nothing to see, only the shake of a hand.
    """
    return plane >= least and motion <= share * min(plane, single) and motion <= most and doubt <= trust and match >= alike
