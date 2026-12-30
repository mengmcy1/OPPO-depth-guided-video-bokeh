"""One camera path for the whole clip, from optical flow and the predicted depth.

ff_parallax.solve_view fits each frame on its own with a free plane motion. Eleven free
numbers per frame can explain part of the parallax as a bend of the plane, most of all
when the subject fills the picture. Here every frame is the same camera, turned and
moved: six numbers per frame, with focal length, depth offset and the depth of every
point shared by all frames. Wide baselines then fix what the narrow ones leave open.

Parallax and depth trade off against each other. The mean depth of the subject and the
median of the scenery are therefore set back to the predicted ones at the end, and the
camera path takes up the change.

Flow is only a start. Next to a large subject it drags weakly textured scenery along by
several pixels, and the usual check of forward against backward flow does not notice.
With the pictures at hand the same unknowns are therefore solved again on the colours
themselves, from coarse to fine. A place without texture then has no say.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .ff_parallax import fit, offset, rectify


@dataclass
class Path:
    frames: list  # frame numbers, in the order of the tensors below
    plane: torch.Tensor  # n x 3 x 3, moves the plane d=0 from this frame into each other one
    direction: torch.Tensor  # n x 3, added per unit of d
    doubt: torch.Tensor  # n, relative standard error of the parallax
    residual: float  # pixels
    focal: float
    correction: torch.Tensor  # depth change of every sampled point
    index: tuple  # rows and columns of the sampled points
    match: float  # colour mismatch in units of the noise, squared
    rivals: list = None  # the same from other starts and other evidence


def turn(w):
    """Rotation matrices of n x 3 rotation vectors."""
    return torch.linalg.matrix_exp(cross(w))


def cross(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack([z, -v[..., 2], v[..., 1], v[..., 2], z, -v[..., 0], -v[..., 1], v[..., 0], z], -1).view(*v.shape[:-1], 3, 3)


def sample_points(subject, usable, *, most=3000):
    """Up to `most` grid points on the subject and on the scenery each. A small subject is sampled densely."""
    out = []
    for side in (subject & usable, ~subject & usable):
        y, x = side.nonzero(as_tuple=True)
        step = max(1, int((len(y) / most) ** 0.5))
        keep = (y % step == step // 2) & (x % step == step // 2) if step > 1 else torch.ones_like(y, dtype=torch.bool)
        out.append((y[keep], x[keep]))
    return tuple(torch.cat(v) for v in zip(*out)), len(out[0][0])


class _Model:
    """Unknowns: pose of every frame (turn, move), log focal length and log depth offset, depth of every point."""

    def __init__(self, p, q, focal, guess, depth_error):
        self.p, self.q, self.depth_error = p, q, depth_error
        like = dict(device=p.device, dtype=p.dtype)
        self.first = torch.tensor([guess, 0.8], **like).log()
        self.prior = torch.tensor([0.02 if focal else 0.3, 1.0], **like)

    def project(self, pose, shared, dep):
        """Positions n x m x 2 with their derivatives by pose, by the shared numbers and by depth, and what is in front."""
        f, a = shared.exp()
        p, eye = self.p, torch.eye(2, device=self.p.device, dtype=self.p.dtype)
        r = turn(pose[:, :3])
        rx = torch.einsum("nij,mj->nmi", r, torch.cat([p / f, torch.ones_like(p[:, :1])], 1))
        far = (dep + a)[None, :, None]
        u = rx + pose[:, None, 3:] * far
        z = u[..., 2:].clamp_min(1e-3)
        y = f * u[..., :2] / z
        g = torch.cat([eye.expand(*u.shape[:2], 2, 2), (-u[..., :2] / z)[..., None]], -1) * (f / z)[..., None]
        by_d = torch.einsum("nmij,nj->nmi", g, pose[:, 3:])
        by_f = y + torch.einsum("nmij,njk,mk->nmi", g, r, torch.cat([-p / f, torch.zeros_like(p[:, :1])], 1))
        return y, torch.cat([-g @ cross(rx), g * far[..., None]], -1), torch.stack([by_f, by_d * a], -1), by_d, u[..., 2] > 1e-2

    def known(self, shared, dep):
        """Cost of leaving the prior, and the pull back. The predicted depth may be far off in places."""
        off, miss, wide = (self.first - shared) / self.prior, self.q - dep, 3 * self.depth_error
        cost = off.square().sum() + (miss.square() / (1 + (miss / wide) ** 2)).sum() / self.depth_error**2
        return float(cost), off / self.prior, miss, self.depth_error**-2 / (1 + (miss / wide) ** 2) ** 2

    def step(self, terms, shared, dep, damping):
        n, m = terms[0][1].shape[:2]
        size = 6 * n + 2
        full, side = torch.zeros(size, size, device=dep.device, dtype=dep.dtype), torch.zeros(size, device=dep.device, dtype=dep.dtype)
        _, back, miss, own = self.known(shared, dep)
        pull, link = miss * own, torch.zeros(m, size, device=dep.device, dtype=dep.dtype)
        for e, jp, js, jd, use in terms:
            for i in range(n):
                a = slice(6 * i, 6 * i + 6)
                full[a, a] += torch.einsum("mai,m,maj->ij", jp[i], use[i], jp[i])
                full[a, 6 * n :] += torch.einsum("mai,m,maj->ij", jp[i], use[i], js[i])
            full[6 * n :, 6 * n :] += torch.einsum("nmai,nm,nmaj->ij", js, use, js)
            side[: 6 * n] += torch.einsum("nmai,nm,nma->ni", jp, use, e).flatten()
            side[6 * n :] += torch.einsum("nmai,nm,nma->i", js, use, e)
            link += torch.cat([torch.einsum("nmai,nm,nma->mni", jp, use, jd).reshape(m, 6 * n), torch.einsum("nmai,nm,nma->mi", js, use, jd)], 1)
            own = own + torch.einsum("nma,nm,nma->m", jd, use, jd)
            pull = pull + torch.einsum("nma,nm,nma->m", jd, use, e)
        full[6 * n :, : 6 * n] = full[: 6 * n, 6 * n :].T
        full[6 * n :, 6 * n :] += torch.diag(self.prior**-2)
        side[6 * n :] += back
        # Points are eliminated one by one, which leaves a small system.
        s = full - link.T @ (link / own[:, None])
        move = torch.linalg.solve(s + torch.diag(damping * full.diagonal() + 1e-9), side - link.T @ (pull / own))
        return move[: 6 * n].view(n, 6), move[6 * n :].clamp(-0.3, 0.3), ((pull - link @ move) / own).clamp(-0.5, 0.5), s

    def descend(self, state, measure, steps):
        """Damped steps that are kept only when the cost falls. measure returns terms and their cost."""
        terms, cost = measure(state)
        cost, damping, s = cost + self.known(*state[1:])[0], 1e-4, None
        for _ in range(steps):
            a, b, c, s = self.step(terms, *state[1:], damping)
            new = (state[0] + a, state[1] + b, state[2] + c)
            new_terms, new_cost = measure(new)
            new_cost += self.known(*new[1:])[0]
            if new_cost < cost:
                done = cost - new_cost < 1e-5 * cost
                state, terms, cost, damping = new, new_terms, new_cost, max(damping / 5, 1e-7)
                if done:
                    break
            elif damping > 1e3:
                break
            else:
                damping *= 8
        return state, cost, self.step(terms, *state[1:], 0.0)[3]


def _robust(e, weight, width, ok):
    """Weights and cost of residual lengths, flat beyond a few widths. What left the picture costs as much as a miss."""
    r = (e / (2 * width)) ** 2
    return weight * ok / (1 + r) ** 2, float((weight * torch.where(ok, e.square() / (1 + r), torch.full_like(e, 4 * width**2))).sum())


def solve_path(d, flows, weights, distance, *, centre_frame, focal=None, depth_error=0.15, least=(40, 200), noise=0.3,
               picture=None, pictures=None, levels=(8, 4, 2), grain=0.012):
    """flows and weights map a frame number to its flow from this frame (h x w x 2) and how far it is trusted.
    distance is positive on the subject, in pixels from its outline.

    Frames are entered outwards from this one, each starting at its neighbour, and solved
    together afterwards. picture (3 x h x w) and pictures (by frame number) switch on the
    solution on colours, at the given pooling levels. grain is their noise. It starts once
    from coarse pictures and once from the flow, as a thin subject is gone in the coarse
    ones, and ends once with and once without the flow. The better match of the full
    pictures is kept, among those that use the flow. All four rest on different evidence,
    so rivals tells how far the result can be trusted (disagreement).
    Returns None when too few frames see both surfaces.
    """
    h, w = d.shape
    # Of a rod or a wire little is left three pixels inside. There the rim has to help, on colours only.
    thin = (distance > 3).sum() < 0.5 * (distance > 0).sum()
    (row, col), count = sample_points(distance > 0, (distance > (1 if thin else 3)) | (distance < -3))
    if count < least[0] or len(row) - count < least[1]:
        return None
    like = dict(device=d.device, dtype=torch.float64)
    c = torch.tensor([(w - 1) / 2, (h - 1) / 2], **like)
    p, q, m = torch.stack([col, row], 1).double() - c, d[row, col].double(), len(row)
    front, apart = torch.arange(m, device=d.device) < count, distance[row, col].abs()
    model = _Model(p, q, focal, float(focal or 1.2 * w), depth_error)
    # Both surfaces count the same. Flat scenery alone does not tell how large the parallax is.
    even = lambda v: v * torch.where(front, 0.5 / v[front].sum().clamp_min(1e-9), 0.5 / v[~front].sum().clamp_min(1e-9)) * m
    enough = lambda v, least=least: (v & front).sum() >= least[0] and (v & ~front).sum() >= least[1]
    alone = {}
    for j in sorted(flows, key=lambda j: (abs(j - centre_frame), j)):
        near = [i for i in alone if (i - centre_frame) * (j - centre_frame) > 0]
        x = alone[max(near, key=lambda i: abs(i - centre_frame))][0] if near else torch.zeros(6, **like)
        aim, trust = p + flows[j][row, col].double(), weights[j][row, col].double()
        if not enough(trust > 0.05):
            continue
        weight = even(trust)
        for t in range(14):
            y, jac, _, _, ok = model.project(x[None], model.first, q)
            use, _ = _robust((aim - y[0]).norm(dim=1), weight, max(2 * noise, 12 * 0.6**t), ok[0])
            k = torch.einsum("mai,m,maj->ij", jac[0], use, jac[0])
            x = x + torch.linalg.solve(k + torch.diag(1e-6 * k.diagonal() + 1e-9), torch.einsum("mai,m,ma->i", jac[0], use, aim - y[0]))
        if torch.isfinite(x).all() and enough(((aim - model.project(x[None], model.first, q)[0][0]).norm(dim=1) < 3) & (trust > 0.05)):
            alone[j] = x, aim, weight, trust
    if len(alone) < 2:
        return None
    names, n = list(alone), len(alone)
    x, target, base, trust = (torch.stack(v) for v in zip(*alone.values()))

    def finish(state, s, match):
        x, shared, dep = state
        y, _, _, _, ok = model.project(*state)
        e, sure = (target - y).norm(dim=2), (trust > 0.3) & ok
        # Set the depth gauge back to the prediction. The path scales the other way.
        gain = (q[front].mean() - q[~front].median()) / (dep[front].mean() - dep[~front].median())
        low = q[~front].median() - gain * dep[~front].median()
        move, (f, offset) = x[:, 3:] / gain, shared.exp()
        offset = offset * gain - low
        lens = torch.tensor([[1, 0, c[0]], [0, 1, c[1]], [0, 0, 1]], **like) @ torch.diag(torch.stack([f, f, torch.ones_like(f)]))
        plane = lens @ (turn(x[:, :3]) + move[:, :, None] * offset * torch.tensor([0, 0, 1.0], **like)) @ torch.linalg.inv(lens)
        direction = move @ lens.T
        i = torch.arange(n, device=d.device)
        cov = torch.linalg.pinv(s, hermitian=True)[: 6 * n, : 6 * n].reshape(n, 6, n, 6)[i, :, i][:, 3:, 3:]
        size = x[:, 3:].norm(dim=1).clamp_min(1e-12)
        doubt = torch.einsum("ni,nij,nj->n", x[:, 3:], cov, x[:, 3:]).clamp_min(0).sqrt() / size**2
        return Path(names, plane / plane[:, 2:, 2:], direction / plane[:, 2, 2][:, None], doubt, float(e[sure].median()) if sure.any() else float("inf"),
                    float(f), gain * dep + low - q, (row, col), match)

    def by_flow(width):
        def measure(state):
            y, jp, js, jd, ok = model.project(*state)
            use, cost = _robust((target - y).norm(dim=2), base, width, ok)
            return [(target - y, jp, js, jd, use / noise**2)], cost / noise**2
        return measure

    state = (x, model.first, q.clone())
    for width in (2.0, 1.0, 0.5, noise):
        state, _, s = model.descend(state, by_flow(width), 8)
    match = float("nan")
    if pictures is not None:
        flat, edge = even(torch.ones(m, **like)).expand(n, m), lambda size: size / 2 + (0.5 if thin else 2)

        def level(size):
            pool = lambda v: F.avg_pool2d(v[None].double(), size, 1, size // 2, count_include_pad=False)[0, :, :h, :w] if size > 1 else v.double()
            there = torch.stack([pool(pictures[j]) for j in names])
            slope = torch.stack([F.pad(there[..., 2:] - there[..., :-2], (1, 1)), F.pad(there[..., 2:, :] - there[..., :-2, :], (0, 0, 1, 1))], 2) / 2
            return pool(picture)[:, row, col].T, torch.cat([there, slope.flatten(1, 2)], 1)

        def by_colour(size, extra=None, width=3 * grain):
            here, stack = level(size)
            pure = flat * (apart >= edge(size))  # near the outline a coarse pixel holds both surfaces

            def measure(state):
                y, jp, js, jd, ok = model.project(*state)
                at = y + c
                got = F.grid_sample(stack, ((at + 0.5) * at.new_tensor([2 / w, 2 / h]) - 1)[:, :, None], align_corners=False)[..., 0].transpose(1, 2)
                e, g = here - got[..., :3], got[..., 3:].reshape(n, m, 3, 2)
                use, cost = _robust(e.norm(dim=2), pure, width, ok & ((at > 1) & (at < at.new_tensor([w - 2, h - 2]))).all(2))
                terms = [(e, g @ jp, g @ js, torch.einsum("nmab,nmb->nma", g, jd), use / grain**2)]
                if extra:
                    more, value = extra(state)
                    return terms + more, cost / grain**2 + value
                return terms, cost / grain**2
            return measure

        found, judge = [], by_colour(1)
        for plan in (levels, ()):
            now = state
            for size in plan:
                if enough(apart >= edge(size), (least[0], least[0])):
                    now, _, _ = model.descend(now, by_colour(size), 12)
            for extra in (by_flow(0.5), None):
                end, _, last = model.descend(now, by_colour(1, extra), 14)
                if torch.isfinite(end[0]).all():
                    found.append((judge(end)[1] / (n * m), end, last, (len(plan), extra is not None)))
        if found:
            best = min([v for v in found if v[3][1]] or found, key=lambda v: v[0])
            path = finish(best[1], best[2], best[0])
            path.rivals = [finish(v[1], v[2], v[0]) for v in found if v is not best]
            return path
    return finish(state, s, match)


def disagreement(path, frames, positions):
    """Largest relative difference of the parallax between the path and its rivals, over the given frames.

    positions turns a plane and a direction into the pupil position of the frame.
    """
    if not path.rivals or not frames:
        return float("inf")
    at = lambda v: torch.stack([torch.as_tensor(positions(v.plane[v.frames.index(j)].cpu().numpy(), v.direction[v.frames.index(j)].cpu().numpy())) for j in frames])
    here = at(path)
    size = here.square().sum(1).clamp_min(1e-12)
    return max(float(((at(v) - here).norm(dim=1) / size.sqrt()).median()) for v in path.rivals)


def close_frames(path, centre, span, *, least=0.15, most=1.2, count=10):
    """Frames whose view lies about inside the lens, as (frame, plane, pupil position), nearest first."""
    found = []
    for a, j in enumerate(path.frames):
        plane, direction = path.plane[a].cpu().numpy(), path.direction[a].cpu().numpy()
        found.append((j, plane, offset(plane, direction, centre)))
    size = lambda v: float(np.linalg.norm(v[2]))
    found = sorted((v for v in found if least * span < size(v) < most * span), key=size)
    if len(found) <= count:
        return found
    return [found[i] for i in np.linspace(0, len(found) - 1, count).round().astype(int)]


def lens_frames(scene, distance, frame, pictures, flows, weights, span):
    """Frames that stand inside the lens around this one, as (frame, plane, pupil position), and the doubt about them.

    pictures, flows and weights are dictionaries by frame number, pictures also holds this frame.
    """
    d = torch.where(scene.alpha > 0.5, scene.d[:, :1], scene.d[:, 1:])[0, 0]
    others = {j: v for j, v in pictures.items() if j != frame}
    with torch.no_grad():
        path = solve_path(d, flows, weights, distance, centre_frame=frame, picture=pictures[frame], pictures=others)
    if path is None:
        return [], None
    centre = (distance.abs() < 4).nonzero().double().mean(0).cpu().numpy()[::-1]
    used = close_frames(path, centre, span)
    return used, disagreement(path, [v[0] for v in used], lambda h, c: offset(h, c, centre))


def correct_frame(scene, distance, frame, pictures, flows, weights, span, *, trust=0.2, gate=0.05, least=4):
    """Correct the depth of a whole frame from the frames around it. Returns the scene and what decided.

    The subject has to stand still while the camera moves. The depths come back in "change"
    for carry even where accepted is False, so that a clip can decide as a whole.
    """
    used, doubt = lens_frames(scene, distance, frame, pictures, flows, weights, span)
    report = dict(doubt=doubt, frames=[v[0] for v in used], held_out=None, accepted=False)
    if doubt is None:
        return scene, report
    report["positions"] = [v[2].tolist() for v in used]
    if len(used) < least:
        return scene, report
    views = [(*rectify(pictures[j], plane), torch.as_tensor(p, device=distance.device, dtype=torch.float32)) for j, plane, p in used]
    fixed, before, after = fit(scene, views, distance[None, None], ("front", "back"), whole=True)
    report |= dict(held_out=[before, after], change=fixed.d - scene.d, accepted=doubt <= trust and after <= (1 - gate) * before)
    return fixed, report


def _warp_depth_change(change, flow):
    h, w = change.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=flow.device), torch.arange(w, device=flow.device), indexing="ij")
    grid = (torch.stack([x, y], -1) + flow + 0.5) * flow.new_tensor([2 / w, 2 / h]) - 1
    return F.grid_sample(change, grid[None].to(change), align_corners=False, padding_mode="border")


def refine_clip(scenes, rgb, masks, span, raft, *, stride=4, trust=0.2, least=4, min_keyframes=2, use_held=False, gate=0.05):
    """Unified static-scene cross-frame geometric refinement for official video inference.

    Solves aperture-band keyframes every `stride` frames with depth-only optimization ("front", "back", whole=True)
    gated by geometric multi-solution credibility (`doubt <= trust`; optionally also held-out `after <= (1-gate)*before`).
    Accepted keyframes propagate depth corrections smoothly to intermediate frames via bidirectional optical-flow carry,
    guaranteeing zero per-frame gate switching. Rejected clips return the untouched input scenes.
    """
    import cv2
    from dataclasses import replace as dc_replace
    from .ff_alpha import distance as signed_distance
    from .ff_background_store import agreement, pixels
    from .ff_query_flow import raw_flow

    n = len(scenes)
    h, w = scenes[0].d.shape[-2:]
    rgb_work = (
        rgb
        if rgb.shape[1] == h and rgb.shape[2] == w
        else np.stack([cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) for im in rgb])
    )
    keyframes = sorted(set(range(0, n, stride)) | {n - 1})
    cuda_im = lambda v: torch.as_tensor(v.copy(), device="cuda").permute(2, 0, 1).float() / 255
    pictures = {j: cuda_im(rgb_work[j]) for j in range(n)}
    uv = pixels(h, w, "cuda")
    dists = {
        j: torch.as_tensor(
            signed_distance(cv2.resize(masks[j].astype("u1"), (w, h), interpolation=cv2.INTER_NEAREST_EXACT) > 0),
            device="cuda",
        ).float()
        for j in range(n)
    }

    kf_logs, kf_changes, kf_fixed = [], {}, {}
    torch.cuda.empty_cache()
    for k in keyframes:
        others = [i for i in range(n) if i != k]
        with torch.no_grad():
            flows_raw = raw_flow(*raft, rgb_work[k], rgb_work[others], pairs=2)
            f_map, w_map = {}, {}
            for i, (fwd, bwd) in zip(others, flows_raw):
                fd, bd = fwd.double(), bwd.double()
                f_map[i] = fd
                w_map[i] = agreement(pictures[k], pictures[i], fd, bd, uv)
            used, doubt = lens_frames(scenes[k], dists[k], k, pictures, f_map, w_map, span)
            del flows_raw, f_map, w_map
        doubt_val = float(doubt) if doubt is not None and np.isfinite(doubt) else None
        ok_geo = doubt_val is not None and doubt_val <= trust and len(used) >= least
        held_pair, ok_held = None, True
        if ok_geo:
            with torch.inference_mode(False), torch.enable_grad():
                views = [
                    (*(v.clone() for v in rectify(pictures[i].clone(), plane)), torch.as_tensor(p, device="cuda", dtype=torch.float32))
                    for i, plane, p in used
                ]
                sc_det = dc_replace(
                    scenes[k],
                    **{f: getattr(scenes[k], f).detach().clone().float() for f in ("fg", "bg", "alpha", "d", "gs")},
                )
                d_k = dists[k].clone()[None, None]
                fixed, before, after = fit(sc_det, views, d_k, ("front", "back"), whole=True)
            held_pair = [round(float(before), 5), round(float(after), 5)]
            ok_held = (not use_held) or (after <= (1.0 - gate) * before)
            if ok_held:
                kf_fixed[k] = dc_replace(scenes[k], d=fixed.d.detach().to(scenes[k].d))
                kf_changes[k] = (fixed.d - sc_det.d).detach().cpu()
            del views, sc_det, d_k, fixed
            torch.cuda.empty_cache()
        kf_logs.append(
            dict(
                frame=int(k),
                neighbours=len(used),
                doubt=round(doubt_val, 4) if doubt_val is not None else None,
                held_out=held_pair,
                accepted=bool(ok_geo and ok_held),
            )
        )

    accepted_kfs = sorted(kf_changes)
    need = min(min_keyframes, len(keyframes))
    used_clip = len(accepted_kfs) >= need
    summary = dict(
        used=bool(used_clip),
        stride=int(stride),
        trust=float(trust),
        use_held=bool(use_held),
        accepted_keyframes=accepted_kfs,
        total_keyframes=len(keyframes),
        keyframes=kf_logs,
    )
    if not used_clip:
        return scenes, summary

    out = []
    with torch.no_grad():
        for j in range(n):
            if j in kf_fixed:
                out.append(kf_fixed[j])
                continue
            left = [k for k in accepted_kfs if k < j]
            right = [k for k in accepted_kfs if k > j]
            if left and right:
                kl, kr = left[-1], right[0]
                wl = (kr - j) / float(kr - kl)
                chosen = [(wl, kl), (1.0 - wl, kr)]
            elif left:
                chosen = [(1.0, left[-1])]
            else:
                chosen = [(1.0, right[0])]
            targets = [k for _, k in chosen]
            flows_to = raw_flow(*raft, rgb_work[j], rgb_work[targets], pairs=len(targets))
            moved = sum(
                wt * _warp_depth_change(kf_changes[k].cuda(), fl[0].float())
                for (wt, k), fl in zip(chosen, flows_to)
            )
            front = scenes[j].d[:, :1] + moved[:, :1].to(scenes[j].d)
            back = torch.minimum(
                scenes[j].d[:, 1:] + moved[:, 1:].to(scenes[j].d),
                torch.maximum(front - 0.02, scenes[j].d[:, 1:]),
            )
            out.append(dc_replace(scenes[j], d=torch.cat([front, back], 1)))
    return out, summary
