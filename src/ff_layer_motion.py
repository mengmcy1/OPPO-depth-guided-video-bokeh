"""Neighbouring frames for the update network, for a subject at rest and for one that moves by itself.

update_still takes one camera path for the whole picture (ff_joint_motion) and corrects depth
too. update_moving has one motion field for each layer, from optical flow.

A plane motion of the camera brings the scenery into register first. What flow still sees
moving is kept as a field per layer. At the outline flow is a mixture of both motions, so
the subject's field is read inside it only and continued outwards, the scenery's the other
way round. Places where flow does not return to where it came from carry no trust.
"""

from dataclasses import fields, replace

import numpy as np
import torch
from torch.nn import functional as F

from .ff_alpha import distance as signed_distance
from .ff_background_store import agreement, pixels
from .ff_joint_motion import lens_frames
from .ff_parallax import fit, left_out, verdict
from .ff_query_flow import raw_flow
from .ff_relief import _box, scale_cues
from .ff_shutter import feasible
from .ff_update import Views, aligned, feedback, listed, readable, slopes

SIZES = (3, 9, 27, 81)


def continued(field, weight, sizes=SIZES, enough=0.08):
    """Field where it was measured, else the mean of the closest measured places. Returns it with the trust left."""
    out, left = field * weight, 1 - weight
    trust = weight.clone()
    for i, k in enumerate(sizes):
        mass = _box(weight, k)
        use = left * (mass / enough).clamp(0, 1)
        out = out + use * _box(field * weight, k) / mass.clamp_min(1e-5)
        trust, left = trust + use * 0.85**i, left - use
    return out, trust


def plane_motion(uv, flow, weight, rounds=12):
    """Homography from this frame to another one, 3 x 3, that most of the weighted flow follows. None without enough of it."""
    h, w = weight.shape
    pick = lambda v: v[2::4, 2::4].reshape(-1, *v.shape[2:]).double()
    p, f, k = pick(uv), pick(flow), pick(weight)
    good = k > 0.2
    if good.sum() < 100:
        return None
    s, c = 2 / max(h, w), p.new_tensor([(w - 1) / 2, (h - 1) / 2])
    p, t, k = (p[good] - c) * s, (p[good] + f[good] - c) * s, k[good]
    x, zero = torch.cat([p, torch.ones_like(p[:, :1])], 1), torch.zeros(len(p), 3, device=p.device, dtype=p.dtype)
    use, m = k, torch.eye(3, device=p.device, dtype=p.dtype)
    for turn in range(rounds):
        scale = (p @ m[2, :2] + 1).clamp_min(0.2)
        root = (use.sqrt() / scale)[:, None]
        a = torch.cat([torch.cat([x, zero, -t[:, :1] * p], 1) * root, torch.cat([zero, x, -t[:, 1:] * p], 1) * root])
        b = torch.cat([t[:, 0], t[:, 1]]) * root[:, 0].repeat(2)
        rest = torch.eye(8, device=p.device, dtype=p.dtype)
        v = torch.linalg.solve(a.T @ a + 1e-6 * use.sum() * rest, a.T @ b)
        m = torch.cat([v, v.new_ones(1)]).view(3, 3)
        z = x @ m.T
        e = (z[:, :2] / z[:, 2:].clamp_min(0.2) - t).norm(dim=1) / s
        width = max(float(e.median()), 0.2, 6 * 0.6**turn)
        use = k / (1 + (e / (2 * width)) ** 2) ** 2
    to = torch.tensor([[s, 0, -c[0] * s], [0, s, -c[1] * s], [0, 0, 1]], device=p.device, dtype=p.dtype)
    m = torch.linalg.inv(to) @ m @ to
    return (m / m[2, 2]).cpu().numpy() if torch.isfinite(m).all() else None


def residual(uv, flow, plane):
    """What flow adds to the plane motion, on the grid of this frame, 1 x 2 x h x w."""
    p = torch.cat([uv.double() + flow.double(), torch.ones_like(uv[..., :1]).double()], -1) @ torch.as_tensor(np.linalg.inv(plane), device=uv.device, dtype=torch.float64).T
    return (p[..., :2] / p[..., 2:] - uv).float().permute(2, 0, 1)[None]


@torch.no_grad()
def layer_views(rgb, masks, distance, frame, others, raft, radius, *, margin=32, least=0.1, most=20.0, count=12):
    """Views around one frame. rgb is n x h x w x 3 in bytes, masks the tracked subject in every frame,
    distance positive on the subject in this frame (h x w tensor).

    Only frames whose subject moved between least and most lens radii against the scenery
    count: without that its rim stands before the same scenery and tells nothing. Half of
    them are the closest in time, where the subject still looks the same. The others are
    those with the widest motion, which show most of what it hides.
    Returns None with fewer than three of them, else the views and the frame numbers.
    """
    h, w = rgb.shape[1:3]
    uv, here = pixels(h, w, "cuda"), torch.as_tensor(rgb[frame].copy(), device="cuda").permute(2, 0, 1).float() / 255
    inside, outside = (distance > 3).float()[None, None], (distance < -4).float()[None, None]
    # Of a thin limb nothing is left three pixels inside.
    core = torch.where(_box(inside, 15) > 0.02, inside, (distance > 1).float()[None, None])
    found = []
    flows = raw_flow(*raft, rgb[frame], rgb[list(others)]) if len(others) else ()
    for k, (forward, backward) in zip(others, flows):
        there = torch.as_tensor(rgb[k].copy(), device="cuda").permute(2, 0, 1).float() / 255
        weight = agreement(here, there, forward.double(), backward.double(), uv).float()[None, None]
        plane = plane_motion(uv, forward, (weight * outside)[0, 0])
        if plane is None:
            continue
        move = residual(uv, forward, plane)
        own, sure = continued(move, weight * core)
        # Next to a large subject flow drags plain scenery along, and the way back agrees. Its motion then resembles the subject's.
        follows = (move * own).sum(1, keepdim=True) / own.square().sum(1, keepdim=True).clamp_min(1.0)
        rear, rest = continued(move, weight * outside * (1 - (follows - 0.25) / 0.25).clamp(0, 1))
        rim = ((distance.abs() < 6)[None, None] & (sure > 0.3)).float()
        if rim.sum() < 50:
            continue
        apart = float((((own - rear).square().sum(1, keepdim=True).sqrt() * rim).sum() / rim.sum()))
        if least * radius < apart < most * radius:
            found.append((apart, k, there, plane, own, sure, rear, rest))
    if len(found) < 3:
        return None
    if len(found) > count:
        found.sort(key=lambda v: abs(v[1] - frame))
        found = found[: count // 2] + sorted(found[count // 2 :], key=lambda v: -v[0])[: count - count // 2]
    found.sort(key=lambda v: v[0])
    _, names, pictures, planes, own, sure, rear, rest = zip(*found)
    zero = torch.zeros(len(found), 2, 1, 1, device="cuda")
    rims = torch.stack([torch.as_tensor(((signed_distance(np.asarray(masks[k], bool)) + 5) / 3).clip(0, 1), device="cuda").float() for k in names])[:, None]
    return Views(*aligned(torch.stack(pictures), np.stack(planes), margin), zero, margin, zero, torch.cat(own), torch.cat(rear), torch.cat(sure), torch.cat(rest), aligned(rims, np.stack(planes), margin)[0]), list(names)


def rim_mismatch(scene, rgb, views, distance, reach=12.0):
    """How far the layers miss the neighbours along the outline, from both sides, in display units."""
    near = (distance.abs() < reach).float()
    f = feedback(scene, rgb, views, slopes(views.pictures), distance).features
    # Mean absolute mismatch of the subject and of the scenery that the neighbours see past it.
    return float(((f[:, 3:4] + f[:, 17:18]) * near).sum() / near.sum().clamp_min(1) / 8)


STEPS = (1, 2, 3, 4, 6, 8, 10, 12)


def around(frame, count, steps=STEPS):
    return [k for s in steps for k in (frame - s, frame + s) if 0 <= k < count]


def update_still(net, scene, rgb, frame, signed, distance, raft, radius, *, polish=20, least=4, margin=24):
    """Depth, opacity and hidden scenery of one frame, for a subject at rest under a moving camera.

    Returns the scene and what a clip needs to decide whether that is the case (at_rest):
    how far four solutions of the camera path disagree, and the mismatch of the frames left
    out before and after. polish steps of the optimisation follow the network.
    """
    names = around(frame, len(rgb))
    cuda = lambda v: torch.as_tensor(v.copy(), device="cuda").permute(2, 0, 1).float() / 255
    with torch.no_grad():
        pictures = {k: cuda(rgb[k]) for k in (frame, *names)}
        uv, flows, weights = pixels(*rgb.shape[1:3], "cuda"), {}, {}
        for k, (forward, backward) in zip(names, raw_flow(*raft, rgb[frame], rgb[names]).double()):
            flows[k], weights[k] = forward, agreement(pictures[frame], pictures[k], forward, backward, uv)
        signed, distance = signed.float(), distance.float()
        plain = replace(scene, far=None, blocker=None, hidden=None)
        used, doubt = lens_frames(plain, distance[0, 0], frame, pictures, flows, weights, radius)
        row = dict(neighbours=len(used), doubt=doubt if doubt is not None and np.isfinite(doubt) else None)
        if len(used) < least:
            return scene, row
        place = torch.as_tensor(np.stack([v[2] for v in used]), device="cuda", dtype=torch.float32)[:, :, None, None]
        views = Views(*aligned(torch.stack([pictures[k] for k, _, _ in used]), np.stack([v[1] for v in used]), margin), place, margin)
        seen = listed(views)
        before = left_out(plain, seen, distance, True)
        new = net(plain, pictures[frame][None], signed, distance, scale_cues(signed, distance, radius), readable(views), radius)[-1]
    if polish:
        new = fit(replace(new, **{k: getattr(new, k).detach().clone() for k in ("fg", "bg", "alpha", "d", "gs")}), seen, distance, ("front", "back"), whole=True, steps=polish)[0]
    row["held_out"] = verdict(before, left_out(new, seen, distance, True))
    return replace(scene, fg=new.fg.detach(), bg=new.bg.detach(), alpha=new.alpha.detach(), d=new.d.detach()), row


def at_rest(rows, *, trust=0.2, gate=0.05, share=0.5):
    """Whether the subject of a clip stands still, from the rows of update_still."""
    solved = [r for r in rows if "held_out" in r]
    if len(solved) < max(1, share * len(rows)):
        return False
    better = [r["held_out"][1] <= (1 - gate) * r["held_out"][0] for r in solved]
    doubts = [np.inf if r["doubt"] is None else r["doubt"] for r in solved]
    return float(np.median(doubts)) <= trust and float(np.mean(better)) >= share


@torch.inference_mode()
def update_moving(net, scene, rgb, masks, frame, signed, distance, raft, radius, *, steps=STEPS):
    """Opacity and the scenery behind one frame of a clip whose subject moves. Returns the scene and what decided.

    signed and distance are 1 x 1 x h x w, rgb is the whole clip. Motion says nothing about
    the depth of such a subject, so both depths stay as they were predicted.
    """
    found = layer_views(rgb, masks, distance[0, 0].float(), frame, around(frame, len(rgb), steps), raft, radius)
    if found is None:
        return scene, dict(neighbours=0)
    views, names = found
    shown = torch.as_tensor(rgb[frame].copy(), device="cuda").permute(2, 0, 1)[None].float() / 255
    signed, distance = signed.float(), distance.float()
    plain = replace(scene, far=None, blocker=None, hidden=None, d=torch.cat([torch.ones_like(scene.alpha), scene.d[:, 1:]], 1))
    net.seen_only = net.neighbours
    new = net(plain, shown, signed, distance, scale_cues(signed, distance, radius), readable(views), radius)[-1]
    net.seen_only = False
    alpha, bg, fg = new.alpha, new.bg, new.fg
    kept = [i for i in range(len(names)) if i % 4 == 1]
    test = Views(**{f.name: v[kept] if torch.is_tensor(v := getattr(views, f.name)) else v for f in fields(views)})
    row = dict(neighbours=len(names), held_out=[rim_mismatch(s, shown, test, distance) for s in (plain, replace(plain, alpha=alpha, bg=bg, fg=fg))])
    if scene.blocker is not None:
        # What a nearer object covers was not part of the training scenes.
        clear = 1 - F.max_pool2d(scene.blocker[0][None, 3:4], 15, 1, 7).clamp(0, 1)
        raw = scene.fg + (1 - scene.alpha) * scene.bg
        alpha = torch.lerp(scene.alpha, alpha, clear)
        bg, fg = feasible(raw, torch.lerp(scene.bg, bg, clear), alpha)
    return replace(scene, alpha=alpha, bg=bg, fg=fg), row
