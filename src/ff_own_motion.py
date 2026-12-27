"""Relief from the subject's own motion for a whole clip.

ff_rigid finds the relief of one frame. It takes seconds, and each frame has an opinion of its
own. So it is asked for a few key frames only. Those that pass on frames kept aside carry their
relief to the frames between them along optical flow, and two neighbouring key frames are
blended, which also keeps blur inside the subject from flickering. A clip where most key
frames fail keeps the relief it had.

Every place gets a weight. It is small where the flow says little about depth, and where the
subject does not move as one piece, a turning wheel or a leg. There the earlier relief stays.
"""

import cv2
import numpy as np
import torch

from .ff_alpha import distance as signed_distance
from .ff_background_store import agreement, pixels, sample
from .ff_layer_motion import around, continued, plane_motion, residual
from .ff_query_flow import raw_flow
from .ff_relief import LIMIT, _box
from .ff_rigid import adopted, depth, explained, left_over, scaled, solve


def ratios(inverse, masks, reach=4):
    """Inverse depth of the scenery over that of the subject, one number per frame. None without scenery behind it.

    The scenery is what the lens takes for its zero (ff_rack.background_plane): the median, over the
    whole clip, of everything farther away than the subject. Road or smoke in front of the subject has
    no part in it. The subject's own distance is steadied over the frames around.
    """
    own = np.array([v[m].mean() if m.any() else np.nan for v, m in zip(inverse, masks, strict=True)], dtype=np.float64)
    behind = [v[::3, ::3][~m[::3, ::3] & (v[::3, ::3] < a)] for v, m, a in zip(inverse, masks, own)]
    if not sum(len(v) for v in behind):
        return None
    far, usual = float(np.median(np.concatenate(behind))), float(np.nanmedian(own))
    out = []
    for j in range(len(own)):
        part = own[max(0, j - reach) : j + reach + 1]
        out.append(far / (float(np.nanmedian(part)) if np.isfinite(part).any() else usual))
    return out


def show(rgb):
    return torch.as_tensor(rgb.copy(), device="cuda").permute(2, 0, 1).float() / 255


def look(rgb, raft, j):
    """Flow and trust from frame j to the frames around it."""
    names, uv = around(j, len(rgb)), pixels(*rgb.shape[1:3], "cuda")
    flows, trust = {}, {}
    for i, (f, b) in zip(names, raw_flow(*raft, rgb[j], rgb[names]).double()):
        flows[i], trust[i] = f, agreement(show(rgb[j]), show(rgb[i]), f, b, uv)
    return names, uv, flows, trust


class Evidence:
    """Flow around one key frame. A quarter of the frames, in both directions, near and far, is kept aside to judge by."""

    def __init__(self, rgb, raft, j):
        self.frame = j
        names, self.uv, flows, trust = look(rgb, raft, j)
        self.aside = [i for i in names if i in set(names[2::8] + names[3::8])]
        self.flows, self.trust = ({i: d[i] for i in names if i not in self.aside} for d in (flows, trust))
        self.kept_flows, self.kept_trust = ({i: d[i] for i in self.aside} for d in (flows, trust))

    def solve(self, single, distance):
        """Motion of what lies inside distance, and the depth of every pixel there. None if it cannot be told."""
        rigid = solve(single, self.flows, self.trust, distance, self.frame)
        return None if rigid is None or abs(rigid.gain) < 1e-3 else rigid

    def depth(self, rigid, single, distance):
        return depth(rigid, self.flows, self.trust, (single - rigid.low) / rigid.gain, distance)

    def judge(self, single, rigid, found, distance):
        """What a plane, the single-frame relief and the new one leave unexplained on the frames kept aside."""
        inside, plane = (distance > 3).float(), {}
        for i in self.aside:
            w = self.kept_trust[i] * inside
            m = plane_motion(self.uv, self.kept_flows[i], w.float())
            if m is not None:
                plane[i] = float((w * residual(self.uv, self.kept_flows[i], m)[0].norm(dim=0).clamp(max=10)).sum() / w.sum())
        rest = lambda d, shared=None: explained(d, self.kept_flows, self.kept_trust, distance, self.frame, shared)
        single_left, single_same, motion_left = rest(single), rest(single, rigid.shared), rest(found[0], rigid.shared)
        both = [i for i in plane if i in single_left and i in single_same and i in motion_left]
        if not both:
            return None
        mean = lambda d: float(np.mean([d[i] for i in both]))
        row = dict(plane=mean(plane), single=min(mean(single_left), mean(single_same)), motion=mean(motion_left), doubt=float(rigid.doubt.median()), match=rigid.match)
        return dict(frame=self.frame) | row | dict(adopted=adopted(**row))


def attempt(rgb, raft, j, single, distance, evidence=None):
    """Relief from three quarters of the frames, and what all candidates leave unexplained on the rest."""
    evidence = Evidence(rgb, raft, j) if evidence is None else evidence
    rigid = evidence.solve(single, distance)
    if rigid is None:
        return None
    found = evidence.depth(rigid, single, distance)
    row = evidence.judge(single, rigid, found, distance)
    return None if row is None else (rigid, found, row)


def steady_part(left, seen, zone, *, slack=1.6, floor=0.5, most=2.0):
    """The largest connected part of zone where little flow is left over, compared with its best quarter. Boolean h x w or None."""
    known = (zone & seen).float()[None, None]
    mean = (_box(left[None, None] * known, 15) / _box(known, 15).clamp_min(1e-3))[0, 0]
    limit = min(most, max(floor, slack * float(torch.quantile(mean[zone][::7], 0.25))))
    good = cv2.morphologyEx((zone & (mean < limit)).cpu().numpy().astype("u1"), cv2.MORPH_OPEN, np.ones((9, 9), "u1"))
    count, label, stats, _ = cv2.connectedComponentsWithStats(good)
    if count < 2:
        return None
    part = (label == 1 + int(stats[1:, 4].argmax())).astype("u1")
    return cv2.morphologyEx(part, cv2.MORPH_CLOSE, np.ones((15, 15), "u1")) > 0


def attempt_part(evidence, single, distance, found, *, least=0.2, pixels=1500):
    """The same for the largest part of the subject that moves as one piece, the body of a cow without its legs.

    Two starts: what the solution of the whole subject explains, and what the single-frame relief explains
    when it moves as one piece. Swinging legs can lead the first one astray. The larger part is taken.
    Returns motion, depth, the row and the distance to the outline of the part.
    """
    zone, seen, best = distance > 3, torch.stack(list(evidence.trust.values())).sum(0) > 1, None
    for left in (found[2], left_over(single, evidence.flows, evidence.trust, distance, evidence.frame)):
        for _ in range(2):
            part = steady_part(left, seen, zone)
            if part is None or part.sum() < max(pixels, least * float(zone.sum())):
                break
            inside = torch.as_tensor(signed_distance(part), device=distance.device).float()
            rigid = evidence.solve(single, inside)
            if rigid is None:
                break
            found = evidence.depth(rigid, single, distance)
            left = found[2]
        else:
            if best is None or part.sum() > best[0].sum():
                best = part, rigid, found, inside
    if best is None:
        return None
    part, rigid, found, inside = best
    row = evidence.judge(single, rigid, found, inside)
    return None if row is None else (rigid, found, row | dict(part=round(float(part.sum()) / float(zone.sum()), 3)), inside)


def key_frames(count, every):
    keys = list(range(min(every // 2, count - 1), count, every))
    return keys + [count - 1] * (count - 1 - keys[-1] > every // 2)


def local_weight(error, left, zone, *, base=0.45, slack=1.0):
    """How far a place takes the relief from motion, 0 to 1, h x w.

    error is the standard error of that relief and base the usual one of the single-frame relief, both in
    pixels of blur. left is the flow that stays unexplained there, in pixels: more than the subject as a
    whole by slack, and the place moves in its own way.
    """
    # With a mask that is mostly wrong the middle is wrong too, so no more than a pixel counts as usual.
    usual = left[zone].median().clamp(max=1.0) if zone.any() else left.new_tensor(0.0)
    own = ((left - usual).clamp_min(0) / slack).square()
    weight = base**2 / (base**2 + error.square()) / (1 + own.square())
    inside = zone.float()[None, None]
    return (_box(weight[None, None] * inside, 9) / _box(inside, 9).clamp_min(1e-3))[0, 0] * zone


class OwnMotion:
    """Final relief per frame. relief is what the subject has without it, in the gauge of the lens (subject 1, scenery 0).

    singles(j) gives the relief of the depth prior and the distance to the silhouette for a key frame,
    both h x w. ratio holds one number per frame (ratios). share of the key frames has to pass.
    A key frame also fails if its motion speaks for less than agree of the subject: then the mask holds
    more than one thing, such as a car and the smoke behind it. With parts, the largest part that moves as
    one piece is tried then. Only that part changes, about the mean depth it had.
    """

    def __init__(self, rgb, singles, ratio, raft, radius, *, every=4, reach=8, share=0.5, local=True, most=0.9, agree=0.5, keys=None, parts=False):
        self.rgb, self.raft, self.radius = rgb, raft, radius
        self.every, self.reach, self.local = every, reach, local
        self.uv, self.maps, self.rows = pixels(*rgb.shape[1:3], "cuda"), {}, []
        for j in key_frames(len(rgb), every) if keys is None else keys:
            raw, distance = singles(j)
            evidence = Evidence(rgb, raft, j) if (distance > 3).any() else None
            got = None if evidence is None else attempt(rgb, raft, j, 1 + raw, distance, evidence)
            if got is None:
                self.rows.append(dict(frame=j, adopted=False))
                continue
            row, layer = self.layer(raw, distance, distance, got, min(ratio[j], most), agree)
            if layer is None and parts:
                smaller = attempt_part(evidence, 1 + raw, distance, got[1])
                if smaller is not None:
                    row, layer = self.layer(raw, distance, smaller[3], smaller[:3], min(ratio[j], most), agree)
            self.rows.append(row | dict(ratio=ratio[j]))
            if layer is not None:
                self.maps[j] = layer
        passed = len(self.maps)
        self.used = passed > share * len(self.rows)
        self.partial = any("part" in r for r in self.rows if r["adopted"])

    def layer(self, raw, distance, inside, got, ratio, agree):
        """Relief in the gauge of the lens, where it was measured, and its weight, for a solution inside some outline.

        ratio is at most .9: with scenery right behind the subject the step between them is small, and a small
        error in it would blow up the relief.
        """
        rigid, found, row = got
        zone, here = distance > 3, (distance > 3) & (inside > 3)
        # The solution knows depth as a share of the distance of its own part, which may stand nearer than the subject as a whole.
        nearer = 1 + float(raw[here].mean()) * (1 - ratio) if "part" in row else 1.0
        height = nearer * (scaled(rigid, found[0], here, ratio) - 1)
        step = abs((float(found[0][here].mean()) + float(rigid.shared[1].exp())) * (1 - ratio)) / nearer
        weight = local_weight(self.radius * found[1] / step, found[2], here)
        whole = float(weight[here].mean())
        row = row | dict(local=whole, adopted=bool(row["adopted"] and whole >= agree))
        if not row["adopted"]:
            return row, None
        if "part" in row:
            weight = _box(weight[None, None], 15)[0, 0] * here
        return row, torch.stack([height.clamp(-LIMIT, LIMIT) * here, zone.float(), weight])

    def log(self):
        return dict(used=self.used, key_frames=[{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in self.rows])

    def carried(self, j):
        """Relief, trust and local weight brought to frame j, 3 x h x w, and how much key frames have to say here at all."""
        keys = [max((k for k in self.maps if k <= j), default=None), min((k for k in self.maps if k >= j), default=None)]
        keys = [k for k in dict.fromkeys(keys) if k is not None and abs(k - j) <= self.reach]
        if not keys:
            return None, 0.0
        gap = abs(keys[-1] - keys[0]) or 1
        total, amount = 0.0, 0.0
        for k in keys:
            part = 1.0 if len(keys) == 1 else 1 - abs(k - j) / gap
            if part == 0:
                continue
            here, trust = self.maps[k], 1.0
            if k != j:
                there, back = raw_flow(*self.raft, self.rgb[j], self.rgb[k][None], pairs=1)[0].double()
                trust = agreement(show(self.rgb[j]), show(self.rgb[k]), there, back, self.uv).float()
                here = sample(here, self.uv + there)
                here = here * (here[1] > 0.95)  # not mixed with what lies outside
            total = total + part * trust * here
            amount = amount + part
        nearest = min(abs(k - j) for k in keys)
        return total / amount, float(np.clip(2 - nearest / self.every, 0, 1))

    def __call__(self, j, relief, distance):
        """relief and distance are 1 x 1 x h x w."""
        if not self.used:
            return relief
        maps, say = self.carried(j)
        zone = distance[0, 0] > 3
        if maps is None or say == 0 or (maps[1] * zone).sum() < 200:
            return relief
        trust = (maps[1] * zone).clamp(0, 1)
        weight = maps[2] * zone / maps[1].clamp_min(1e-4)
        both, _ = continued(torch.stack([maps[0] / maps[1].clamp_min(1e-4), weight])[None], trust[None, None])
        height, weight = both[:, :1], both[:, 1:].clamp(0, 1) if self.local else torch.ones_like(relief)
        inside = zone[None, None].float() * (weight if self.partial else 1)
        height = height + ((relief - height) * inside).sum() / inside.sum().clamp_min(1e-3)
        near = ((distance + 20) / 10).clamp(0, 1)
        return torch.lerp(relief, height, say * weight * near)
