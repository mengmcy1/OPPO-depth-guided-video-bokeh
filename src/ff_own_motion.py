"""Relief from the subject's own motion for a whole clip.

ff_rigid finds the relief of one frame. It takes seconds, and each frame has an opinion of its
own. So it is asked for a few key frames only. Those that pass on frames kept aside carry their
relief to the frames between them along optical flow, and two neighbouring key frames are
blended, which also keeps blur inside the subject from flickering. A clip where most key
frames fail keeps the relief it had.

Every place gets a weight. It is small where the flow says little about depth, and where the
subject does not move as one piece, a turning wheel or a leg. There the earlier relief stays.
"""

import numpy as np
import torch

from .ff_background_store import agreement, pixels, sample
from .ff_layer_motion import around, continued, plane_motion, residual
from .ff_query_flow import raw_flow
from .ff_relief import LIMIT, _box
from .ff_rigid import adopted, depth, explained, scaled, solve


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


def attempt(rgb, raft, j, single, distance):
    """Relief from three quarters of the frames, and what all candidates leave unexplained on the rest."""
    names, uv, flows, trust = look(rgb, raft, j)
    test = set(names[2::8] + names[3::8])  # both directions, near and far
    part = lambda d, left: {i: v for i, v in d.items() if (i in test) == left}
    rigid = solve(single, part(flows, False), part(trust, False), distance, j)
    if rigid is None or abs(rigid.gain) < 1e-3:
        return None
    found = depth(rigid, part(flows, False), part(trust, False), (single - rigid.low) / rigid.gain, distance)
    inside, plane = (distance > 3).float(), {}
    for i in test:
        m = plane_motion(uv, flows[i], (trust[i] * inside).float())
        if m is not None:
            w = trust[i] * inside
            plane[i] = float((w * residual(uv, flows[i], m)[0].norm(dim=0).clamp(max=10)).sum() / w.sum())
    rest = lambda d, shared=None: explained(d, part(flows, True), part(trust, True), distance, j, shared)
    single_left, single_same, motion_left = rest(single), rest(single, rigid.shared), rest(found[0], rigid.shared)
    both = [i for i in plane if i in single_left and i in single_same and i in motion_left]
    if not both:
        return None
    mean = lambda d: float(np.mean([d[i] for i in both]))
    row = dict(frame=j, plane=mean(plane), single=min(mean(single_left), mean(single_same)), motion=mean(motion_left), doubt=float(rigid.doubt.median()), match=rigid.match)
    return rigid, found, row | dict(adopted=adopted(**{k: row[k] for k in ("plane", "single", "motion", "doubt", "match")}))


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
    more than one thing, such as a car and the smoke behind it.
    """

    def __init__(self, rgb, singles, ratio, raft, radius, *, every=4, reach=8, share=0.5, local=True, most=0.9, agree=0.5, keys=None):
        self.rgb, self.raft, self.radius = rgb, raft, radius
        self.every, self.reach, self.local = every, reach, local
        self.uv, self.maps, self.rows = pixels(*rgb.shape[1:3], "cuda"), {}, []
        for j in key_frames(len(rgb), every) if keys is None else keys:
            raw, distance = singles(j)
            got = attempt(rgb, raft, j, 1 + raw, distance) if (distance > 3).any() else None
            if got is None:
                self.rows.append(dict(frame=j, adopted=False))
                continue
            rigid, found, row = got
            # Scenery right behind the subject: the step between them is small, and a small error in it would blow up the relief.
            near = min(ratio[j], most)
            zone = distance > 3
            step = abs((float(found[0][zone].mean()) + float(rigid.shared[1].exp())) * (1 - near))
            height = scaled(rigid, found[0], zone, near) - 1
            weight = local_weight(radius * found[1] / step, found[2], zone)
            whole = float(weight[zone].mean())
            row = row | dict(ratio=ratio[j], local=whole, adopted=bool(row["adopted"] and whole >= agree))
            self.rows.append(row)
            if row["adopted"]:
                self.maps[j] = torch.stack([height.clamp(-LIMIT, LIMIT) * zone, zone.float(), weight])
        passed = len(self.maps)
        self.used = passed > share * len(self.rows)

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
        inside = zone[None, None]
        height = height - height[inside].mean() + relief[inside].mean()
        near = ((distance + 20) / 10).clamp(0, 1)
        return torch.lerp(relief, height, say * weight * near)
