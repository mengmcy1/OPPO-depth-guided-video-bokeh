"""Conservative association of slowly moving thin surfaces, with no color propagation."""

from collections import Counter

import cv2
import numpy as np

from .ff_rack_near import adaptation_maps, blend_estimates


def _parts(labels, allowed):
    """List pixels by label for unmatched components of adequate area."""
    y, x = np.nonzero(allowed[labels])
    if not len(y):
        return {}
    ids = labels[y, x]
    order = np.argsort(ids, kind="stable")
    keys, first = np.unique(ids[order], return_index=True)
    rows = np.split(order, first[1:])
    return {key: (y[index], x[index]) for key, index in zip(keys, rows, strict=True)}


def translated_links(old, size, oldids, labels, areas, ids):
    """Apply one rigid offset per pair, accepting only unambiguous reciprocal links."""
    h, w = labels.shape
    grid = max(h, w) / 320.0
    limit = (16 * grid) ** 2
    minimum = np.pi * (2 * grid) ** 2
    left = (size >= minimum) & (~np.isin(oldids, ids))
    right = (areas >= minimum) & (ids < 0)
    left[0] = right[0] = False
    if not np.any(left) or not np.any(right):
        return []
    before = _parts(old, left)
    after = _parts(labels, right)
    centers = {j: (v.mean(), u.mean()) for j, (v, u) in after.items()}
    pairs = []
    for i, (y, x) in before.items():
        cy, cx = y.mean(), x.mean()
        for j, (v, u) in centers.items():
            if size[i] >= 2 * areas[j] or areas[j] >= 2 * size[i]:
                continue
            dy, dx = round(v - cy), round(u - cx)
            if dy * dy + dx * dx > limit:
                continue
            yy, xx = y + dy, x + dx
            inside = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            count = np.count_nonzero(labels[yy[inside], xx[inside]] == j)
            # Include source pixels displaced outside the frame in the union.
            if 3 * count > size[i] + areas[j]:
                pairs.append((int(i), int(j), dy, dx))
    n_old = Counter(v[0] for v in pairs)
    n_new = Counter(v[1] for v in pairs)
    return [v for v in pairs if n_old[v[0]] == 1 and n_new[v[1]] == 1]


class LayerTracks:
    """Each component must overlap more than half the union to inherit a decision.

    This match is unique in both directions. Only the previous label image is
    needed for association. The final per-frame map is regenerated on replay.
    """

    def __init__(self, *, compensate=False):
        self.compensate = compensate
        self.translated = []
        self.last = None
        self.histories = []
        self.labels = []
        self.weights = None

    def observe(self, mask, alpha, signed, radius):
        if self.weights is not None:
            raise ValueError("The clip is already finalized")
        labels, keep, risk, areas = adaptation_maps(mask, alpha, signed=signed, radius=radius, components=True)
        ids = np.full(len(areas), -1, dtype=np.int32)
        if self.last is not None:
            old, size, oldids = self.last
            if old.shape != labels.shape:
                raise ValueError("Image size changed during track")
            common = (old > 0) & (labels > 0)
            pairs = old[common].astype(np.int64) * len(ids) + labels[common]
            joint, n = np.unique(pairs, return_counts=True)
            i, j = np.divmod(joint, len(ids))
            valid = 3 * n > size[i] + areas[j]
            ids[j[valid]] = oldids[i[valid]]
            if self.compensate:
                for prev, next_id, dy, dx in translated_links(old, size, oldids, labels, areas, ids):
                    ids[next_id] = oldids[prev]
                    self.translated.append((len(self.labels), int(ids[next_id]), dy, dx))
        for idx in range(1, len(ids)):
            if ids[idx] < 0:
                ids[idx] = len(self.histories)
                self.histories.append([])
            self.histories[ids[idx]].append((bool(keep[idx]), float(risk[idx])))
        self.last = (labels, areas, ids)
        self.labels.append((ids, areas.copy()))
        self.weights = None

    def finish(self):
        if self.weights is not None:
            return
        vals = []
        for history in self.histories:
            run = best = 0
            for active, _ in history:
                run = run + 1 if active else 0
                best = max(best, run)
            vals.append(float(np.median([r for _, r in history])) if best >= 3 else 0.0)
        self.weights = np.asarray(vals + [0.0], dtype="f")
        self.last = None

    def region(self, j, alpha):
        self.finish()
        ids, areas = self.labels[j]
        values = self.weights[ids]
        if not np.any(values):
            return np.zeros_like(alpha, dtype="f")
        _, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 0.5).astype("uint8"), connectivity=8)
        if not np.array_equal(areas, stats[:, cv2.CC_STAT_AREA]):
            raise ValueError("Predicted components changed during replay")
        x = cv2.dilate(values[labels], np.ones((3, 3), "uint8"))
        return cv2.GaussianBlur(x, (5, 5), 0.8)

    def predictor(self, j, primary, alternate):
        """Only rerun the alternate head where a supported track is present."""
        self.finish()
        ids, _ = self.labels[j]
        if not self.weights[ids].any():
            return primary

        def predict(rgb, track, signed):
            main = primary(rgb, track, signed)
            extra = alternate(rgb, track, signed)
            support = self.region(j, extra.opacity[0, 0].detach().cpu().numpy())
            return blend_estimates(rgb, main, extra, support)

        return predict

    def summary(self):
        self.finish()
        return dict(
            tracks=len(self.histories),
            used=int((self.weights > 0).sum()),
            frames=sum(int((self.weights[ids] > 0).any()) for ids, _ in self.labels),
        )
