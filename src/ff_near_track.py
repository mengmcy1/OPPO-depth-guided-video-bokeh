"""Conservative association of slowly moving thin surfaces, with no color propagation."""

import cv2
import numpy as np

from .ff_rack_near import adaptation_maps, blend_estimates


class LayerTracks:
    """Each component must overlap more than half the union to inherit a decision.

    This match is unique in both directions. Only the previous label image is
    needed for association. The final per-frame map is regenerated on replay.
    """

    def __init__(self):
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
