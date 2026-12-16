"""Optional whole-subject preference for ambiguous single-click SAM2 prompts.

Keep the usual estimate when there is no substantially larger, confident
proposal containing the local part. Do not use these heuristics for a
point intended to select a garment or another part of an object.
"""

from functools import lru_cache

import numpy as np

from .ff_alpha import distance


def choose(masks, quality, point, whole=False):
    """Scores are the decoder's own estimates, never annotations."""
    n, h, w = masks.shape
    if quality.shape != (n,) or not np.isfinite(quality).all() or masks.dtype != bool:
        raise ValueError("Expected finite proposal quality and binary masks")
    y, x = round(point[1] * (h - 1)), round(point[0] * (w - 1))
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError("Click outside the image")
    top = int(quality.argmax())
    sizes = masks.sum((1, 2))
    fractions = sizes / (h * w)
    inside = (masks & masks[top]).sum((1, 2)) / max(1, int(sizes[top]))
    eligible = (
        (inside >= 0.9)
        & (sizes > 3 * sizes[top])
        & (fractions < 0.8)
        & (quality >= quality[top] - 0.10)
        & masks[:, y, x]
    )
    if whole:
        # Exploratory "entire object" intent. A tiny part often dominates
        # the quality scores. Keep all normal-size clicks unchanged.
        eligible = (
            (fractions[top] < 0.01)
            & (inside >= 0.90)
            & (sizes >= 2 * sizes[top])
            & (fractions <= 0.80)
            & masks[:, y, x]
        )
    selected = int(np.argmax(eligible * sizes)) if np.any(eligible) and sizes[top] > 0 else top
    return selected, {
        "initial": top,
        "chosen": selected,
        "area": fractions.tolist(),
        "score": quality.tolist(),
        "contained": inside.tolist(),
    }


class SubjectSelection:
    """Use only as a one-call forward hook on the mask decoder for the first click."""

    def __init__(self, point, whole=False):
        self.whole = whole
        self.point = point
        self.info = None

    def __call__(self, module, inputs, result):
        logits, quality, tokens, objectness = result
        if self.info is not None or len(logits) != 1:
            raise RuntimeError("One initial single-click prediction expected")
        selected, self.info = choose(
            (logits[0] > 0).cpu().numpy(), quality[0].float().cpu().numpy(), self.point, self.whole
        )
        if selected == self.info["initial"]:
            return result
        index = slice(selected, selected + 1)
        pointer = tokens[:, index] if tokens.shape[1] > 1 else tokens
        return logits[:, index], quality[:, index], pointer, objectness


def distance_at(masks):
    @lru_cache(3)
    def query(index):
        return distance(masks[index]).clip(-120, 120)

    return query


def pair(masks, i, dist):
    lo, hi = max(i - 1, 0), min(i + 1, len(masks) - 1)
    if lo == hi or not all(masks[t].any() for t in (lo, i, hi)):
        return None
    return dist(lo), dist(hi), hi - lo
