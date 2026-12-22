"""Causal confirmation of an untracked depth step, with no previous-frame color."""

from dataclasses import dataclass

import cv2
import numpy as np


def previous_map(current, previous):
    """Current-to-previous coordinates and reciprocal reliability using local flow."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    f = dis.calc(current, previous, None)
    b = dis.calc(previous, current, None)
    y, x = np.mgrid[: current.shape[0], : current.shape[1]].astype("f")
    uv = np.stack((x, y), axis=-1) + f
    back = cv2.remap(b, uv, None, cv2.INTER_LINEAR)
    ok = ((uv >= 0) & (uv < np.asarray([current.shape[1] - 1, current.shape[0] - 1]))).all(-1)
    return uv, ok & (np.sum((f + back) ** 2, axis=-1) < 1.5**2)


@dataclass
class State:
    intensity: np.ndarray
    # Each mask represents direct evidence of independent motion. An inherited
    # confirmation never resets its age.
    evidence: tuple


def commit_to_edge(motion, sites):
    """Extend a decision made at a step through its entire affected aperture band.

    A reciprocal-flow test at every off-edge pixel can leave small holes
    in the middle of a valid correction. Pool confirmations only at the
    actual step, then reuse the nearest step's decision across its band.
    The caller still applies the target's original support and RGB checks.
    No color, depth, or alpha is morphologically filtered.
    """
    from .ff_step_layers import extend

    if not sites.any():
        return np.zeros_like(motion)
    mask = sites.astype("f")
    den = cv2.boxFilter(mask, -1, (9, 9), normalize=False)
    num = cv2.boxFilter(motion * mask, -1, (9, 9), normalize=False)
    support = num / np.maximum(den, 1.0)
    # A majority inside a small contour neighborhood is required.
    u = np.clip((support - 0.35) / 0.40, 0.0, 1.0)
    _, index = extend(sites)
    return (u * u * (3.0 - 2.0 * u)).ravel()[index]


def retain(current, gate, confidence, previous=None, *, ttl=2):
    """Retain verified motion only where the current RGB-D step still exists.

    The small dilation compensates flow uncertainty; it cannot introduce a
    corrected pixel outside the current support. Masks are H x W in [0,1].
    """
    if current.shape[:2] != gate.shape or gate.shape != confidence.shape or ttl < 1:
        raise ValueError("Expected aligned RGB and reliability maps")
    gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
    now = (gate > 0.8) & (confidence > 0.8)
    use = gate.copy()
    history = [now.astype("uint8")]
    if previous is not None and any(a.any() for a in previous.evidence):
        uv, consistent = previous_map(gray, previous.intensity)
        for mask in previous.evidence[:ttl]:
            propagated = cv2.remap(mask, uv, None, cv2.INTER_NEAREST) * consistent
            # Only current direct observations can seed a new lifetime.
            propagated *= confidence > 0.5
            site = cv2.dilate(propagated, np.ones((5, 5), "uint8"))
            use = np.maximum(use, site * (confidence > 0.5))
            history.append(propagated)
    return use, State(gray, tuple(history[:ttl]))
