"""Estimate newly exposed background from neighbouring RGBs and subject tracks.

Registration uses only visible background features, not the subject's flow.
A single affine motion is an approximation. Parallax, rolling shutter, bad
tracking and non-rigid backgrounds require a local reliability check.
"""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .aperture_renderer import linear_to_srgb, srgb_to_linear
from .ff_defocus import block, box, smooth
from .ff_shutter import feasible, local_evidence


def affine_motion(gray, other, current_d, next_d):
    """Target -> donor affine map estimated outside the two silhouettes."""
    features = cv2.goodFeaturesToTrack(
        gray, 600, 0.007, 13, mask=(current_d < -12).astype("uint8"), blockSize=5
    )
    if features is None or len(features) < 12:
        return None
    params = {
        "winSize": (21, 21),
        "maxLevel": 3,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02),
    }
    forward, ok, _ = cv2.calcOpticalFlowPyrLK(gray, other, features, None, **params)
    reverse, also, _ = cv2.calcOpticalFlowPyrLK(other, gray, forward, None, **params)
    h, w = gray.shape
    xy = forward[:, 0, :]
    u, v = np.rint(xy).astype("i").T
    live = (u >= 0) & (u < w) & (v >= 0) & (v < h) & ((ok & also)[:, 0] > 0)
    live &= next_d[v.clip(0, h - 1), u.clip(0, w - 1)] < -12
    live &= np.linalg.norm((reverse - features)[:, 0], axis=-1) < 1.0
    if live.sum() < 12:
        return None
    x, y = features[live, 0], xy[live]
    affine, inlier = cv2.estimateAffine2D(
        x, y, method=cv2.RANSAC, ransacReprojThreshold=1.5, confidence=0.995, maxIters=1000
    )
    if affine is None or not np.isfinite(affine).all() or np.linalg.det(affine[:, :2]) <= 0:
        return None
    active = inlier[:, 0] > 0
    if active.sum() < 12:
        return None
    error = np.linalg.norm(x @ affine[:, :2].T + affine[:, 2] - y, axis=-1)
    ratio = active.mean()
    # Do not let a handful of locally degenerate tracks move the whole frame.
    span = np.ptp(x[active], axis=0) / [w, h]
    if min(span) < 0.18:
        return None
    confidence = min(1.0, ratio / 0.65) / (1.0 + (np.median(error[active]) / 0.85) ** 2)
    return affine.astype("f"), float(confidence), int(active.sum())


def motion(gray, other, current_d, next_d):
    """Treat a static, textured background as a separate hypothesis.

    Coarse Lucas-Kanade levels can lock onto the motion of a large
    occluder. If the affine is unsupported by a majority, test the
    zero-displacement model on high-contrast background patches only.
    """
    model = affine_motion(gray, other, current_d, next_d)
    if model is not None and model[1] >= 0.5:
        return model
    outside = (current_d < -12) & (next_d < -12)
    if not outside.any():
        return model
    points = cv2.goodFeaturesToTrack(gray, 400, 0.01, 10, mask=outside.astype("uint8"), blockSize=5)
    if points is None or len(points) < 12:
        return model
    x, y = np.rint(points[:, 0]).astype("i").T
    if min(np.ptp(x) / gray.shape[1], np.ptp(y) / gray.shape[0]) < 0.18:
        return model
    error = cv2.blur(cv2.absdiff(gray, other).astype("f"), (9, 9))[y, x]
    if np.percentile(error, 90) <= 2:
        return np.eye(2, 3, dtype="f"), float(1 / (1 + (np.median(error) / 5) ** 2)), int((error <= 2).sum())
    return model


def ramp(a):
    x = a.clip(0, 1)
    return x * x * (3 - 2 * x)


def observe(rgb, dist, neighbors):
    """Return (sRGB observations, reliability and correspondence diagnostics).

    RGB is uint8, distances positive inside the track. Do not fit on the
    uncertain strip. Reliability is independent of the requested aperture.
    """
    h, w = dist.shape
    if rgb.shape != (h, w, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected matching uint8 RGB and signed distance")
    best = np.zeros((h, w), np.float32)
    value = np.zeros_like(rgb)
    info = []
    if not (dist > 0).any():
        return value, best, info
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    for image, other in neighbors:
        if not (other > 0).any():
            continue
        estimate = motion(gray, cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), dist, other)
        if estimate is None:
            continue
        affine, global_score, n = estimate

        def warp(img, affine=affine):
            return cv2.warpAffine(img, affine, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

        d = warp(other)
        obs = warp(image)
        keep = warp(np.ones((h, w), "f")) > 0.9999
        # The donor must be clear AND have moved away from this location.
        visible = ramp((-d - 4.0) / 5.0) * ramp((dist - d - 2.0) / 6.0) * keep
        # Check the motion model on nearby pixels where both views see
        # background. Unreliable alignment cannot provide strong evidence.
        pair = ((dist < -6) & (d < -6) & keep).astype("f")
        miss = np.mean(cv2.absdiff(obs, rgb), axis=2, dtype=np.float32)
        stats = cv2.blur(np.stack((pair, pair * miss.clip(max=50)), axis=-1), (49, 49))
        support = stats[:, :, 0]
        err = stats[:, :, 1] / np.maximum(support, 1e-6)
        score = global_score * visible * ramp(support / 0.1) / (1.0 + (err / 9.0) ** 2)
        good = score > best
        value[good] = obs[good]
        best[good] = score[good]
        info.append({"transform": affine.tolist(), "inliers": n, "global_score": global_score})
    return value, best, info


def observed_layer(image, dist, original, measured, confidence, method):
    """Choose a new layer, preserving premultiplied linear recomposition.

    The confidence supplied to this function measures neighbouring visibility
    and support for registration. It does not identify a foreground colour.
    """
    a, b, p = original
    if method == "copy":
        return original
    if method not in ("observed", "match"):
        return method(image, dist, original, measured, confidence)
    amount = confidence * smooth((22 - abs(dist)) / 6.0)
    # The extra control tests the case where an exposed pixel has the
    # same colour in both views. No change to opacity in the first arm.
    if method == "match":
        diff = (image - measured).square().mean(1, keepdim=True)
        a = a * (1.0 - amount / (1.0 + diff / (5.0 / 255.0) ** 2))
    raw = srgb_to_linear(image)
    new_bg = torch.lerp(b, srgb_to_linear(measured), amount)
    bg, pm = feasible(raw, new_bg, a)
    return a, torch.where(amount > 0, bg, b), torch.where(amount > 0, pm, p)


class RevealHead(nn.Module):
    """Correct a frozen exposure decomposition using a registered observation.

    The observed layer is evidence, not a replacement matte. Predict changes
    to opacity and colour, with exact fallback wherever support is absent.
    Outputs are aperture independent and recompose the input in linear light.
    """

    def __init__(self):
        super().__init__()
        self.stem = block(21, 16)
        self.down = block(16, 32, 2)
        self.body = nn.Sequential(block(32, 48, 2), block(48, 48))
        self.up = block(80, 32)
        self.read = block(48, 16)
        self.output = nn.Conv2d(16, 6, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, image, dist, original, measured, confidence):
        a, b, p = original
        prior = linear_to_srgb(b).clamp(0, 1)
        obs = torch.where(confidence > 0, measured, prior)
        diff = image - obs
        x = torch.cat(
            [
                2 * image - 1,
                2 * prior - 1,
                2 * obs - 1,
                6 * diff,
                8 * (diff - box(diff, 3)),
                6 * (image - box(image, 3)),
                2 * a - 1,
                dist / 12,
                2 * confidence - 1,
            ],
            1,
        )

        def cat(x, y):
            return torch.cat((x, F.interpolate(y, x.shape[-2:], mode="bilinear", align_corners=False)), 1)

        u = self.stem(x.clamp(-2, 2))
        v = self.down(u)
        z = self.output(self.read(cat(u, self.up(cat(v, self.body(v)))))).float()
        gate = confidence * smooth((22 - dist.abs()) / 6)
        # Preserve the original occupancy and all unobserved rays exactly.
        alt = (torch.logit(a.clamp(0.002, 0.998)) + z[:, :1]).sigmoid()
        alpha = torch.lerp(a, alt, gate)
        use = (z[:, 1:2] + 1).sigmoid()
        observed = srgb_to_linear((obs + 0.15 * torch.tanh(z[:, 2:5])).clamp(0, 1))
        # Permit endpoint predictions near full opacity without making an
        # unstable division by the foreground coverage.
        alpha = alpha + gate * torch.tanh(z[:, 5:6]) * 0.12
        alpha = alpha.clamp(0, 1)
        guess = torch.lerp(b, observed, gate * use)
        plate, pm = feasible(srgb_to_linear(image), guess, alpha)
        return alpha, torch.where(gate > 0, plate, b), torch.where(gate > 0, pm, p)


def temporal_observations(observations):
    """Keep a single best observation, or require two agreeing temporal gaps.

    Each input contains the better of two images at +/- the same distance.
    Distinct inputs therefore cannot count the same video frame twice. Do
    not average two misregistered colours. Keep the one with better support.
    """
    if len(observations) < 2:
        raise ValueError("At least two independent gaps are needed")
    rgb, confidence = observations[0]
    paired = torch.zeros_like(rgb)
    score = torch.zeros_like(confidence)
    for i, (a, u) in enumerate(observations):
        rgb = torch.where(u > confidence, a, rgb)
        confidence = torch.maximum(confidence, u)
        for b, v in observations[:i]:
            disagreement = (a - b).square().mean(1, keepdim=True)
            q = u * v / (1.0 + disagreement / (5.0 / 255.0) ** 2)
            paired = torch.where(q > score, torch.where(u > v, a, b), paired)
            score = torch.maximum(score, q)
    return {"wide": (rgb, confidence), "paired": (paired, score)}


def best_view(index, length, image_at, distance_at):
    """Best visible background from the nearest three gaps, 8-bit RGB + support.

    Match the independently cached per-gap observations, including tie rules.
    Frame access is lazy. No optical truth or target-frame RGB as a donor.
    """
    rgb = image_at(index)
    dist = distance_at(index)
    chosen = np.zeros((*dist.shape, 4), np.uint8)
    for gap in (1, 2, 3):
        nearby = [(image_at(i), distance_at(i)) for i in (index - gap, index + gap) if 0 <= i < length]
        color, score, _ = observe(rgb, dist, nearby)
        weight = np.rint(255 * score).astype("uint8")
        use = weight > chosen[..., 3]
        chosen[use, :3] = color[use]
        chosen[use, 3] = weight[use]
    return chosen


def motion_support(method, image, dist, original, wide, adjacent):
    if adjacent is None:
        return original
    measured, confidence = wide
    motion, soft = local_evidence(image, dist, *adjacent)
    return method(image, dist, original, measured, confidence * motion * soft)


def supported_layers(method, image, dist, original, donors, wide, adjacent):
    """Use only motion-supported corrections, and separately test recurrence.

    The second variant also recognises resolved texture outside the tracked
    foreground which is repeated in the target and at least two other frames.
    This is not a high-confidence cue for individual flat-colour pixels.
    """
    if adjacent is None:
        return {"motion_gate": original, "recurrence": original}
    corrected = motion_support(method, image, dist, original, wide, adjacent)
    support = []
    for obs, weight in donors:
        diff = (obs - image).square().mean(1, keepdim=True)
        valid = (weight > 0).float()
        hits = box(valid, 3)
        energy = box(diff * valid, 3) / hits.clamp_min(1e-6)
        # Recheck the target patch rather than accepting same-colour
        # observations that are offset by one period or motion boundary.
        support.append(smooth(weight / 0.1) * smooth((hits - 0.5) / 0.5) / (1.0 + energy / (4.0 / 255.0) ** 2))
    agreement = torch.topk(torch.cat(support, 1), 2, dim=1).values[:, 1:2]
    texture = box((image - box(image, 3)).abs().mean(1, keepdim=True), 3) * 255
    exterior = smooth((-dist - 1.0) / 3.0) * smooth((22 - dist.abs()) / 6.0)
    evidence = agreement * exterior * smooth((texture - 1.25) / 2.25)
    a, b, p = corrected
    alpha = a * (1.0 - evidence)
    raw = srgb_to_linear(image)
    new_bg, pm = feasible(raw, torch.lerp(b, raw, evidence), alpha)
    return {
        "motion_gate": corrected,
        "recurrence": (alpha, torch.where(evidence > 0, new_bg, b), torch.where(evidence > 0, pm, p)),
    }
