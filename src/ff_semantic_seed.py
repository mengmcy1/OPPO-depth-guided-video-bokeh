"""Choose a subject without a supplied focal depth or class name.

A frozen DINOv2 backbone on frame 0 contributes a weak object prior only.
The relative depth, motion tracker and optical models stay separate.
"""

import cv2
import numpy as np
import torch


@torch.inference_mode()
def object_cue(net, rgb):
    """Estimate foreground saliency from patch affinities and image attention.

    Related to normalized cuts in TokenCut. Here use continuous affinities,
    centred on the frame mean. Fuse foreground partitions and patch attention
    instead of emitting a binary object mask.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected RGB uint8 HWC")
    h, w = rgb.shape[:2]
    u, v = (max(4, round(36 * x / max(h, w))) for x in (h, w))
    view = cv2.resize(rgb, (14 * v, 14 * u), interpolation=cv2.INTER_AREA)
    dev = next(net.parameters()).device
    x = torch.as_tensor(view, device=dev).permute(2, 0, 1).float() / 255.0
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[:, None, None]) / x.new_tensor([0.229, 0.224, 0.225])[
        :, None, None
    ]
    before, after = net.get_intermediate_layers(x[None], n=2, norm=False, return_class_token=True)
    attn = net.blocks[-1].attn
    a = torch.cat([before[1][:, None, :], before[0]], dim=1)
    q, k, _ = attn.qkv(net.blocks[-1].norm1(a)).reshape(1, u * v + 1, 3, attn.num_heads, -1).unbind(2)
    logits = (q[:, :1] * k[:, 1:]).sum(-1) * attn.scale
    weight = torch.softmax(logits, 1).mean(2).reshape(u, v).cpu().numpy()
    f = net.norm(after[0])[0].float().cpu().numpy()
    return partitions(f, weight)


def partitions(features, attention):
    """Normalized adjacency. Orient the second eigenvector with a border prior."""
    from scipy.linalg import eigh

    h, w = attention.shape
    if h * w != len(features) or h < 4 or w < 4:
        raise ValueError("Patch grid does not match features")
    edge = np.zeros((h, w), bool)
    edge[:, [0, -1]] = True
    edge[[0, -1], :] = True
    f = features - features.mean(0, keepdims=True)
    f /= np.linalg.norm(f, axis=1, keepdims=True).clip(1.0e-6)
    affinity = np.maximum(f @ f.T, 0.0) ** 2 + 1.0e-4
    inv = 1 / np.sqrt(affinity.sum(1))
    n = h * w
    _, e = eigh(affinity * inv[:, None] * inv[None], subset_by_index=[n - 2, n - 2])
    second = (e[:, 0] * inv).reshape(h, w)
    if second[edge].mean() > second.mean():
        second = -second

    def scale(z, top):
        lo, hi = np.quantile(z, [0.5, top])
        return ((z - lo) / max(hi - lo, 1.0e-8)).clip(0, 1).astype("f")

    cut = scale(second, 0.90)
    act = scale(np.log(attention.clip(1.0e-8)), 0.97)
    shell = f[edge.ravel()]
    sims = f @ shell.T
    different = scale(-np.partition(sims, -3, axis=1)[:, -3:].mean(1).reshape(h, w), 0.95)
    salience = (0.1 + 0.9 * act) * (0.25 + 0.4 * cut + 0.35 * different)
    return cv2.GaussianBlur(salience, (0, 0), 0.75)


def automatic_points(score, size):
    """Start at the original peak, then cover distinct parts of its component.

    Work in the common DINO feature grid. A small connected patch can retain
    a single prompt. Do not sample other salient objects across an empty gap.
    """
    if score.ndim != 2 or not np.isfinite(score).all() or score.min() < 0:
        raise ValueError("Nonnegative finite cue grid expected")
    h, w = size
    a, b = score.shape
    top = np.unravel_index(score.argmax(), score.shape)
    selected = [top]
    if score[top] > 0:
        _, ids = cv2.connectedComponents((score >= 0.5 * score[top]).astype("uint8"), connectivity=4)
        y, x = np.mgrid[:a, :b]
        keep = ids == ids[top]
        distance = np.full(score.shape, np.inf)
        for _ in range(2):
            row, col = selected[-1]
            distance = np.minimum(distance, (x - col) ** 2 + (y - row) ** 2)
            candidate = np.where(keep & (distance >= 4), score * np.sqrt(distance), 0)
            if candidate.max() <= 0:
                break
            selected.append(np.unravel_index(candidate.argmax(), candidate.shape))
    return [[int((i + 0.5) * w / b), int((j + 0.5) * h / a)] for j, i in selected]


def rank(cue, size, depth=None, motion=None, *, multiple=False):
    """Locate a patch with coherent spatial support. No foreground labels."""
    h, w = size
    a, b = cue.shape
    y, x = np.mgrid[:a, :b].astype("f")
    center = np.exp(-2.5 * (((x + 0.5) / b - 0.5) ** 2 + ((y + 0.5) / a - 0.5) ** 2))
    score = center * (0.03 + cue)
    if depth is not None:
        if depth.shape != (h, w) or depth.dtype != np.uint8:
            raise ValueError("Expected 8-bit relative depth")
        disparity = cv2.resize(depth.astype("f"), (b, a), interpolation=cv2.INTER_AREA) / 255
        score *= 0.6 + 0.4 * disparity
    if motion is not None:
        dyn = cv2.resize(motion, (b, a), interpolation=cv2.INTER_AREA)
        score *= 0.20 + 0.80 * np.sqrt(dyn.clip(0, 1))
    if multiple:
        return automatic_points(score, size)
    jy, ix = np.unravel_index(score.argmax(), score.shape)
    return [int((ix + 0.5) * w / b), int((jy + 0.5) * h / a)]


def consistent_support(single, expanded, lost_single, lost_expanded):
    """A larger prompt set may expand the subject, but must retain most of it.

    Decide for the whole clip. The original and expanded proposals are both
    predicted masks, never labels. Actual misses refer to the original SAM
    results, before nearest-valid-frame fallback.
    """
    if single.dtype != bool or expanded.dtype != bool or single.shape != expanded.shape or single.ndim != 3:
        raise ValueError("Two matching tracks are required")
    area = int(single.sum())
    overlap = int(np.logical_and(single, expanded).sum())
    ratio = overlap / area if area else 0.0
    allowed = (not area or ratio >= 0.5) and len(lost_expanded) <= len(lost_single)
    return {
        "use_expanded": bool(allowed and expanded.any()),
        "retained": float(ratio),
        "lost_single": len(lost_single),
        "lost_expanded": len(lost_expanded),
    }
