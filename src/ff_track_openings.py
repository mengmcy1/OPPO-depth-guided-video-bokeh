"""Keep openings in the tracked subject, such as a wheel, consistent over time.

A click-prompted track often fills a wheel in most frames and leaves it open in
a few. Filled, the scenery seen through it is treated as subject and stays sharp.
The frame with the clearest openings becomes a second prompt, tracked both ways.
Only the inside of the existing mask is opened, and only where the depth agrees
that the scenery shows through. The outline never moves.
"""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch


def surroundings(mask, width=5, least=0.002):
    """Uncovered regions that reach the frame border.

    Slits and specks are left out. One of them at the border, inside a wheel that
    the frame cuts, would otherwise declare the whole wheel to be outside.
    """
    free = cv2.morphologyEx((~mask).astype("u1"), cv2.MORPH_OPEN, np.ones((width, width), "u1"))
    _, label, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    border = np.unique(np.concatenate([label[0], label[-1], label[:, 0], label[:, -1]]))
    border = border[stats[border, 4] >= least * mask.size]
    return (free > 0) & np.isin(label, border)


def openings(mask, outside=None, width=5):
    """Uncovered regions inside the subject, without thin slits.

    Give the surroundings of an earlier mask to also find an opening that the
    frame border cuts, such as half a wheel.
    """
    outside = surroundings(mask) if outside is None else outside
    _, label = cv2.connectedComponents((~mask).astype("u1"), connectivity=4)
    inner = ~mask & ~np.isin(label, np.unique(label[outside & ~mask]))
    return cv2.morphologyEx(inner.astype("u1"), cv2.MORPH_OPEN, np.ones((width, width), "u1")) > 0


def see_through(q, region, solid, limit=0.5):
    """Keep the parts of a region whose depth is nearer the scenery than the subject.

    A click-prompted track also drops real parts, such as grey trousers on a
    motorbike. Their depth is the subject's, so they are not openings.
    """
    out = np.zeros_like(region)
    count, label, stats, _ = cv2.connectedComponentsWithStats(region.astype("u1"), connectivity=4)
    # Only what lies beyond the outline. Another opening may show somebody close by.
    around = cv2.erode((surroundings(solid) & ~region).astype("u1"), np.ones((9, 9), "u1")) > 0
    inside = cv2.erode((solid & ~region).astype("u1"), np.ones((5, 5), "u1")) > 0
    for i in range(1, count):
        x, y, w, h = stats[i, :4]
        view = lambda pad: (slice(max(0, y - pad), y + h + pad), slice(max(0, x - pad), x + w + pad))
        part = label == i
        near, far = view(20), view(80)
        subject, scenery = q[near][inside[near]], q[far][around[far]]
        if len(subject) < 10 or len(scenery) < 10:
            continue
        core = cv2.erode(part.astype("u1"), np.ones((3, 3), "u1")) > 0
        value = np.median(q[core if core.sum() > 20 else part])
        front, back = np.median(subject), np.median(scenery)
        if front > back and value - back < limit * (front - back):
            out |= part
    return out


def verified(mask, q):
    return see_through(q, openings(mask), mask)


def clearest(masks, q, least=0.02):
    """The frame whose openings are largest for its subject, or None."""
    share = np.array([verified(m, d).sum() / max(1, m.sum()) for m, d in zip(masks, q, strict=True)])
    return int(share.argmax()) if share.max() >= least else None


def carve(old, new, q):
    """Open the old mask where the second track sees through it."""
    out = old.copy()
    for j, (a, b) in enumerate(zip(old, new, strict=True)):
        out[j] = a & ~see_through(q[j], a & openings(b, surroundings(a)), a)
    return out


def retrack(net, path, rgb, mask, frame):
    """Follow one given mask forwards and backwards."""
    with tempfile.TemporaryDirectory(dir=path) as temp, torch.autocast("cuda", dtype=torch.bfloat16):
        for i, image in enumerate(rgb):
            if not cv2.imwrite(str(Path(temp) / f"{i:06}.jpg"), image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 98]):
                raise OSError(temp)
        state = net.init_state(temp, offload_video_to_cpu=True)
        net.add_new_mask(state, frame_idx=frame, obj_id=1, mask=torch.as_tensor(mask).cuda())
        found = {}
        for reverse in (False, True):
            for j, _, logits in net.propagate_in_video(state, start_frame_idx=frame, reverse=reverse):
                found[j] = (logits[0, 0] > 0).cpu().numpy()
        net.reset_state(state)
    return np.stack([found[j] for j in range(len(rgb))])


def reopen(net, path, rgb, masks, q, rounds=3):
    """Return the masks with consistent openings, and the frames used as prompts.

    Each round starts from the frame that is clearest by then, because a wheel that
    is large in one frame carries over to its neighbours better than a small one.
    """
    used = []
    for _ in range(rounds):
        frame = clearest(masks, q)
        if frame is None or frame in used:
            break
        used.append(frame)
        masks = carve(masks, retrack(net, path, rgb, masks[frame], frame), q)
    return masks, used
