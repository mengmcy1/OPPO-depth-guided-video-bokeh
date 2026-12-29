"""Subject prompts and SAM 2 tracking on RGB clips, independent of dataset splits."""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

from .ff_semantic_seed import object_cue, rank
from .ff_video_models import image_encoder, sammodel
from .ff_video_priors import click, motion_seed


def semantic_prompt(rgb, q, net, *, multiple=False):
    """Return the selected point(s) and the image cue used to rank them."""
    if rgb.shape[:3] != q.shape or rgb.dtype != np.uint8:
        raise ValueError("RGB and predicted depth on the same grid are required")
    cue = object_cue(net, rgb[0])
    motion = None
    if len(rgb) >= 7:
        motion = motion_seed(rgb[:7, :, :, ::-1], q[:7], None, raw=True)
    result = rank(cue, q.shape[1:], q[0], motion, multiple=multiple)
    return result, cue


def placed(point, roi):
    """Pixel of the padded 1280 x 720 picture for a normalized position in the video itself, which fills roi."""
    if not all(0 <= c <= 1 for c in point):
        raise ValueError("Expected normalized coordinates between 0 and 1")
    x, y, w, h = roi
    return [x + round((w - 1) * point[0]), y + round((h - 1) * point[1])]


def select_point(rgb, q, roi, point=None, subject="motion", *, dino_repo=None, dino_checkpoint=None):
    x, y, w, h = roi
    if point is not None:
        return placed(point, roi)
    if subject in ("semantic", "multiple", "conservative", "linked"):
        result, _ = semantic_prompt(
            rgb[:7, y : y + h, x : x + w],
            q[:7, y : y + h, x : x + w],
            image_encoder("cpu", repo=dino_repo, checkpoint=dino_checkpoint),
            multiple=subject != "semantic",
        )
        if subject in ("multiple", "conservative", "linked"):
            return [[x + i, y + j] for i, j in result]
        return [x + result[0], y + result[1]]

    # Compute an approximate focus from the RGB-only near-object detector.
    # The given-focus DAVIS evaluation supplies a different, external target.
    cropped = q[:, y : y + h, x : x + w]
    px, py = click(cropped[0])
    if len(q) >= 7:
        interest = cropped[0, py, px] / 255.0
        (px, py), _ = motion_seed(rgb[:7, y : y + h, x : x + w, ::-1], cropped[:7], np.full(7, interest))
    return [x + px, y + py]


def track(net, path, rgb, point):
    with (
        tempfile.TemporaryDirectory(dir=path) as temp,
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        for i, frame in enumerate(rgb):
            if not cv2.imwrite(
                str(Path(temp) / f"{i:06}.jpg"), frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 98]
            ):
                raise OSError(temp)
        state = net.init_state(temp, offload_video_to_cpu=True)
        points = np.asarray(point, dtype="f")
        if points.shape == (2,):
            points = points[None]
        if points.ndim != 2 or points.shape[1] != 2 or not len(points):
            raise ValueError("Expected one or more XY points")
        net.add_new_points_or_box(
            state,
            frame_idx=0,
            obj_id=1,
            points=points,
            labels=np.ones(len(points), "i"),
        )
        values = {}
        for j, ids, logits in net.propagate_in_video(state):
            if list(ids) != [1]:
                raise ValueError(ids)
            values[j] = (logits[0, 0] > 0).cpu().numpy()
        net.reset_state(state)
    masks = np.stack([values[j] for j in range(len(rgb))])
    if masks.shape != rgb.shape[:3]:
        raise ValueError(masks.shape)
    detected = np.flatnonzero(masks.any((1, 2)))
    lost = np.flatnonzero(~masks.any((1, 2)))
    if not len(detected):
        raise ValueError("No detected subject in any frame")
    for j in lost:
        masks[j] = masks[detected[np.argmin(abs(detected - j))]]
    return masks, lost.tolist()


def track_multi(net, path, rgb, prompts):
    """Track multiple independent objects in one SAM 2 video pass so their memories do not collide."""
    with (
        tempfile.TemporaryDirectory(dir=path) as temp,
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        for i, frame in enumerate(rgb):
            if not cv2.imwrite(
                str(Path(temp) / f"{i:06}.jpg"), frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 98]
            ):
                raise OSError(temp)
        state = net.init_state(temp, offload_video_to_cpu=True)
        for obj_id, point in prompts.items():
            points = np.asarray(point, dtype="f")
            if points.shape == (2,):
                points = points[None]
            if points.ndim != 2 or points.shape[1] != 2 or not len(points):
                raise ValueError("Expected one or more XY points")
            net.add_new_points_or_box(
                state,
                frame_idx=0,
                obj_id=int(obj_id),
                points=points,
                labels=np.ones(len(points), "i"),
            )
        values = {int(oid): {} for oid in prompts}
        for j, ids, logits in net.propagate_in_video(state):
            for idx, oid in enumerate(ids):
                values[int(oid)][j] = (logits[idx, 0] > 0).cpu().numpy()
        net.reset_state(state)
    results = {}
    for oid in prompts:
        masks = np.stack([values[int(oid)][j] for j in range(len(rgb))])
        if masks.shape != rgb.shape[:3]:
            raise ValueError(masks.shape)
        detected = np.flatnonzero(masks.any((1, 2)))
        lost = np.flatnonzero(~masks.any((1, 2)))
        if len(detected):
            for j in lost:
                masks[j] = masks[detected[np.argmin(abs(detected - j))]]
        results[int(oid)] = (masks, lost.tolist())
    return results


def grown(old, new, q, *, reach=15, keep=0.8, share=0.5, behind_only=False):
    """Whether a subject tracked with one more click is still the same thing with a part added, a rider for example.

    It has to cover the old one, and what came on top touches it and stands at its distance. All are
    single frames, q the disparity in bytes. share is of the step from the subject to the scenery.
    With behind_only=True, the scenery reference uses pixels farther than the subject so nearer
    indoor clutter (e.g. tables) does not collapse the depth step.
    """
    part, rest = new & ~old, ~(new | old)
    if not old.any() or not part.any() or not rest.any() or (new & old).sum() < keep * old.sum():
        return False
    near = cv2.dilate(old.astype("uint8"), np.ones((2 * reach + 1,) * 2, "uint8")) > 0
    own, other = float(np.median(q[old])), float(np.median(q[part]))
    if behind_only:
        behind = rest & (q < min(own, other))
        far = float(np.median(q[behind])) if behind.sum() >= 64 else float(np.median(q[rest]))
    else:
        far = float(np.median(q[rest]))
    return bool((near & part).any()) and abs(other - own) <= share * abs(own - far)


def join_focus_object(net, work_dir, rgb, q, base_point, base_masks, base_lost, focus_xy):
    """Track an out-of-mask focus click with user-intent priority and temporal gating.

    Priority order when --focus lies outside the automatic subject:
    1. Track focus object (obj_id=1) and automatic object (obj_id=2) with separate SAM 2 memories.
    2. If the focus object is a reliable foreground entity contacting/near the auto subject across
       frames, return their union (avoiding single-ID memory conflict).
    3. If the focus object is a small disconnected part (e.g. a helmet separated from a scooter by
       the rider's torso), try a single-ID merged proposal and accept it only if temporally stable
       and free from background swallowing.
    4. If the focus object is a clear foreground object (not farther than the auto subject and not
       spanning distant background), prioritize the user-clicked focus object rather than silently
       falling back to a mistaken automatic subject.
    5. Otherwise reject (keeping background/bystander clicks out of the subject).
    """
    from .ff_subject_vote import spans_frame

    x, y = focus_xy
    n = len(rgb)
    max_lost = max(2, n // 5)
    tracked = track_multi(net, work_dir, rgb, {1: [[x, y]], 2: base_point})
    m_focus, lost_focus = tracked[1]
    m_auto, lost_auto = tracked[2]
    if len(lost_auto) > max(len(base_lost) + 2, max_lost):
        # Keep the clean base track if competition unexpectedly degraded it.
        m_auto, lost_auto = base_masks, base_lost
        m_focus, lost_focus = track_multi(net, work_dir, rgb, {1: [[x, y]]})[1]

    hit0 = bool(m_focus[0, y, x])
    part0, rest0 = m_focus[0] & ~m_auto[0], ~(m_focus[0] | m_auto[0])
    q_f = float(np.median(q[0][m_focus[0]])) if m_focus[0].any() else 0.0
    q_a = float(np.median(q[0][m_auto[0]])) if m_auto[0].any() else 0.0
    q_rest_all = float(np.median(q[0][rest0])) if rest0.any() else 0.0
    behind0 = rest0 & (q[0] < min(q_f, q_a))
    q_bg = float(np.median(q[0][behind0])) if behind0.sum() >= 64 else q_rest_all
    far_bg = bool(part0.any() and rest0.any() and float(np.median(q[0][part0])) < q_rest_all)
    bg_span = bool(far_bg and spans_frame(m_focus)) if m_focus.any() else False
    # Reject clicks that clearly lie behind the foreground subject (background or distant bystanders).
    behind_auto = bool(m_auto[0].any() and m_focus[0].any() and (q_a - q_f) > 0.5 * max(abs(q_a - q_bg), 10.0))
    focus_ok = hit0 and not bg_span and not behind_auto and len(lost_focus) <= max_lost
    first_ok = focus_ok and grown(m_auto[0], m_auto[0] | m_focus[0], q[0], behind_only=True)

    sample_ids = np.unique(np.linspace(0, n - 1, min(5, n)).round().astype(int))
    lost_f_set, lost_a_set = set(lost_focus), set(lost_auto)
    passed, checked = 0, 0
    if first_ok:
        for j in sample_ids:
            if int(j) in lost_f_set or int(j) in lost_a_set:
                continue
            checked += 1
            contained = m_auto[j].any() and (m_focus[j] & m_auto[j]).sum() >= 0.5 * m_auto[j].sum()
            if contained or grown(m_auto[j], m_auto[j] | m_focus[j], q[j], behind_only=True):
                passed += 1
    temporal_ok = first_ok and checked > 0 and passed >= max(1, (checked + 1) // 2)
    info = {
        "focus_mode": "separate",
        "focus_part_joined": bool(temporal_ok),
        "focus_action": "separate_union" if temporal_ok else "rejected",
        "focus_lost": len(lost_focus),
        "auto_lost": len(lost_auto),
        "focus_spans_frame": bg_span,
        "focus_consistent": [int(passed), int(checked)],
    }
    clicks = [*np.reshape(base_point, (-1, 2)).tolist(), [x, y]]
    if temporal_ok:
        combined = m_focus | m_auto
        combined_lost = sorted(lost_f_set & lost_a_set)
        return clicks, combined, combined_lost, info

    # Fallback 1: small disconnected part (e.g. helmet on a rider) -> try single-ID merged proposal
    # only if temporally reliable and free from background swallowing.
    area_f0 = float(m_focus[0].mean()) if m_focus[0].any() else 0.0
    if focus_ok and area_f0 < 0.02:
        merged, lost_m = track_multi(net, work_dir, rgb, {1: clicks})[1]
        m_ok = (
            bool(merged[0, y, x])
            and len(lost_m) <= max(1, n // 10)
            and float(merged.mean()) < 0.75
            and not spans_frame(merged)
            and grown(base_masks[0], merged[0], q[0], behind_only=True)
        )
        if m_ok:
            lost_m_set = set(lost_m)
            mp, mc = 0, 0
            for j in sample_ids:
                if int(j) in lost_m_set or int(j) in set(base_lost):
                    continue
                mc += 1
                if (merged[j] & base_masks[j]).sum() >= 0.5 * max(1, base_masks[j].sum()):
                    mp += 1
            if mc > 0 and mp >= max(1, (mc + 1) // 2):
                info.update(
                    focus_part_joined=True,
                    focus_action="merged_fallback",
                    merged_lost=len(lost_m),
                    focus_consistent=[int(mp), int(mc)],
                )
                return clicks, merged, lost_m, info

    # Fallback 2: user explicitly clicked a clear foreground subject (nearer than or at the auto
    # subject's depth and clearly in front of the background) when auto picked a wrong/distant object.
    if focus_ok and area_f0 >= 0.002 and area_f0 < 0.85 and q_f >= q_a - 2.0 and q_f > q_bg + 5.0:
        info.update(focus_part_joined=True, focus_action="focus_priority")
        return [[x, y]], m_focus, lost_focus, info

    return base_point, base_masks, base_lost, info


def track_subject(
    rgb, q, roi, work_dir, *, point, subject, dino_repo, dino_checkpoint, sam_bundle, sam_checkpoint,
    open_gaps=False, focus=None, separate_focus=False,
):
    """Select a prompt once, then track with a single SAM2 predictor for this clip.

    With open_gaps, a wheel or similar opening found in one frame is opened in the
    others too. See ff_track_openings.

    focus, in pixels of the first frame, is where the lens will focus. If it lies beside the
    subject, on a rider when the motorcycle was chosen, both are tracked as one.
    With separate_focus, an out-of-mask focus click is tracked as a separate SAM 2 object
    and gated across frames before joining, avoiding single-object memory collapse.
    """
    automatic = point is None
    point = select_point(
        rgb, q, roi, point, subject, dino_repo=dino_repo, dino_checkpoint=dino_checkpoint
    )
    torch.cuda.empty_cache()
    instance = sammodel(bundle=sam_bundle, checkpoint=sam_checkpoint)
    test_pair = subject == "linked" and automatic and len(point) > 1

    def run(model, prompt):
        try:
            return track(model, work_dir, rgb, prompt)
        except ValueError as error:
            if not test_pair or str(error)!="No detected subject in any frame":
                raise
            return np.zeros(rgb.shape[:3], dtype=bool), list(range(len(rgb)))

    masks, lost = run(instance, point)
    gate = None
    if subject == "conservative" and automatic and len(point) > 1:
        from .ff_semantic_seed import consistent_support

        single, missed = track(instance, work_dir, rgb, point[0])
        gate = consistent_support(single, masks, missed, lost)
        if not gate["use_expanded"]:
            point, masks, lost = point[0], single, missed
    if test_pair:
        from .ff_subject_vote import resolve

        single, missed = run(instance, point[0])
        if not masks.any() and not single.any():
            raise ValueError("No detected subject in any frame")

        def encoder():
            return image_encoder("cpu", repo=dino_repo, checkpoint=dino_checkpoint)

        masks, lost, gate = resolve(rgb, single, masks, missed, lost, encoder, roi=roi)
        if not gate["use_expanded"]:
            point = point[0]
    if focus is not None:
        x, y = (min(max(int(v), 0), n - 1) for v, n in zip(focus, masks.shape[:0:-1]))
        if not masks[0, y, x]:
            if separate_focus:
                point, masks, lost, f_info = join_focus_object(
                    instance, work_dir, rgb, q, point, masks, lost, (x, y)
                )
                gate = {**(gate or {}), **f_info}
            else:
                clicks = [*np.reshape(point, (-1, 2)).tolist(), [x, y]]
                larger, missed = run(instance, clicks)
                joined = bool(larger[0, y, x]) and grown(masks[0], larger[0], q[0])
                if joined:
                    point, masks, lost = clicks, larger, missed
                gate = {**(gate or {}), "focus_part_joined": joined}
    if open_gaps:
        from .ff_track_openings import reopen

        with torch.inference_mode():
            masks, frames = reopen(instance, work_dir, rgb, masks, q)
        gate = {**(gate or {}), "opened_from": frames}
    del instance
    torch.cuda.empty_cache()
    return point, masks, lost, gate
