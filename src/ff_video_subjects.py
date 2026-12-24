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


def select_point(rgb, q, roi, point=None, subject="motion", *, dino_repo=None, dino_checkpoint=None):
    x, y, w, h = roi
    if point is not None:
        if not all(0 <= c <= 1 for c in point):
            raise ValueError("Expected normalized --point coordinates")
        return [x + round((w - 1) * point[0]), y + round((h - 1) * point[1])]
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


def track_subject(
    rgb, q, roi, work_dir, *, point, subject, dino_repo, dino_checkpoint, sam_bundle, sam_checkpoint, open_gaps=False
):
    """Select a prompt once, then track with a single SAM2 predictor for this clip.

    With open_gaps, a wheel or similar opening found in one frame is opened in the
    others too. See ff_track_openings.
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
    if open_gaps:
        from .ff_track_openings import reopen

        with torch.inference_mode():
            masks, frames = reopen(instance, work_dir, rgb, masks, q)
        gate = {**(gate or {}), "opened_from": frames}
    del instance
    torch.cuda.empty_cache()
    return point, masks, lost, gate
