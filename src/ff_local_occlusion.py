"""Keep the general near surface when a motion occluder appears elsewhere.

Join complete camera-space columns before projection. A column retains
its own covariance, depth, texture and incoming coverage on every sheet.
No focal command, target image or temporal RGB blend is used to select it.
"""

import torch
import torch.nn.functional as F

from .ff_gs_scene import LocalGS, Sheet


def ownership(motion, track=None):
    """Extent of the observed occluder plus an interpolation collar.

    In the more conservative variant the motion-specific path also owns
    the subject and its neighborhood, leaving only the exterior eligible
    for the general near model.
    """
    if motion.blocker is None or motion.blocker_axes is None:
        raise ValueError("No accepted motion layer")
    matte = motion.blocker[0][3]
    selected = F.max_pool2d((matte > 0).float()[None, None], 7, 1, 3)[0, 0] > 0
    if track is not None:
        mask = torch.as_tensor(track, device=matte.device)
        if mask.shape != matte.shape:
            raise ValueError("Misaligned subject")
        near = F.max_pool2d(mask.float()[None, None], (1, 65), 1, (0, 32))
        selected |= F.max_pool2d(near, (65, 1), 1, (32, 0))[0, 0] > 0
    return selected


def compose_layers(general, motion, active):
    """Each selected column retains its own center-ray reconstruction."""
    if general.blocker is None or motion.blocker is None:
        raise ValueError("Both reconstructions must contain a near sheet")
    if general.middle is not None or motion.middle is not None:
        raise ValueError("Expected original three-sheet reconstructions")
    if general.filtered != motion.filtered or active.dtype != torch.bool:
        raise ValueError("Inconsistent filtering or selection")
    flat = active.flatten()

    def choose(a, b):
        if a.disparity.shape != active.shape or b.disparity.shape != active.shape:
            raise ValueError("Only join sheets at registered sensor locations")
        return Sheet(
            torch.where(flat[:, None], b.mean, a.mean),
            torch.where(flat[:, None, None], b.covariance, a.covariance),
            torch.where(flat, b.density, a.density),
            torch.where(active[None], b.texture, a.texture),
            torch.where(active, b.disparity, a.disparity),
        )

    return LocalGS(
        choose(general.front, motion.front),
        choose(general.rear, motion.rear),
        choose(general.blocker, motion.blocker),
        filtered=general.filtered,
    )
