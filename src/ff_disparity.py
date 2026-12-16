"""Map normalized disparity control to a positive two-surface camera representation."""

import numpy as np

from .ovg_connected_depth import DIRECTIONS, edge_slices


def disparity_surfaces(fields, disparity, focus, max_radius, lens_px, mask, subject_radius=0.5):
    """The signed front CoC in pixels is max_radius*(disparity-focus), except on protected pixels.

    Both depths are in an arbitrary, common positive gauge. Retain the learned
    rear/front depth ratio and rear colour. Neither depth is a metric estimate.
    """
    if (
        not np.isfinite([focus, max_radius, lens_px]).all()
        or min(max_radius, lens_px) <= 0
        or not 0 <= focus <= 1
    ):
        raise ValueError("Invalid disparity control")
    q = np.asarray(disparity, dtype=np.float32)
    if (
        q.shape != fields["z"].shape
        or mask.shape != q.shape
        or mask.dtype != bool
        or not np.isfinite(q).all()
        or q.min() < 0
        or q.max() > 1
    ):
        raise ValueError("Expected normalized disparity and mask on the rendered grid")
    delta = (q - focus) * max_radius
    if subject_radius is not None:
        if not np.isfinite(subject_radius) or subject_radius < 0:
            raise ValueError("Invalid subject radius")
        delta[mask] = np.clip(delta[mask], -subject_radius, subject_radius)
    anchor = max_radius * (1.0 + focus)
    rho = (anchor + delta) / lens_px
    front = 1.0 / rho
    back = front * np.maximum(1.0, fields["z2"] / fields["z"])
    tears = fields["tears"].copy()
    for i, d in enumerate(DIRECTIONS):
        a, b = edge_slices(*d)
        tears[i][a] |= (mask[a] != mask[b]) | (np.maximum(rho[a], rho[b]) > 1.03 * np.minimum(rho[a], rho[b]))
    return dict(fields, z=front, z2=back, tears=tears), float(lens_px / anchor)
