"""Optional positive-point SAM2 track and robust subject-depth correction."""

from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage

from src.mask_layers import harmonic


@torch.inference_mode()
def subject_track(folder, clip, point, weights, tmp):
    from sam2.build_sam import build_sam2_video_predictor

    a, b, w, h = clip["roi"]
    xy = np.array([[point[0] * (w - 1), point[1] * (h - 1)]], np.float32)
    net = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_l.yaml", str(weights), device="cuda", apply_postprocessing=False
    )
    masks = {}
    tmp.mkdir()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(clip["count"]):
            im = np.load(folder / "inputs" / f"{i:06}.npy")
            assert cv2.imwrite(
                str(Path(tmp) / f"{i:06}.jpg"), im[b : b + h, a : a + w, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 98]
            )
        state = net.init_state(tmp, offload_video_to_cpu=True)
        net.add_new_points_or_box(state, frame_idx=0, obj_id=1, points=xy, labels=np.ones(1, np.int32))
        for i, _, logits in net.propagate_in_video(state):
            mask = np.zeros(im.shape[:2], bool)
            mask[b : b + h, a : a + w] = (logits[0, 0] > 0).cpu().numpy()
            masks[i] = mask
        del state, net
    return masks


def stabilize(fields, mask, subject_coc=None):
    """Reject extreme depth outliers only inside the tracked subject."""
    z = fields["z"]
    interior = ndimage.distance_transform_edt(mask) > 3
    if interior.sum() < 32:
        return fields, None, 0
    rho = 1 / z
    mid = np.median(rho[interior])
    mad = np.median(np.abs(rho[interior] - mid))
    limit = max(4 * 1.4826 * mad, 0.12 * mid)
    good = mask & (np.abs(rho - mid) <= limit)
    bad = mask & ~good
    if good.sum() < 0.5 * mask.sum():
        return fields, None, 0
    cleaned = z.copy()
    if bad.any():
        fill = harmonic(rho, bad, good)
        cleaned[bad] = 1 / np.where(np.isfinite(fill[bad]) & (fill[bad] > 0), fill[bad], mid)
    if subject_coc is not None:
        # User-controlled compression of the subject's depth extent. Use a
        # fixed 50mm f/1.4 reference so geometry is independent of refocusing.
        span = subject_coc / (fields["K"][0, 0] * 0.025 / 1.4)
        cleaned[mask] = 1 / np.clip(1 / cleaned[mask], mid - span, mid + span)
    tears = fields["tears"].copy()
    from src.ovg_connected_depth import DIRECTIONS, edge_slices

    for i, d in enumerate(DIRECTIONS):
        a, b = edge_slices(*d)
        tears[i][a] |= mask[a] != mask[b]
    return (
        dict(fields, z=cleaned, z2=np.maximum(cleaned, fields["z2"]), tears=tears),
        float(1 / mid),
        int((cleaned != z).sum()),
    )
