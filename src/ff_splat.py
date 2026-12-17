"""Build reusable front and rear 3D Gaussians without per-frame fitting."""

from dataclasses import dataclass, replace

import torch
from torch.nn import functional as F

from .aperture_renderer import GaussianScene, aperture_disk
from .layered_aperture import pixel_layer
from .ovg_connected_depth import subdivide
from .ovg_optics import raster


@dataclass
class LayeredFrame:
    front: GaussianScene
    rear: GaussianScene
    rgb: torch.Tensor
    front_depth: torch.Tensor
    back_depth: torch.Tensor
    back_rgb: torch.Tensor
    K: torch.Tensor


def build_frame(rgb, k, z, z2, color, tear, subdivisions=5, *, refine_depth=None):
    """All quantities in target-camera coordinates, linear light and axial metres."""
    if not torch.isfinite(z).all() or not torch.isfinite(z2).all() or (z <= 0).any() or (z2 < z).any():
        raise ValueError("Both surfaces must be finite and ordered")
    eye = torch.eye(4, device=k.device, dtype=k.dtype)
    if subdivisions == 5 and refine_depth is not None:
        fine = refine_depth(z, tear)
    elif subdivisions == 5:
        r, _, _ = subdivide(z.reciprocal().cpu().numpy(), tear)
        sub = 1 / r
        sub[..., 2, 2] = z.cpu().numpy()
        fine = k.new_tensor(sub.transpose(0, 2, 1, 3).reshape(z.shape[0] * 5, z.shape[1] * 5))
    else:
        fine = None
    front = pixel_layer(rgb, z, k, eye, subdivisions=subdivisions, subpixel_depth=fine)
    rear = pixel_layer(color, z2, k, eye, subdivisions=1, layer_id=1)
    return LayeredFrame(front, rear, rgb, z, z2, color, k)


def fill_rays(frame, focus, offsets):
    """Non-opaque rear splats use a local rear-depth lookup at residual holes."""
    k, rgb, depth = frame.K, frame.back_rgb, frame.back_depth
    h, w = depth.shape
    y, x = torch.meshgrid(torch.arange(h, device=k.device), torch.arange(w, device=k.device), indexing="ij")
    pos = torch.stack((x, y), -1) + 0.5
    d = (depth.reciprocal() - 1 / float(focus))[..., None] * k.diag()[:2]
    coords = pos + offsets[:, None, None, :] * d
    grid = 2 * coords / k.new_tensor([w, h]) - 1
    return F.grid_sample(
        rgb.permute(2, 0, 1)[None].expand(len(offsets), -1, -1, -1),
        grid,
        align_corners=False,
        padding_mode="border",
    ).permute(0, 2, 3, 1)


def relative_focus_weight(front, rear, focus):
    """A single continuous mixing coefficient estimated solely from geometry.

    The clipped distance along each inverse-depth interval is regressed on
    interval length, through the origin. Tiny gaps receive little leverage.
    This is a radiance fallback heuristic, not an optical visibility law.
    """
    rho = front.reciprocal()
    separation = (rho - rear.reciprocal()).clamp_min(0.0)
    shift = torch.minimum((rho - 1.0 / float(focus)).clamp_min(0.0), separation)
    ratio = (separation * shift).sum() / separation.square().sum().clamp_min(1e-12)
    return ratio.square() * (3.0 - 2.0 * ratio)


def in_focus(depth, focus, lens_px):
    """Unit support at the focal plane, zero for radius >= one native pixel."""
    y = ((depth.reciprocal() - 1.0 / float(focus)).abs() * lens_px).clamp(0, 1)
    return (1 - y).square() * (1 + 2 * y)


def integrate(
    frame,
    focus,
    stop,
    samples=64,
    focal_length=0.05,
    *,
    diagnostics=False,
    gate_focus=False,
    relative=False,
    focus_visibility=False,
    silhouette=None,
    pupil_offsets=None,
    front_raster=None,
    export_layers=False,
    inspect_rays=None,
):
    """Integrate through one pupil. A closed aperture has exactly zero rear weight."""
    if focus <= 0 or stop <= 0 or focal_length <= 0 or samples < 1:
        raise ValueError("Expected positive focus, f-number, focal length and ray count")
    h, w = frame.back_depth.shape
    k = frame.K
    if pupil_offsets is None:
        offsets = aperture_disk(samples, focal_length / (2 * stop), device=k.device, dtype=k.dtype)
    else:
        if pupil_offsets.shape != (samples, 2):
            raise ValueError("Expected one pupil offset per sample")
        offsets = pupil_offsets
    front = frame.front
    if focus_visibility:
        lens_px = k[0, 0] * focal_length / (2 * stop)
        sharp = in_focus(front.means[:, 2], focus, lens_px)
        front = replace(front, colors=torch.cat((front.colors, sharp[:, None]), 1))
    project_front = raster if front_raster is None else front_raster
    v, cover = project_front(front, k, focus, offsets, h, w, return_alpha=True)
    if focus_visibility:
        # The fourth channel traverses precisely the same depth sort and alpha
        # weights as linear RGB. Disoccluded sub-rays do not endorse a sharp pixel.
        support = v[..., 3].amin(0).clamp(0, 1)
        v = v[..., :3]

    back = raster(frame.rear, k, focus, offsets, h, w, background=fill_rays(frame, focus, offsets))
    # Match the H1g continuous centre convention. At f/2 with K64 even
    # the nearest nonzero sample has a gate of one.
    u = (offsets.norm(dim=-1) / (focal_length / 4 * (0.5 / 32) ** 0.5)).clamp(0, 1)
    gate = (u * u * (3 - 2 * u))[:, None, None, None]
    t = 1 - cover[..., None]
    ref = v + t * frame.rgb
    composite = ref + t * gate * (back - frame.rgb)

    def average(y):
        return sum(part.clamp(0, 1).sum(0) for part in y.split(4)) / samples

    result = {}
    if export_layers:
        # Preserve the unguided aperture integral for paired compositing studies.
        result["before_silhouette"] = average(composite)
        result["rear_image"] = average(back)
    if silhouette is not None:
        from .ff_matte import apply_silhouette

        if diagnostics:
            result["unmodified"] = average(composite)
            ungated = replace(silhouette, confidence=silhouette.support)
            result["ungated"] = average(apply_silhouette(composite, back, gate, ungated))
        composite = apply_silhouette(composite, back, gate, silhouette)
    result["layers"] = average(composite)
    if inspect_rays is not None:
        inspect_rays(composite, offsets, focal_length / (2 * stop))
    if focus_visibility:
        # Do not inject any new light at a closed pupil, even at K=1.
        result["center_support"] = in_focus(frame.front_depth, focus, lens_px) * gate.amax()
        result["common_support"] = result["center_support"] * support
    if relative:
        weight = relative_focus_weight(frame.front_depth, frame.back_depth, focus)
        result["relative"] = torch.lerp(average(ref), result["layers"], weight)
        result["rear_fraction"] = weight
    if gate_focus:
        # Keep the input radiance in focus and turn on the predicted rear
        # contribution smoothly as the front circle reaches one pixel.
        spread = k[0, 0] * focal_length / (2 * stop) * (frame.front_depth.reciprocal() - 1 / float(focus)).abs()
        y = spread.clamp(0, 1)
        d = (y.square() * (3 - 2 * y))[None, ..., None]
        result["gated"] = average(ref + d * t * gate * (back - frame.rgb))
    if diagnostics:
        result.update(plate=average(ref), visible=average(v), weight=(t * gate).mean(0)[..., 0])
    return result
