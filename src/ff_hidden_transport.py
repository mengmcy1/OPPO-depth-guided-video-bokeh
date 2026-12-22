"""One-step input-view gradients and a transported far-surface cache.

A two-translation model is exact for a rectified camera and two frontoparallel
planes. In real data it is a checkable *local approximation*, not an estimate
of a global metric camera. We do not train on the evaluation view.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .ff_aperture_visibility import intersections, projection, reduce_hits


def translate(near_shift, far_shift, near, far):
    """x' = x + b(1-d)+c, for d measured in relative inverse depth."""
    if near - far <= 0.04:
        raise ValueError("Insufficient disparity baseline")
    baseline = (far_shift - near_shift) / (near - far)
    offset = near_shift - baseline * (1.0 - near)
    return baseline, offset


def transport(img, flow):
    """Sample CHW image at current pixel plus current-to-source displacement."""
    _, h, w = img.shape
    y, x = torch.meshgrid(
        torch.arange(h, device=img.device), torch.arange(w, device=img.device), indexing="ij"
    )
    grid = torch.stack((x, y), -1).float() + 0.5 + flow
    grid = grid * img.new_tensor([2.0 / w, 2.0 / h]) - 1.0
    return F.grid_sample(img[None], grid[None], align_corners=False)[0]


def backward_inputs(bank, points, offsets, images, reliable, *, damping=0.15):
    """Differentiate frozen input-view residuals w.r.t. hidden RGB only.

    Return a damped, normalized step plus the set of points observed in the
    inputs. The support is fixed at the initial projection. The radiance
    step cannot update a point which contributes at the pinhole.
    """
    cloud = bank.cloud
    cx = cloud.rgba
    # A far sample hidden behind a fully opaque pixel can change without
    # redistributing the center color. Exclude its transparent collar.
    hidden = cloud.extra & (cx[:, 3] > 0.999) & (bank.alpha.flatten()[cloud.ids] >= 1.0)
    obj = bank.alpha.new_zeros(bank.alpha.shape)
    if not len(points):
        return cx, obj, {"valid": 0, "initial": None, "updated": None}
    if len(images) != len(points) or images.shape[1:] != (cloud.height, cloud.width, 3):
        raise ValueError("Invalid input camera batch")
    with torch.no_grad():
        _, _, meta = projection(cloud, points, 1.0, offset=offsets)
        hits = intersections(cloud, meta)
        empty = torch.zeros_like(images)
        mask = hidden.float()
        encoded = torch.stack([mask, mask, mask, cx[:, 3]], 1)
        visible = reduce_hits(hits, cloud.disparity, encoded, empty)[..., 0]
        weight = (visible > 0.85).float() * reliable
    with torch.enable_grad():
        color = cx[:, :3].detach().clone().requires_grad_(True)
        field = torch.cat([color, cx[:, 3:]], 1)
        photo = reduce_hits(hits, cloud.disparity, field, empty)
        # Reject unexplained outliers only by smooth influence, independent of GT.
        error = photo - images
        robust = weight / (1.0 + error.square().mean(-1).detach() / 0.18**2)
        mse = (robust[..., None] * error.square()).sum() * 0.5
        grad = torch.autograd.grad(mse, color, retain_graph=True)[0]
        mass = torch.autograd.grad((robust[..., None] * photo).sum(), color)[0][:, 0]
    with torch.no_grad():
        support = hidden & (mass > 1.0e-6)
        step = grad / (mass[:, None] + damping)
        adjusted = cx.clone()
        adjusted[support, :3] = (color - step).clamp(0.0, 1.0)[support]
        obj.view(-1)[cloud.ids[support]] = mass[support]
        new = reduce_hits(hits, cloud.disparity, adjusted, empty)

        def value(pred):
            return float((((pred - images) ** 2).mean(-1) * weight).sum() / weight.sum().clamp_min(1.0))

        return adjusted, obj, dict(valid=int((weight > 0).sum()), initial=value(photo), updated=value(new))


def hidden_rgb(bank, plate, adjusted, support):
    """Map the updated hidden point features back to the same source addresses."""
    out = plate.contiguous().clone().flatten(1)
    use = bank.cloud.extra & (bank.cloud.rgba[:, 3] > 0.999) & (bank.alpha.flatten()[bank.cloud.ids] >= 1.0)
    ids = bank.cloud.ids[use]
    out[:, ids] = adjusted[use, :3].T
    out = out.view_as(plate)
    return torch.where(support[None] > 0, out, plate)


@dataclass
class History:
    color: torch.Tensor
    disparity: torch.Tensor
    confidence: torch.Tensor
    age: torch.Tensor


def carry(previous, observed, far, clean, eligible, backflow, *, confidence=1.0, ttl=12):
    """Transport far points to the present view. Use actual observations to reset.

    Retain an occluded point only in a requested band, at most ttl steps, and
    only while its current estimated depth agrees. No rendered frame is reused.
    """
    if previous is None:
        return History(observed, far, clean.float(), torch.zeros_like(far))
    w = previous.confidence
    data = torch.cat(
        [previous.color * w, (w * previous.disparity)[None], (w * previous.age)[None], w[None]], 0
    )
    advected = transport(data, backflow)
    mass = advected[5]
    rgb = advected[:3] / mass.clamp_min(1.0e-6)
    d, age = advected[3:5] / mass.clamp_min(1.0e-6)
    age = age + 1
    valid = (mass > 0.12) & (age <= ttl) & eligible & ((d - far).abs() < 0.10)
    saved = valid * mass * 0.96 * confidence
    return History(
        torch.where(clean, observed, rgb),
        torch.where(clean, far, d),
        torch.where(clean, 1.0, saved),
        torch.where(clean, 0.0, age),
    )


def fill_from_history(history, plate, alpha, *, maximum_age=12):
    use = (alpha >= 1.0) & (history.age > 0.5) & (history.age <= maximum_age)
    weight = history.confidence * use
    return torch.lerp(plate, history.color, weight), weight
