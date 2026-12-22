"""Require independent motion on opposite sides of an untracked depth step.

All decisions precede lens integration. Failure to establish motion gives an
abstention, not a negative depth label. Intended for a moving video camera.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .ff_aperture_axes import context, reproject
from .ff_defocus import box, smooth
from .ff_sparse_pupil import assemble, compose, directions
from .ff_step_layers import extend


def motion_weight(prop, height, pairs):
    """Two independent reciprocal matches, measured in native image pixels."""
    if pairs.ndim != 5 or pairs.shape[1] != 2 or pairs.shape[-1] != 2 or len(pairs) < 2:
        raise ValueError("Expected [N,2,H,W,2] paired observations")
    n, _, h, w, _ = pairs.shape
    f, b = pairs.unbind(1)
    y, x = torch.meshgrid(torch.arange(h, device=f.device), torch.arange(w, device=f.device), indexing="ij")
    pos = torch.stack([x, y], -1).float() + 0.5 + f
    grid = pos * f.new_tensor([2.0 / w, 2.0 / h]) - 1.0
    in_view = (grid.abs() < 0.998).all(-1)[:, None]
    v = f.permute(0, 3, 1, 2)
    back = F.grid_sample(b.permute(0, 3, 1, 2), grid, align_corners=False)
    reliable = in_view & ((v + back).square().sum(1, keepdim=True) < 2.25)
    alpha = prop.mattes["net"]
    back = prop.far_seed & (alpha < 0.02)
    front = (alpha > 0.98) & (prop.distance >= 1.5) & ((prop.near - height).abs() < 1.1)
    front = front & (prop.envelope > 0)
    stats = torch.cat((torch.ones_like(v[:, :1]), v, v.square().sum(1, keepdim=True)), 1)

    def fit(mask):
        mean = box(stats * (mask & reliable), 21)
        support = mean[:, :1]
        velocity = mean[:, 1:3] / support.clamp_min(1.0e-5)
        var = (mean[:, 3:] / support.clamp_min(1.0e-5) - velocity.square().sum(1, keepdim=True)).clamp_min(
            0.0
        )
        return velocity, var, smooth((support - 0.04) / 0.12)

    fg, fg_var, a = fit(front)
    bg, bg_var, b = fit(back)
    separation = (fg - bg).norm(dim=1, keepdim=True)
    evidence = smooth((separation - 1.0 - (fg_var + bg_var).sqrt()) / 2.0) * a * b
    # A single wrong match is common on a thin occluder. Propagate the
    # second best response on the actual step after averaging along it.
    votes = evidence.topk(2, dim=0).values[1:2]
    site = prop.edge.float()
    score = box(votes * site, 9) / box(site, 9).clamp_min(1.0e-6)
    _, ids = extend(prop.edge[0, 0].cpu().numpy())
    index = torch.as_tensor(ids, device=score.device, dtype=torch.long)
    return smooth((score[0, 0].flatten()[index] - 0.15) / 0.55)[None, None]


@dataclass
class Patch:
    roi: tuple
    bank: object
    plate: torch.Tensor
    active: torch.Tensor
    gauge: float

    def paint(self, disk, radius, focus, *, axes=None, volume=True, collapse=False, pin=False):
        bank = self.bank
        if axes is not None:
            bank = reproject(bank, axes(context(bank, self.plate)), volume=volume, flat_surgery=collapse)

        def render(unit, r):
            return compose(bank, {"plate": self.plate}, unit, r, focus + self.gauge, compare=False, chunk=4)[
                "plate"
            ]

        if pin:
            center = render(disk[:1], 0.0)
            error = (center - bank.raw.permute(1, 2, 0)).abs().max()
            if error > 2.0e-6:
                raise ValueError(f"Pinhole changed by {float(error)}")
        return render(disk, radius)


def targeted(block, disk, radius, focus, *, chunk=8):
    """Render only the support of the fixed-footprint correction.

    Preserve the full source for the texture prefilter. A projected point
    can only matter if its center lies within the pupil shift plus its
    kernel support of a requested pixel. This path is for canonical banks,
    never for an arbitrary learned covariance or a nonparallel camera.
    """
    import cv2

    from .ff_aperture_visibility import Cloud, intersections, projection, reduce_hits

    bank = block.bank
    if not 0.0 <= radius <= bank.maximum + 1.0e-5:
        raise ValueError("Lens exceeds the allocated step")
    focus = focus + block.gauge
    src = bank.cloud
    h, w = src.height, src.width
    active = block.active > 0
    keep = active.flatten().nonzero().flatten()
    if not len(keep):
        return bank.raw.permute(1, 2, 0)
    dist = cv2.distanceTransform((~active).cpu().numpy().astype("uint8"), cv2.DIST_C, 3)
    distance = torch.as_tensor(dist, device=active.device).flatten()[src.ids]
    span = float(disk.abs().max()) * radius
    # For d at the default axes, transverse sigma=.35 px and depth
    # sigma=.025*exp(-2.5). Allow a conservative margin at every pupil.
    within = distance <= (src.disparity - focus).abs() * span + 2.0 + 0.01 * span
    ids = within.nonzero().flatten()
    reduced = Cloud(
        *(
            field[ids]
            for field in (src.centers, src.covars, src.density, src.rgba, src.disparity, src.ids, src.extra)
        ),
        h,
        w,
    )
    fields = torch.stack([bank.near, bank.far])
    color = bank.features(block.plate, (fields - focus) * radius, len(disk))[ids]
    ranks = torch.full((h * w,), -1, device=keep.device, dtype=torch.long)
    ranks[keep] = torch.arange(len(keep), device=keep.device)
    xy = torch.stack([keep % w, keep // w], 1).float() + 0.5
    depth = bank.depth.flatten()[keep] - focus
    outputs = []
    for unit in disk.split(chunk):
        points = unit * radius
        uv = xy[None] + points[:, None] * depth[None, :, None]
        coords = uv * uv.new_tensor([2.0 / w, 2.0 / h]) - 1.0
        empty = F.grid_sample(
            bank.raw[None].expand(len(points), -1, -1, -1),
            coords[:, None],
            align_corners=False,
            padding_mode="border",
        ).permute(0, 2, 3, 1)
        _, _, meta = projection(reduced, points, focus, metadata_only=True)
        records = intersections(reduced, meta, address=ranks, count=len(keep))
        outputs.append(reduce_hits(records, reduced.disparity, color, empty))
    image = bank.raw.permute(1, 2, 0).contiguous().clone()
    image.view(-1, 3)[keep] = torch.cat(outputs).mean(0)[0]
    return image


def patch(prop, height, motion, disk, *, maximum):
    """Crop to a padded active rectangle. Reuse for any focus in [0,1]."""
    area = (prop.support * motion)[0, 0]
    y, x = torch.where(area > 0)
    if not len(x):
        return None
    radius = prop.radius
    h, w = area.shape
    reach = torch.maximum(prop.near.abs(), prop.far.abs()).maximum(height.abs())
    # Include maximal lens shift at either end of the pull, filter and stencil.
    pad = int((reach.max() / radius + 1.0) * maximum) + 18
    roi = (
        slice(max(0, int(y.min()) - pad), min(h, int(y.max()) + pad + 1)),
        slice(max(0, int(x.min()) - pad), min(w, int(x.max()) + pad + 1)),
    )

    def cut(t):
        return t[0, 0][roi]

    near, far, depth = [1.0 + cut(v) / radius for v in (prop.near, prop.far, height)]
    # Parallel cameras permit a single additive inverse-depth gauge. Shift
    # focus by the same amount so all projected offsets are unchanged.
    gauge = max(0.0, -1.8 - min(float(z.min()) for z in (near, far, depth)))
    alpha = cut(prop.mattes["net"])
    raw, plate = [t[0, :, roi[0], roi[1]] for t in (prop.rgb, prop.plate)]
    extent = cut(prop.envelope) > 0.0
    spawn = cut(prop.distance) <= cut(prop.jump) * maximum / radius + 3.0
    bank = assemble(
        near + gauge,
        far + gauge,
        alpha,
        raw,
        plate,
        depth + gauge,
        maximum,
        directions(disk),
        extent=extent,
        spawn=spawn,
    )
    return Patch(roi, bank, plate, area[roi], gauge)
