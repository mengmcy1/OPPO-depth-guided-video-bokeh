"""Experimental sparse, surface-normalized Gaussian compositing.

The shape/density of a sampling kernel and the opacity of a surface are
separate. Use a single projection/sort for the cloud, then group hits by
depth per ray. This is a reference implementation, not a CUDA speed claim.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .ff_optical_gs import bounded_sheet, pull_views


@dataclass
class Cloud:
    centers: torch.Tensor
    covars: torch.Tensor
    density: torch.Tensor
    rgba: torch.Tensor  # premultiplied RGB and physical surface coverage
    disparity: torch.Tensor
    ids: torch.Tensor  # source grid position
    extra: torch.Tensor
    height: int
    width: int


def envelope(alpha, near, far, maximum, margin=1.5):
    """Conservative union of disocclusions over a circular aperture.

    With parallel lens cameras, focus adds the same translation to all
    points. A far sample can escape a locally parallel nearer opaque sheet
    if its distance to an opening is at most maximum*|d_near-d_far|.
    Mixed source pixels need both surfaces even at the pinhole.
    """
    if maximum < 0 or near.shape != far.shape or alpha.shape != near.shape:
        raise ValueError("Invalid aperture envelope")
    solid = alpha >= 1.0
    visible = alpha > 0.0

    def dist(x):
        raw = x.detach().cpu().numpy().astype("uint8")
        return torch.as_tensor(
            cv2.distanceTransform(raw, cv2.DIST_L2, cv2.DIST_MASK_PRECISE), device=alpha.device
        )

    within = dist(solid) <= maximum * (near - far).clamp_min(0.0) + margin
    # A narrow transparent collar supplies zero-coverage samples for
    # interpolation of the foreground silhouette. It counts in the budget.
    collar = dist(~visible) <= margin
    return visible | collar, (~solid) | within


def pack(sheets):
    """Each tuple is (disparity, premultiplied RGBA, keep, extra, axes)."""
    groups = []
    for d, rgba, keep, extra, axes in sheets:
        h, w = d.shape
        if rgba.shape != (4, h, w) or keep.shape != (h, w) or keep.dtype != torch.bool:
            raise ValueError("Inconsistent sheet")
        if axes is None:
            axes = d.new_zeros(6, h, w)
            axes[5] = -1.0
        center, _, _, density, cov = bounded_sheet(d, axes)
        ids = keep.flatten().nonzero().flatten()
        groups.append(
            (
                center[ids],
                cov[ids],
                density[ids],
                rgba.flatten(1).T[ids],
                d.flatten()[ids],
                ids,
                extra.flatten()[ids],
            )
        )
    return Cloud(*(torch.cat(items, 0) for items in zip(*groups, strict=True)), h, w)


def two_planes(near, far, alpha, fg, back, maximum, *, selection="sparse", margin=1.5):
    """Compact a pair into one list. Keep full mixed coverage even without fill."""
    close = alpha >= 0.5
    if selection == "visible":
        first, second = alpha > 0, alpha < 1
    elif selection == "full":
        first = second = torch.ones_like(close)
    elif selection == "sparse":
        first, second = envelope(alpha, near, far, maximum, margin)
    else:
        raise ValueError(selection)
    return pack(
        [
            (near, torch.cat((fg, alpha[None])), first, ~close, None),
            (far, torch.cat((back, torch.ones_like(alpha[None]))), second, close, None),
        ]
    )


def projection(cloud, points, focus, opacity=None, *, offset=None, metadata_only=False):
    """Collect the exact same gsplat records as the legacy aperture camera."""
    from gsplat import rasterization

    w, h = cloud.width, cloud.height
    view = torch.eye(4, device=points.device)[None].repeat(len(points), 1, 1)
    view[:, :2, 3] = -points / w
    k = torch.eye(3, device=points.device)[None].repeat(len(points), 1, 1)
    k[:, 0, 0] = k[:, 1, 1] = w
    k[:, :2, 2] = points.new_tensor([w / 2, h / 2]) + points * (2.0 + focus)
    if offset is not None:
        if offset.shape != points.shape:
            raise ValueError("Expected a per-view image translation")
        k[:, :2, 2] += offset
    density = cloud.density if opacity is None else torch.full_like(cloud.density, opacity)
    if metadata_only:
        # The grouped compositor already handles opacity. Avoid rendering a
        # second, unused image with the ordinary rasterizer's color blend.
        from gsplat import fully_fused_projection, isect_offset_encode, isect_tiles

        tri = torch.triu_indices(3, 3, device=points.device)
        six = cloud.covars[:, tri[0], tri[1]]
        rad, xy, dep, cov, comp = fully_fused_projection(
            cloud.centers,
            six,
            None,
            None,
            view,
            k,
            w,
            h,
            eps2d=0.0015,
            near_plane=1.0e-4,
            far_plane=1.0e4,
            calc_compensations=True,
            opacities=density,
        )
        tile = 16
        tw, th = (w + tile - 1) // tile, (h + tile - 1) // tile
        _, records, idx = isect_tiles(xy, rad, dep, tile, tw, th, n_cameras=len(points))
        starts = isect_offset_encode(records, len(points), tw, th)
        meta = dict(
            means2d=xy,
            conics=cov,
            opacities=density[None] * comp,
            tile_size=tile,
            isect_offsets=starts,
            flatten_ids=idx,
        )
        return None, None, meta
    return rasterization(
        cloud.centers,
        None,
        None,
        density,
        cloud.rgba,
        view,
        k,
        w,
        h,
        packed=False,
        covars=cloud.covars,
        rasterize_mode="antialiased",
        eps2d=0.0015,
        near_plane=1.0e-4,
        far_plane=1.0e4,
    )


def intersections(cloud, meta, *, address=None, count=None):
    """Extract globally sorted hits with the rasterizer's support and antialiasing."""
    from gsplat import rasterize_to_indices_in_range

    h, w = cloud.height, cloud.width
    # gsplat emits contiguous pixels and front-to-back hits within each ray.
    v = meta["means2d"]
    ids, px, cam = rasterize_to_indices_in_range(
        0,
        1000000,
        v.new_ones((len(v), h, w)),
        v,
        meta["conics"],
        meta["opacities"],
        w,
        h,
        meta["tile_size"],
        meta["isect_offsets"],
        meta["flatten_ids"],
    )
    ids, px, cam = ids.long(), px.long(), cam.long()
    if address is None:
        rays = cam * (h * w) + px
    else:
        # Linear, monotone reindexing preserves ray and intersection order.
        entries = address[px]
        valid = (entries >= 0).nonzero().flatten()
        ids, px, cam = ids[valid], px[valid], cam[valid]
        rays = cam * count + entries[valid]
    center = v[cam, ids]
    du = center[:, 0] - (px % w + 0.5)
    dv = center[:, 1] - (px // w + 0.5)
    a, b, c = meta["conics"][cam, ids].unbind(-1)
    energy = (du.square() * a + dv.square() * c) * 0.5 + du * dv * b
    mass = (meta["opacities"][cam, ids] * (-energy).exp()).clamp_max(0.999)
    return rays, ids, mass


def tents(cloud, points, focus, *, sigma=None):
    """2D scatter over the same points. Optionally use a fixed screen Gaussian.

    The radial comparator has the same central marginal width, antialias
    compensation and support test as a default bounded_sheet. It never
    projects 3D covariances. The retained support must fit the 2x2 stencil.
    """
    if sigma is not None:
        variance = sigma**2 + 0.0015
        amplitude = 0.09 * sigma**2 / variance
        if sigma <= 0 or amplitude * np.exp(-0.5 / variance) >= 1.0 / 255.0:
            raise ValueError("Invalid two-dimensional Gaussian footprint")
    h, w = cloud.height, cloud.width
    pos = cloud.centers[:, :2] / cloud.centers[:, 2:] * w + points.new_tensor([w * 0.5 - 0.5, h * 0.5 - 0.5])
    # Remove unprojection roundoff at exact grid centers.
    pos = torch.where((pos - pos.round()).abs() < 5.0e-5, pos.round(), pos)
    centers = pos[None] + points[:, None] * (focus - cloud.disparity[None, :, None])
    lo = centers.floor()
    delta = centers - lo
    ids = torch.arange(len(pos), device=pos.device)[None].expand(len(points), -1)
    cam = torch.arange(len(points), device=pos.device)[:, None]
    payload = []
    for i in range(2):
        for j in range(2):
            x = lo[..., 0].long() + i
            y = lo[..., 1].long() + j
            if sigma is None:
                mass = (1.0 - abs(delta[..., 0] - i)) * (1.0 - abs(delta[..., 1] - j))
                valid = mass > 1.0e-6
            else:
                dist = (delta[..., 0] - i).square() + (delta[..., 1] - j).square()
                mass = amplitude * torch.exp(-0.5 * dist / variance)
                valid = mass >= 1.0 / 255.0
            keep = (x >= 0) & (x < w) & (y >= 0) & (y < h) & valid
            payload.append(((cam * h * w + y * w + x)[keep], ids[keep], mass[keep]))
    rays, ids, mass = [torch.cat(row) for row in zip(*payload, strict=True)]
    order = torch.argsort(rays.double() * 64.0 - cloud.disparity[ids].double(), stable=True)
    return rays[order], ids[order], mass[order]


def saturate(hits, payload, hole):
    """Consume at most one unit of front-to-back bilinear coverage per ray.

    The last contributor is clipped to the remaining budget, preserving
    premultiplication. Any unfilled fraction uses the same hole fallback.
    No layer membership, pressure on color, or surface grouping is used.
    """
    rays, ids, mass = hits
    if not len(rays):
        return hole
    alpha = payload[ids, 3]
    weight = mass * alpha
    first = torch.ones_like(rays, dtype=torch.bool)
    first[1:] = rays[1:] != rays[:-1]
    prefix = torch.cat((mass.new_zeros(1, dtype=torch.float64), weight.double().cumsum(0)))[:-1]
    base = torch.cummax(torch.where(first, torch.arange(len(first), device=rays.device), 0), 0).values
    capacity = (1.0 - (prefix - prefix[base])).clamp(0, 1).to(mass.dtype)
    amount = torch.minimum(weight, capacity)
    flat = hole.reshape(-1, 3)
    rgb = payload[ids, :3] / alpha[:, None].clamp_min(1.0e-12)
    residual = amount[:, None] * (rgb - flat[rays])
    return flat.index_add(0, rays, residual).view_as(hole)


def exclusive_product(alpha, start):
    """Transmittance before each layer, reset at the beginning of a ray."""
    if alpha.numel() == 0:
        return alpha
    # Float64 prevents loss of precision after millions of near-opaque prefixes.
    tau = torch.log1p(-alpha.double().clamp(0.0, 1.0 - 1.0e-12))
    sums = torch.cat([tau.new_zeros(1), tau.cumsum(0)])
    idx = torch.arange(len(start), device=start.device)
    base = torch.cummax(torch.where(start, idx, 0), 0).values
    return (sums[:-1] - sums[base]).exp().to(alpha.dtype)


def reduce_hits(
    hits,
    d,
    payload,
    hole,
    *,
    separation=0.10,
    within="density",
    mode="group",
    beta=0.0,
    with_maps=False,
    modulation=None,
    coverage=False,
):
    """Pool same-surface hits. Then apply physical coverage to farther surfaces.

    The depth threshold uses relative inverse-depth coordinates. No ground-truth
    surface IDs are read. For ordinary tent / soft-z controls all hits at the
    same pixel form a single group.
    """
    rays, ids, weights = hits
    channels = payload.shape[-1]
    values = payload[ids]
    if modulation is not None:
        values = values * modulation[:, None]
    if len(ids) == 0:
        return (hole, torch.zeros_like(hole[..., :1])) if with_maps else hole
    new = torch.ones_like(rays, dtype=torch.bool)
    new[1:] = rays[1:] != rays[:-1]
    layer = new.clone()
    if mode == "group":
        layer[1:] |= (d[ids[:-1]] - d[ids[1:]]) > separation
    elif mode == "weighted":
        front = torch.full((hole.numel() // 3,), -torch.inf, device=d.device, dtype=d.dtype)
        front.scatter_reduce_(0, rays, d[ids], reduce="amax")
        weights = weights * ((d[ids] - front[rays]) * beta).clamp(-60, 0).exp()
    else:
        raise ValueError(mode)
    if within == "density":
        weights = weights * exclusive_product(weights, layer)
    elif within != "linear":
        raise ValueError(within)
    cluster = layer.long().cumsum(0) - 1
    active = rays[layer]
    total = weights.new_zeros(len(active)).index_add_(0, cluster, weights)
    acc = values.new_zeros((len(active), channels)).index_add_(0, cluster, weights[:, None] * values)
    record = acc / total[:, None].clamp_min(1.0e-25)
    if coverage:
        # A uniform translated lattice of tents has unit mass. A missing
        # neighbor represents only partial coverage. This comparator is
        # meaningful for a tent or partition-of-unity kernel, not raw gsplat.
        if mode != "group" or within != "linear":
            raise ValueError("Tent coverage requires linear surface groups")
        record = record * total.clamp_max(1.0)[:, None]
    if mode == "group":
        trans = exclusive_product(record[:, 3], new[layer])
        record = record * trans[:, None]
    rendered = hole.new_zeros((hole.numel() // 3, channels)).index_add_(0, active, record)
    flat = hole.reshape(-1, 3)
    if mode == "group":
        signal = rendered[:, :3] + (1.0 - rendered[:, 3:4].clamp(0.0, 1.0)) * flat
    else:
        signal = torch.where(
            rendered[:, 3:4] > 1.0e-6, rendered[:, :3] / rendered[:, 3:4].clamp_min(1.0e-6), flat
        )
    if with_maps:
        return signal.view_as(hole), rendered[:, 3].reshape(*hole.shape[:-1], 1)
    return signal.view_as(hole)


def ray_block(
    cloud, points, focus, base, depth, *, methods=("group",), separation=0.10, betas=(), check=False
):
    """A common hole policy, identical points, kernel extents and target focus."""
    f = points.new_full((len(points),), float(focus))
    hole = pull_views(base, depth, points, f).permute(0, 2, 3, 1)
    out = {}
    if any(k in methods for k in ("group", "low", "unsorted", "fallback")):
        packed, mass, meta = projection(cloud, points, focus)
        if "low" in methods:
            out["low"] = torch.where(mass > 1.0e-6, packed[:, :, :, :3] / mass.clamp_min(1.0e-6), hole)
        if "fallback" in methods:
            out["fallback"] = mass <= 1.0e-6
        if "group" in methods or "unsorted" in methods:
            hits = intersections(cloud, meta)
            if check:
                index, g, _ = hits
                assert torch.all(index[1:] >= index[:-1])
                assert torch.all(
                    (index[1:] != index[:-1]) | (cloud.disparity[g[1:]] <= cloud.disparity[g[:-1]] + 1.0e-5)
                )
            out["group"] = reduce_hits(hits, cloud.disparity, cloud.rgba, hole, separation=separation)
            if "unsorted" in methods:
                out["unsorted"] = reduce_hits(hits, cloud.disparity, cloud.rgba, hole, separation=1.0e6)
    if "opaque" in methods or "over" in methods:
        packed, mass, _ = projection(cloud, points, focus, 0.999)
        if "opaque" in methods:
            out["opaque"] = torch.where(mass > 1.0e-6, packed[..., :3] / mass.clamp_min(1.0e-6), hole)
        if "over" in methods:
            out["over"] = packed[..., :3] + (1.0 - mass) * hole
    if betas or "tent_group" in methods or "tent_cover" in methods:
        hits = tents(cloud, points, focus)
        if "tent_group" in methods:
            out["tent_group"] = reduce_hits(
                hits, cloud.disparity, cloud.rgba, hole, separation=separation, within="linear"
            )
        if "tent_cover" in methods:
            out["tent_cover"] = reduce_hits(
                hits, cloud.disparity, cloud.rgba, hole, separation=separation, within="linear", coverage=True
            )
        for beta in betas:
            out[f"z{beta:g}"] = reduce_hits(
                hits, cloud.disparity, cloud.rgba, hole, mode="weighted", within="linear", beta=beta
            )
    return out
