"""3D visibility-guided adaptive aperture integration and 3D covariance sub-aperture splatting.

Research module for evaluating whether 3D Gaussian representation provides an
independent quality/efficiency advantage over uniform aperture sampling and 2D
layered forward projection at wide apertures.
"""

import math
from dataclasses import replace

import torch
from torch.nn import functional as F

from .ff_optical_gs import Layers, bounded_sheet, pull_views, push_views
from .ff_quadrature import pupil
from .ff_query_inference import RADIUS, filtered
from .ff_query_surfaces import render as base_render


def _dilate_binary(mask, radius_px):
    """Fast GPU morphological dilation using separable max_pool2d (exact L-inf box >= L2 disk)."""
    r = int(math.ceil(max(0.0, float(radius_px))))
    if r <= 0:
        return mask
    k = 2 * r + 1
    x = mask[None, None].float()
    x = F.max_pool2d(x, (1, k), stride=1, padding=(0, r))
    x = F.max_pool2d(x, (k, 1), stride=1, padding=(r, 0))
    return x[0, 0] > 0.5


def visibility_regions(scene, amount, radius, *, highlight_luma=0.80, highlight_contrast=0.35):
    """Estimate where 3D visibility changes across the aperture or true specular highlights need dense disks.

    Three physically grounded triggers:
      1. Partial-occlusion band: alpha silhouette swept by actual 3D relative defocus |r_fg - r_bg|.
      2. Untracked background depth steps: |grad r_bg| > 2.5 px swept by local defocus radius.
      3. Specular bokeh highlights: bright linear peaks (luma > 0.80, local contrast > 0.35) under defocus.
    """
    alpha = scene.alpha[0, 0]
    d_fg, d_bg = scene.d[0, 0], scene.d[0, 1]
    r_fg = radius * (d_fg + amount - 1.0)
    r_bg = radius * (d_bg + amount - 1.0)
    max_r = float(torch.maximum(r_fg.abs(), r_bg.abs()).clamp_max(28.0).max().item())

    # 1. Partial-occlusion band along foreground silhouette.
    a_max = F.max_pool2d(alpha[None, None], 3, 1, 1)[0, 0]
    a_min = -F.max_pool2d(-alpha[None, None], 3, 1, 1)[0, 0]
    rim = ((alpha > 0.02) & (alpha < 0.98)) | ((a_max - a_min) > 0.12)
    occ_span = float((r_fg - r_bg).abs()[rim].quantile(0.90).item()) if rim.any() else 0.0
    occ_band = _dilate_binary(rim, min(24.0, occ_span + 2.0)) if rim.any() else torch.zeros_like(rim)

    # 2. Sharp background depth jumps where occlusion flips within the aperture.
    gx = F.pad((r_bg[:, 1:] - r_bg[:, :-1]).abs(), (0, 1))
    gy = F.pad((r_bg[1:, :] - r_bg[:-1, :]).abs(), (0, 0, 0, 1))
    step = (torch.maximum(gx, gy) > 2.5) & (alpha < 0.5)
    step_span = float(r_bg.abs()[step].quantile(0.85).item()) if step.any() else 0.0
    step_band = _dilate_binary(step, min(20.0, step_span + 2.0)) if step.any() else torch.zeros_like(rim)

    # 3. True specular bokeh highlights (bright high-contrast peaks sensitive to disk boundary shape).
    bg_luma = scene.bg[0].amax(0)
    bg_local = F.avg_pool2d(bg_luma[None, None], 11, 1, 5)[0, 0]
    hi_bg = (bg_luma > highlight_luma) & ((bg_luma - bg_local) > highlight_contrast) & (r_bg.abs() > 3.0)
    hi_r = float(r_bg.abs()[hi_bg].quantile(0.90).item()) if hi_bg.any() else 0.0
    hi_band = _dilate_binary(hi_bg, min(24.0, hi_r + 2.0)) if hi_bg.any() else torch.zeros_like(rim)

    fine_out = occ_band | step_band | hi_band
    if scene.blocker is not None:
        top_a = scene.blocker[0][3] > 0.01
        if top_a.any():
            fine_out = fine_out | _dilate_binary(top_a, min(24.0, max_r + 2.0))

    # Source Gaussians that can physically project into fine_out:
    # - Front layer: ONLY pixels with actual foreground support (alpha > 1e-3) within front defocus reach.
    # - Back layer: ONLY background pixels within back defocus reach of fine_out.
    fg_reach = float(r_fg.abs()[alpha > 0.02].quantile(0.95).item()) if (alpha > 0.02).any() else 0.0
    bg_reach = float(r_bg.abs()[fine_out].quantile(0.95).item()) if fine_out.any() else 0.0
    src_fg = _dilate_binary(fine_out, min(24.0, fg_reach + 2.0)) & (alpha > 1.0e-3)
    src_bg = _dilate_binary(fine_out, min(24.0, bg_reach + 2.0))
    stats = {
        "fine_frac": float(fine_out.float().mean().item()),
        "occ_frac": float(occ_band.float().mean().item()),
        "step_frac": float(step_band.float().mean().item()),
        "hi_frac": float(hi_band.float().mean().item()),
        "src_fg_frac": float(src_fg.float().mean().item()),
        "src_bg_frac": float(src_bg.float().mean().item()),
    }
    return fine_out, src_fg, src_bg, stats


def analytic_subaperture_sheet(d, params, signed_radius, samples, *, scale=1.35, keep_mask=None):
    """Convolve each 3D Gaussian's tangent covariance analytically with its equal-area sub-aperture cell.

    Because each Gaussian carries its own inverse depth d_i, the cell variance
      sigma_cell^2(d_i) = (scale * |r_i|)^2 / (4 * samples)
    is added directly in 3D camera coordinates as (sigma_cell * z_i / W)^2 on the tangent plane,
    eliminating the image-space separable prefilter while respecting per-Gaussian depth.
    """
    xyz, rot, sc, density, cov = bounded_sheet(d, params, "adaptive")
    h, w = d.shape
    z = xyz[:, 2]
    sigma_px = signed_radius.abs().reshape(-1) * (scale / (2.0 * math.sqrt(max(1, samples))))
    # Convert pixel variance to camera-space variance: 1 px = z / w.
    add_var = (sigma_px * z / w).square()
    cov = cov.clone()
    cov[:, 0, 0] = cov[:, 0, 0] + add_var
    cov[:, 1, 1] = cov[:, 1, 1] + add_var
    # Keep integrated optical weight balanced across overlapping broadened Gaussians.
    # Base screen sigma is ~0.35 px; scaling density inversely with footprint area prevents
    # early front-to-back saturation in gsplat alpha blending when sigma_px >> 0.35.
    area_boost = 1.0 + (sigma_px / 0.45).square()
    density = (density / area_boost).clamp_min(1.0e-4)
    if keep_mask is not None:
        idx = keep_mask.reshape(-1)
        return xyz[idx].contiguous(), rot, sc, density[idx].contiguous(), cov[idx].contiguous()
    return xyz, rot, sc, density, cov


def subset_sheet(sheet, keep_mask):
    idx = keep_mask.reshape(-1)
    xyz, rot, sc, density, cov = sheet
    return (
        xyz[idx].contiguous(),
        None if rot is None else rot[idx].contiguous(),
        None if sc is None else sc[idx].contiguous(),
        density[idx].contiguous(),
        None if cov is None else cov[idx].contiguous(),
    )


def project_sparse(sheet, texture, points, targets, hole, keep_mask=None, *, viewport=None):
    """Project either full or masked 3D Gaussian subset using gsplat, optionally into a tight crop viewport.

    viewport: optional (x0, y0, vw, vh) bounding box in the full (w, h) image. Shifting the
    camera principal point by (-x0, -y0) renders the exact same rays only inside the active
    visibility region, cutting gsplat tile allocation and writeback proportionally to viewport area.
    """
    from gsplat import rasterization

    n = len(points)
    c, h, w = texture.shape
    if viewport is not None:
        x0, y0, vw, vh = viewport
    else:
        x0, y0, vw, vh = 0, 0, w, h

    if keep_mask is not None:
        idx = keep_mask.reshape(-1)
        if not idx.any():
            return hole
        col = texture.permute(1, 2, 0).reshape(-1, c)[idx].contiguous()
        use_sheet = sheet
    else:
        col = texture.permute(1, 2, 0).reshape(-1, c).contiguous()
        use_sheet = sheet

    view = torch.eye(4, device=points.device)[None].repeat(n, 1, 1)
    view[:, :2, 3] = -points / w
    k = torch.eye(3, device=points.device)[None].repeat(n, 1, 1)
    k[:, 0, 0] = k[:, 1, 1] = w
    k[:, 0, 2] = 0.5 * w - x0 + points[:, 0] * (2 + targets)
    k[:, 1, 2] = 0.5 * h - y0 + points[:, 1] * (2 + targets)
    cov = use_sheet[4] if len(use_sheet) == 5 else None
    y, alpha, _ = rasterization(
        *use_sheet[:4],
        col,
        view,
        k,
        vw,
        vh,
        packed=False,
        covars=cov,
        rasterize_mode="antialiased",
        eps2d=0.0015,
        near_plane=1e-4,
        far_plane=1e4,
    )
    if hole is None:
        return torch.cat((y, alpha), -1).permute(0, 3, 1, 2)
    value = torch.where(alpha > 1e-6, y / alpha.clamp_min(1e-6), hole.permute(0, 2, 3, 1))
    return value.permute(0, 3, 1, 2)


def _pull_viewport(texture, d, points, targets, viewport):
    """Bilinear backward warp evaluated only inside a tight viewport (x0, y0, vw, vh)."""
    x0, y0, vw, vh = viewport
    _, h, w = texture.shape
    ys = torch.arange(y0, y0 + vh, device=d.device)
    xs = torch.arange(x0, x0 + vw, device=d.device)
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    pos = torch.stack([x, y], -1).float() + 0.5
    d_crop = d[y0 : y0 + vh, x0 : x0 + vw]
    shift = points[:, None, None, :] * (d_crop[None, :, :, None] - targets[:, None, None, None])
    grid = (pos + shift) * pos.new_tensor([2 / w, 2 / h]) - 1
    return F.grid_sample(
        texture[None].expand(len(points), -1, -1, -1), grid, align_corners=False, padding_mode="border"
    )


@torch.inference_mode()
def render_analytic_3d(scene, amount, disk, radius=RADIUS, *, scale=1.35, chunk=8):
    """Arm E1: 3D Gaussian analytic sub-aperture covariance integral (no image-space prefilter)."""
    h, w = scene.d.shape[-2:]
    d_fg, d_bg = scene.d[0, 0], scene.d[0, 1]
    r_fg = radius * (d_fg + amount - 1.0)
    r_bg = radius * (d_bg + amount - 1.0)
    params = scene.gs[0].reshape(2, 6, h, w)
    fg_tex = torch.cat([scene.fg, scene.alpha], 1)[0]
    bg_tex = scene.bg[0]
    n_s = len(disk)
    # Skip completely empty front pixels (alpha == 0) cleanly with zero quality change
    fg_keep = scene.alpha[0, 0] > 1.0e-4
    s_fg = analytic_subaperture_sheet(d_fg, params[0], r_fg, n_s, scale=scale, keep_mask=fg_keep)
    s_bg = analytic_subaperture_sheet(d_bg, params[1], r_bg, n_s, scale=scale)

    pts = (radius * disk).float()
    target = torch.full((n_s,), 1.0 - amount, device=pts.device, dtype=torch.float32)
    acc = torch.zeros(1, 3, h, w, device=pts.device, dtype=torch.float32)
    far_pair = scene.far if scene.far is not None else (bg_tex, d_bg)
    for off in range(0, n_s, chunk):
        p, t = pts[off : off + chunk], target[off : off + chunk]
        hole_fg = fg_tex.new_zeros(len(p), 4, h, w)
        front = project_sparse(s_fg, fg_tex, p, t, hole_fg, keep_mask=fg_keep)
        hole_bg = pull_views(*far_pair, p, t)
        back = project_sparse(s_bg, bg_tex, p, t, hole_bg)
        acc = acc + (front[:, :3] + (1.0 - front[:, 3:4]) * back).sum(0, keepdim=True)
    return acc / n_s


@torch.inference_mode()
def render_visibility_adaptive(
    scene, amount, radius=RADIUS, *, n_coarse=32, n_fine=128, coarse_mode="prefilt", chunk=16,
):
    """3D visibility-guided adaptive aperture integration (v2).

    - Global coarse pass (n_coarse, default 32 with prefilter): skips completely empty alpha==0
      front pixels, rendering all visibility-stable regions accurately at ~4x lower cost.
    - Sparse fine pass (n_fine, default 128): restricts BOTH front and back 3D Gaussian sets to
      the sparse primitives contributing to 3D visibility-varying occlusion bands and true specular
      bokeh highlights, and avoids full-frame pull_views fallback on the empty front layer.
    """
    dev = scene.d.device
    h, w = scene.d.shape[-2:]
    d_fg, d_bg = scene.d[0, 0], scene.d[0, 1]
    params = scene.gs[0].reshape(2, 6, h, w)
    s_fg_full = bounded_sheet(d_fg, params[0], "adaptive")
    s_bg_full = bounded_sheet(d_bg, params[1], "adaptive")

    # 1. Global coarse pass (with sparse non-empty front Gaussians)
    disk_c = pupil(n_coarse, 1.0, device=dev, dtype=torch.float32, scheme="split")
    act_c = filtered(scene, amount, disk_c, radius=radius)
    fg_tex_c = torch.cat([act_c.fg, act_c.alpha], 1)[0]
    bg_tex_c = act_c.bg[0]
    fg_nonzero = act_c.alpha[0, 0] > 1.0e-3
    s_fg_nz = subset_sheet(s_fg_full, fg_nonzero)

    pts_c = (radius * disk_c).float()
    tgt_c = torch.full((n_coarse,), 1.0 - amount, device=dev, dtype=torch.float32)
    far_c = act_c.far if act_c.far is not None else (bg_tex_c, d_bg)
    acc_c = torch.zeros(1, 3, h, w, device=dev, dtype=torch.float32)
    for off in range(0, n_coarse, chunk):
        p, t = pts_c[off : off + chunk], tgt_c[off : off + chunk]
        hole_fg = fg_tex_c.new_zeros(len(p), 4, h, w)
        front = project_sparse(s_fg_nz, fg_tex_c, p, t, hole_fg, keep_mask=fg_nonzero)
        hole_bg = pull_views(*far_c, p, t)
        back = project_sparse(s_bg_full, bg_tex_c, p, t, hole_bg)
        acc_c = acc_c + (front[:, :3] + (1.0 - front[:, 3:4]) * back).sum(0, keepdim=True)
    coarse_rgb = acc_c / n_coarse

    # 2. 3D visibility & true specular highlight mask
    fine_out, src_fg, src_bg, stats = visibility_regions(scene, amount, radius)
    if not fine_out.any():
        return coarse_rgb, stats

    # 3. Sparse fine pass inside the tight viewport of fine_out (using only contributing 3D Gaussians)
    ys_f, xs_f = torch.nonzero(fine_out, as_tuple=True)
    x0 = max(0, int(xs_f.min().item()) - 4)
    y0 = max(0, int(ys_f.min().item()) - 4)
    x1 = min(w, int(xs_f.max().item()) + 5)
    y1 = min(h, int(ys_f.max().item()) + 5)
    vw, vh = x1 - x0, y1 - y0
    vp = (x0, y0, vw, vh)
    stats["vp_frac"] = float((vw * vh) / (w * h))

    disk_f = pupil(n_fine, 1.0, device=dev, dtype=torch.float32, scheme="split")
    act_f = filtered(scene, amount, disk_f, radius=radius)
    fg_tex_f = torch.cat([act_f.fg, act_f.alpha], 1)[0]
    bg_tex_f = act_f.bg[0]
    s_fg_sp = subset_sheet(s_fg_full, src_fg)
    s_bg_sp = subset_sheet(s_bg_full, src_bg)

    pts_f = (radius * disk_f).float()
    tgt_f = torch.full((n_fine,), 1.0 - amount, device=dev, dtype=torch.float32)
    acc_f = torch.zeros(1, 3, vh, vw, device=dev, dtype=torch.float32)
    far_f = act_f.far if act_f.far is not None else (bg_tex_f, d_bg)
    for off in range(0, n_fine, chunk):
        p, t = pts_f[off : off + chunk], tgt_f[off : off + chunk]
        hole_fg = fg_tex_f.new_zeros(len(p), 4, vh, vw)
        front = project_sparse(s_fg_sp, fg_tex_f, p, t, hole_fg, keep_mask=src_fg, viewport=vp)
        hole_bg = _pull_viewport(*far_f, p, t, vp)
        back = project_sparse(s_bg_sp, bg_tex_f, p, t, hole_bg, keep_mask=src_bg, viewport=vp)
        acc_f = acc_f + (front[:, :3] + (1.0 - front[:, 3:4]) * back).sum(0, keepdim=True)
    fine_crop = acc_f / n_fine

    blend_full = F.avg_pool2d(fine_out[None, None].float(), 5, 1, 2)
    out = coarse_rgb.clone()
    out[:, :, y0:y1, x0:x1] = torch.lerp(
        coarse_rgb[:, :, y0:y1, x0:x1], fine_crop, blend_full[:, :, y0:y1, x0:x1]
    )
    return out, stats


@torch.inference_mode()
def render_sparse_fg_128(scene, amount, radius=RADIUS, *, chunk=16):
    """Exact 128-sample control that only skips empty (alpha==0) front Gaussians (mathematically lossless)."""
    dev = scene.d.device
    h, w = scene.d.shape[-2:]
    d_fg, d_bg = scene.d[0, 0], scene.d[0, 1]
    params = scene.gs[0].reshape(2, 6, h, w)
    disk = pupil(128, 1.0, device=dev, dtype=torch.float32, scheme="split")
    act = filtered(scene, amount, disk, radius=radius)
    fg_tex = torch.cat([act.fg, act.alpha], 1)[0]
    bg_tex = act.bg[0]
    fg_nz = act.alpha[0, 0] > 1.0e-3
    s_fg = subset_sheet(bounded_sheet(d_fg, params[0], "adaptive"), fg_nz)
    s_bg = bounded_sheet(d_bg, params[1], "adaptive")
    pts = (radius * disk).float()
    tgt = torch.full((128,), 1.0 - amount, device=dev, dtype=torch.float32)
    far_p = act.far if act.far is not None else (bg_tex, d_bg)
    acc = torch.zeros(1, 3, h, w, device=dev, dtype=torch.float32)
    for off in range(0, 128, chunk):
        p, t = pts[off : off + chunk], tgt[off : off + chunk]
        front = project_sparse(s_fg, fg_tex, p, t, fg_tex.new_zeros(len(p), 4, h, w), keep_mask=fg_nz)
        back = project_sparse(s_bg, bg_tex, p, t, pull_views(*far_p, p, t))
        acc = acc + (front[:, :3] + (1.0 - front[:, 3:4]) * back).sum(0, keepdim=True)
    return acc / 128, {"src_fg_frac": float(fg_nz.float().mean().item())}


@torch.inference_mode()
def render_arm(scene, amount, radius, arm, *, chunk=8):
    """Unified dispatcher for controlled A-F benchmark arms on the exact same Layers scene."""
    dev = scene.d.device
    cmd = scene.d.new_tensor([[1.0 - amount, radius]])
    if arm == "A_gs128_prefilt":
        disk = pupil(128, 1.0, device=dev, dtype=torch.float32, scheme="split")
        return base_render(filtered(scene, amount, disk, radius=radius), cmd, disk, base_mode="adaptive", chunk=chunk), {}
    if arm == "A_spfg128":
        return render_sparse_fg_128(scene, amount, radius=radius, chunk=16)
    if arm == "B_gs32_prefilt":
        disk = pupil(32, 1.0, device=dev, dtype=torch.float32, scheme="split")
        return base_render(filtered(scene, amount, disk, radius=radius), cmd, disk, base_mode="adaptive", chunk=chunk), {}
    if arm == "C_gs32_raw":
        disk = pupil(32, 1.0, device=dev, dtype=torch.float32, scheme="split")
        return base_render(scene, cmd, disk, base_mode="adaptive", chunk=chunk), {}
    if arm == "D1_push32_prefilt":
        disk = pupil(32, 1.0, device=dev, dtype=torch.float32, scheme="split")
        return base_render(filtered(scene, amount, disk, radius=radius), cmd, disk, base_mode="push", chunk=chunk), {}
    if arm == "D2_push128_prefilt":
        disk = pupil(128, 1.0, device=dev, dtype=torch.float32, scheme="split")
        return base_render(filtered(scene, amount, disk, radius=radius), cmd, disk, base_mode="push", chunk=chunk), {}
    if arm == "E1_gs32_analytic3d":
        disk = pupil(32, 1.0, device=dev, dtype=torch.float32, scheme="split")
        return render_analytic_3d(scene, amount, disk, radius=radius, chunk=chunk), {}
    if arm == "E2_vis_adapt32_128":
        return render_visibility_adaptive(scene, amount, radius=radius, n_coarse=32, n_fine=128, chunk=16)
    if arm == "E3_vis_adapt16_128":
        return render_visibility_adaptive(scene, amount, radius=radius, n_coarse=16, n_fine=128, chunk=16)
    if arm == "F_gs256_ref":
        disk = pupil(256, 1.0, device=dev, dtype=torch.float32, scheme="split")
        return base_render(filtered(scene, amount, disk, radius=radius), cmd, disk, base_mode="adaptive", chunk=chunk), {}
    raise ValueError(arm)
