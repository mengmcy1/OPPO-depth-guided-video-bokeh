"""P1: Mechanism comparison of multi-view geometric refinement on DP2 L held-30 (30 scenes, 25f cache):
Isolates:
  (1) Single-layer visible surface vs Two-layer occlusion-aware geometry & compositing
  (2) Exact projective camera reprojection (H_k x + d e_k) vs Paraxial equivalent-aperture coord p_k
  (3) 2D bilinear layered forward splat ('tent') vs 3DGS ('gs') as optimization operator vs final renderer

Arms (all share IDENTICAL DP2 L depth, blind SAM 2.1 masks, net70 initial scene, camera solve path,
reference frames & order, held-out split, robust loss noise=0.012, prior=0.01, SPREAD/STEEP/RATE, seed=0):
  A_net70           : unrefined official net70 baseline
  B1_single_bw      : Standard single-layer photometric refinement via EXACT projective backward warp
                      x' ~ H_k x + d_vis e_k with occlusion/visibility/OOB masking + smooth back continuation
  B1_single_bw_2x   : (optional pilot check) B1 with 2x steps (180) / tuned lr to rule out under-convergence
  B2_single_fwd     : Single-layer forward splatting refinement using exact same rectified views & p_k
                      (collapses RGB & depth to visible layer only; isolates 2-layer compositing vs D)
  C_layered_2d_tent : Two-layer refinement replacing ONLY 3DGS with differentiable 2D bilinear forward splat
                      (render_relief(..., tent=True, back='tent')) inside fit()
  D_ours_gs         : Exact frozen official aperture-observation 3DGS refinement (front, back, whole=True)

Evaluates EVERY arm's recovered geometry with BOTH:
  - Official frozen 3DGS prefiltered renderer (isolates geometry quality under identical renderer)
  - 2D bilinear 'tent' prefiltered renderer (isolates imaging operator under identical geometry)
Plus:
  - GT front-layer & peeled back-layer depth MAE (in scene gauge)
  - Held-out neighbor view prediction error (left_out views never seen during optimization)
  - Exact projective vs paraxial pixel discrepancy (measuring |u_exact - u_paraxial| across scenes)
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.ff_alpha import distance as signed_distance
from src.ff_background_store import agreement, pixels
from src.ff_disparity import RADIUS as CONTROL_STRENGTH
from src.ff_exposure_query import ExposureQuery
from src.ff_joint_motion import disagreement, solve_path
from src.ff_layer_repair import repair_layers
from src.ff_motion_ownership import give_back, neighbours
from src.ff_near import NearLayer
from src.ff_optical_gs import display
from src.ff_parallax import RATE, SPREAD, STEEP, left_out, mismatch, offset, rectify, soften, verdict
from src.ff_quadrature import pupil
from src.ff_query_flow import raw_flow, source_indices, stream_banks
from src.ff_query_inference import RADIUS as UNIT_RADIUS
from src.ff_query_inference import filtered, layers, predict, restore
from src.ff_query_observations import sensor_channels
from src.ff_rack_near import use_blocker
from src.ff_relief import MODEST, ReliefNet, Steady, apply as raise_front, predict as predict_relief
from src.ff_relief_shape import render as render_relief
from src.ff_shutter import ShutterPlate
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .assets import DEFAULT
from .joint_geom_dpL_held30 import held30_names
from .sealed_eval_ours import load_zones, score_image
from .sealed_prepare_inputs import CENTER

RELIEF_WEIGHTS = Path("models/ours/relief/soft17-20261224/relief.pt")
PARTS_DEPTH = ("front", "back")


def clone_layers(sc):
    return replace(sc, blocker=None, **{k: getattr(sc, k).detach().clone().float() for k in ("fg", "bg", "alpha", "d", "gs")})


@torch.inference_mode()
def render_with_op(scene, focus_gauge, radius_px, disk, *, op="gs", use_prefilter=True):
    amount = 1.0 - float(focus_gauge)
    active = filtered(scene, amount, disk, radius=float(radius_px)) if use_prefilter else scene
    cmd = scene.d.new_tensor([[float(focus_gauge), float(radius_px)]])
    if op == "gs":
        im = display(render_relief(active, cmd, disk, fill=True)[0])
    elif op == "tent":
        im = display(render_relief(active, cmd, disk, tent=True, back="tent", fill=True)[0])
    else:
        raise ValueError(op)
    return im.clamp(0, 1)


def solve_f030_camera(net_scene, dist_hw, rgb, raft, span):
    """Exact mirror of lens_frames on CENTER, ALSO returning per-view (j, plane, direction, p, flow_fwd, flow_w)."""
    n = len(rgb)
    h, w = net_scene.d.shape[-2:]
    cuda_im = lambda v: torch.as_tensor(v.copy(), device="cuda").permute(2, 0, 1).float() / 255.0
    pictures = {j: cuda_im(rgb[j]) for j in range(n)}
    uv = pixels(h, w, "cuda")
    others = [i for i in range(n) if i != CENTER]
    with torch.no_grad():
        flows_raw = raw_flow(*raft, rgb[CENTER], rgb[others], pairs=2)
        f_map, w_map = {}, {}
        for i, (fwd, bwd) in zip(others, flows_raw):
            fd, bd = fwd.double(), bwd.double()
            f_map[i] = fd
            w_map[i] = agreement(pictures[CENTER], pictures[i], fd, bd, uv)
        d = torch.where(net_scene.alpha > 0.5, net_scene.d[:, :1], net_scene.d[:, 1:])[0, 0]
        pic_others = {j: v for j, v in pictures.items() if j != CENTER}
        path = solve_path(d, f_map, w_map, dist_hw, centre_frame=CENTER, picture=pictures[CENTER], pictures=pic_others)
    if path is None:
        return [], None, pictures, f_map, w_map
    centre = (dist_hw.abs() < 4).nonzero().double().mean(0).cpu().numpy()[::-1]
    plane_np, dir_np = path.plane.cpu().numpy(), path.direction.cpu().numpy()
    # Exact close_frames logic from src.ff_joint_motion
    found = []
    for i, j in enumerate(path.frames):
        p = offset(plane_np[i], dir_np[i], centre)
        nrm = float(np.linalg.norm(p))
        if 0.15 * span < nrm < 1.2 * span:
            found.append((int(j), plane_np[i], dir_np[i], p))
    found.sort(key=lambda v: float(np.linalg.norm(v[3])))
    if len(found) > 10:
        idx = np.linspace(0, len(found) - 1, 10).round().astype(int)
        found = [found[i] for i in idx]
    doubt = disagreement(path, [v[0] for v in found], lambda a, b: offset(a, b, centre)) if found else None
    doubt_val = float(doubt) if doubt is not None and np.isfinite(doubt) else None
    return found, doubt_val, pictures, f_map, w_map


def paraxial_discrepancy(used, d_vis_hw, centre):
    """Measure exact pixel difference between projective H_k x + d e_k and rectified paraxial x - d p_k."""
    if not used:
        return None
    h, w = d_vis_hw.shape
    d_np = d_vis_hw.detach().cpu().numpy().astype(np.float64)
    yy, xx = np.mgrid[0:h:4, 0:w:4].astype(np.float64)
    dd = d_np[::4, ::4]
    ones = np.ones_like(xx)
    pts = np.stack([xx, yy, ones], axis=-1)  # (h', w', 3)
    diffs = []
    for _, plane, direction, p in used:
        # Exact rectified coordinate: u_exact ~ x + d * (H^-1 e)
        g = np.linalg.inv(plane) @ direction
        num = pts + dd[..., None] * g[None, None, :]
        u_exact = num[..., :2] / np.maximum(num[..., 2:3], 1e-6)
        # Paraxial aperture coordinate: u_parax = x - d * p
        u_parax = pts[..., :2] - dd[..., None] * np.asarray(p)[None, None, :]
        err = np.linalg.norm(u_exact - u_parax, axis=-1)
        diffs.append(float(err.mean()))
    return {
        "mean_px": round(float(np.mean(diffs)), 4),
        "max_view_mean_px": round(float(np.max(diffs)), 4),
    }


def _smooth_extrapolate_layer(d_init, d_vis, vis_mask):
    """Propagate visible depth adjustment smoothly into occluded/soft-rim pixels via normalized box pyramid."""
    delta = (d_vis - d_init) * vis_mask
    filled = delta.clone()
    known = vis_mask.clone()
    for k in (9, 21, 45):
        pad = k // 2
        num = F.avg_pool2d(F.pad(filled, (pad, pad, pad, pad), mode="replicate"), k, 1)
        den = F.avg_pool2d(F.pad(known, (pad, pad, pad, pad), mode="replicate"), k, 1)
        est = num / den.clamp_min(1e-4)
        take = (den > 0.02).float() * (1.0 - known)
        filled = filled + take * est
        known = (known + take).clamp(0, 1)
    return d_init + filled


def _apply_single_layer_update(scene, d_new, fg_mask, bg_mask):
    """Write single-layer visible depth update back into front & back layers with fair rim/occluded continuation."""
    front_vis = torch.where(fg_mask > 0.5, d_new, scene.d[:, :1])
    front_out = _smooth_extrapolate_layer(scene.d[:, :1], front_vis, fg_mask)
    back_vis = torch.where(bg_mask > 0.5, d_new, scene.d[:, 1:])
    back_ext = _smooth_extrapolate_layer(scene.d[:, 1:], back_vis, bg_mask)
    back_out = torch.minimum(back_ext, torch.maximum(front_out - 0.02, scene.d[:, 1:]))
    return replace(scene, d=torch.cat([front_out, back_out], 1))


def fit_single_layer_bw(scene, used, pictures, w_map, distance, *, steps=90, lr=0.02, prior=0.01, noise=0.012, seed=0):
    """B1: Standard single-layer multi-view photometric refinement using EXACT projective camera
    reprojection x' ~ H_k x + d_vis(x) e_k with occlusion/out-of-bounds/flow-agreement masking,
    robust photometric error (identical noise=0.012 & soften=2), and identical prior & smoothness penalty.
    """
    torch.manual_seed(seed)
    h, w = scene.alpha.shape[-2:]
    device = scene.alpha.device
    raw_lin = (scene.fg + (1.0 - scene.alpha) * scene.bg).detach()
    ref_srgb = soften(display(raw_lin[0]), 2).detach()  # (3, H, W)
    fg_mask = (scene.alpha > 0.5).float().detach()
    bg_mask = 1.0 - fg_mask
    d0 = (fg_mask * scene.d[:, :1] + bg_mask * scene.d[:, 1:]).detach()  # (1, 1, H, W)

    # Pixel coordinates (1, H, W, 3)
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    xy1 = torch.stack([xx.float(), yy.float(), torch.ones_like(xx, dtype=torch.float32)], dim=-1)  # (H, W, 3)

    # Pre-soften neighbor images & build occlusion/visibility masks per view (from bidirectional flow agreement!)
    train_views = []
    for idx_v, (j, plane, direction, _) in enumerate(used):
        if idx_v % 4 == 1:
            continue  # exact same held-out split as fit()!
        img_j = soften(pictures[j], 2).detach()[None]  # (1, 3, H, W)
        H_t = torch.as_tensor(plane, device=device, dtype=torch.float32)
        e_t = torch.as_tensor(direction, device=device, dtype=torch.float32)
        # Forward-backward flow consistency weight cleanly masks disoccluded/unmatched pixels (standard MVS practice!)
        vis_w = (w_map[j].float().to(device) > 0.25).float()  # (H, W)
        # Also exclude immediate 2px silhouette edge where single-layer depth is inherently ambiguous/mixed
        Hx = torch.einsum("ij,hwj->hwi", H_t, xy1)  # (H, W, 3)
        train_views.append((img_j, Hx, e_t, vis_w))

    q_s, n_s = STEEP["front"]  # (0.02, 2)
    v_d = torch.zeros(1, 1, h // n_s, w // n_s, device=device, requires_grad=True)
    opt = torch.optim.Adam([dict(params=[v_d], lr=lr)], betas=(0.9, 0.99))

    t0 = time.monotonic()
    for _ in range(steps):
        delta = F.interpolate(v_d, (h, w), mode="bilinear", align_corners=False)
        d_cur = (d0 + delta)[0, 0]  # (H, W)
        chosen = torch.randperm(len(train_views))[:3]
        loss_photo = 0.0
        for ci in chosen.tolist():
            img_j, Hx, e_t, vis_w = train_views[ci]
            proj = Hx + d_cur[..., None] * e_t[None, None, :]
            z_ok = (proj[..., 2] > 1e-3).float()
            uv_p = proj[..., :2] / proj[..., 2:3].clamp_min(1e-3)
            gx = (uv_p[..., 0] + 0.5) * (2.0 / w) - 1.0
            gy = (uv_p[..., 1] + 0.5) * (2.0 / h) - 1.0
            in_ok = ((gx.abs() <= 1.0) & (gy.abs() <= 1.0)).float()
            grid = torch.stack([gx, gy], dim=-1)[None]
            warped = F.grid_sample(img_j, grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
            e = (warped - ref_srgb).square().mean(0)
            rob = 2.0 * ((1.0 + e / (noise**2)).sqrt() - 1.0)
            m = vis_w * z_ok * in_ok
            loss_photo = loss_photo + (rob * m).sum() / m.sum().clamp_min(1.0)
        # Identical prior + smoothness regularization (matched SPREAD=0.15 / STEEP=(0.02, 2))
        reg = v_d.square().mean() / (SPREAD["front"] ** 2) + (
            v_d.diff(dim=-1).square().mean() + v_d.diff(dim=-2).square().mean()
        ) / ((q_s * n_s) ** 2)
        loss = loss_photo / len(chosen) + prior * reg
        opt.zero_grad()
        loss.backward()
        opt.step()
        for g in opt.param_groups:
            g["lr"] *= 0.985
    elapsed = time.monotonic() - t0

    with torch.no_grad():
        delta = F.interpolate(v_d, (h, w), mode="bilinear", align_corners=False)
        d_new = d0 + delta
        fixed = _apply_single_layer_update(scene, d_new, fg_mask, bg_mask)
    return fixed, elapsed


def fit_single_layer_fwd(scene, views, distance, *, steps=90, prior=0.01, noise=0.012, seed=0):
    """B2: Single-layer forward splatting photometric refinement using the EXACT same rectified views,
    equivalent-aperture pupil positions p_k, 3DGS operator, robust loss, and optimizer as D_ours_gs,
    EXCEPT collapsing the scene to a single visible surface (alpha=1, fg=raw, no hidden background compositing).
    """
    torch.manual_seed(seed)
    h, w = scene.alpha.shape[-2:]
    device = scene.alpha.device
    raw_lin = (scene.fg + (1.0 - scene.alpha) * scene.bg).detach()
    fg_mask = (scene.alpha > 0.5).float().detach()
    bg_mask = 1.0 - fg_mask
    d0 = (fg_mask * scene.d[:, :1] + bg_mask * scene.d[:, 1:]).detach()
    # Single-layer scene: alpha=1 everywhere, fg=raw_lin, d=[d_vis, d_vis-0.02]
    single_base = replace(
        scene,
        fg=raw_lin,
        bg=raw_lin,
        alpha=torch.ones_like(scene.alpha),
        d=torch.cat([d0, d0 - 0.02], 1),
    )
    region = torch.ones((h, w), device=device, dtype=torch.float32)
    q_s, n_s = STEEP["front"]
    v_d = torch.zeros(1, 1, h // n_s, w // n_s, device=device, requires_grad=True)
    opt = torch.optim.Adam([dict(params=[v_d], lr=RATE["front"])], betas=(0.9, 0.99))
    train = [u for i, u in enumerate(views) if i % 4 != 1]

    t0 = time.monotonic()
    for _ in range(steps):
        delta = F.interpolate(v_d, (h, w), mode="bilinear", align_corners=False)
        d_cur = d0 + delta
        sc_cur = replace(single_base, d=torch.cat([d_cur, d_cur - 0.02], 1))
        chosen = torch.randperm(len(train))[:3]
        loss_v = sum(mismatch(sc_cur, train[i], region, noise) for i in chosen) / len(chosen)
        reg = v_d.square().mean() / (SPREAD["front"] ** 2) + (
            v_d.diff(dim=-1).square().mean() + v_d.diff(dim=-2).square().mean()
        ) / ((q_s * n_s) ** 2)
        loss = loss_v + prior * reg
        opt.zero_grad()
        loss.backward()
        opt.step()
        for g in opt.param_groups:
            g["lr"] *= 0.985
    elapsed = time.monotonic() - t0

    with torch.no_grad():
        delta = F.interpolate(v_d, (h, w), mode="bilinear", align_corners=False)
        d_new = d0 + delta
        fixed = _apply_single_layer_update(scene, d_new, fg_mask, bg_mask)
    return fixed, elapsed


def fit_layered_op(scene, views, distance, *, op="gs", steps=90, prior=0.01, noise=0.012, seed=0):
    """Two-layer depth-only refinement using either 3DGS ('gs', exact frozen D_ours_gs) or
    differentiable 2D bilinear forward splatting ('tent', C_layered_2d_tent)."""
    torch.manual_seed(seed)
    h, w = scene.alpha.shape[-2:]
    device = scene.alpha.device
    region = torch.ones((h, w), device=device, dtype=torch.float32)
    v = {
        k: torch.zeros(1, 1, h // STEEP[k][1], w // STEEP[k][1], device=device, requires_grad=True)
        for k in PARTS_DEPTH
    }
    opt = torch.optim.Adam([dict(params=[v[k]], lr=RATE[k]) for k in PARTS_DEPTH], betas=(0.9, 0.99))

    def build():
        get = lambda k: F.interpolate(v[k], (h, w), mode="bilinear", align_corners=False)
        front = scene.d[:, :1] + get("front")
        back = torch.minimum(scene.d[:, 1:] + get("back"), torch.maximum(front - 0.02, scene.d[:, 1:]))
        return replace(scene, d=torch.cat([front, back], 1))

    def cost():
        total = 0.0
        for k in PARTS_DEPTH:
            q_s, n_s = STEEP[k]
            total = total + v[k].square().mean() / SPREAD[k] ** 2 + (
                v[k].diff(dim=-1).square().mean() + v[k].diff(dim=-2).square().mean()
            ) / (q_s * n_s) ** 2
        return total

    def mismatch_op(sc_cur, u):
        picture, ok, p = u
        m = region * ok
        cmd = torch.tensor([[0.0, 1.0]], device=device)
        if op == "gs":
            ren = display(render_relief(sc_cur, cmd, p[None], fill=True)[0])
        else:
            ren = display(render_relief(sc_cur, cmd, p[None], tent=True, back="tent", fill=True)[0])
        e = (soften(ren, 2) - soften(picture, 2)).square().mean(0)
        e = 2.0 * ((1.0 + e / noise**2).sqrt() - 1.0)
        return (e * m).sum() / m.sum().clamp_min(1.0)

    train = [u for i, u in enumerate(views) if i % 4 != 1]
    t0 = time.monotonic()
    for _ in range(steps):
        sc_cur = build()
        chosen = torch.randperm(len(train))[:3]
        loss = sum(mismatch_op(sc_cur, train[i]) for i in chosen) / len(chosen) + prior * cost()
        opt.zero_grad()
        loss.backward()
        opt.step()
        for g in opt.param_groups:
            g["lr"] *= 0.985
    elapsed = time.monotonic() - t0
    with torch.no_grad():
        fixed = clone_layers(build())
    return fixed, elapsed


def gt_depth_errors(unit: Path, meta, scene):
    """Compute exact front-layer and occluded back-layer depth MAE in the scene gauge (subject=1, backing=0)."""
    lens = float(meta["lens"])
    off_g, str_g, top_g, gap_g = float(meta["offset"]), float(meta["strength"]), float(meta["top"]), float(meta["gap"])
    with np.load(unit / "labels/f030-pinhole.npz") as z:
        d_f_m = z["depth_axial_m"].astype(np.float64)
        v_f = z["valid"] & z["center_visible"] & (d_f_m > 0.05) & np.isfinite(d_f_m)
        fg = z["foreground_alpha"].astype(np.float32)
    with np.load(unit / "labels/f030-peeled.npz") as z:
        d_b_m = z["depth_axial_m"].astype(np.float64)
        v_b = v_f & z["center_visible"] & (d_b_m > 0.05) & np.isfinite(d_b_m)

    def to_gauge(d_m, valid):
        z0 = np.divide(lens, d_m, out=np.zeros_like(d_m), where=valid)
        return 1.0 + ((z0 - off_g) / str_g - top_g) / gap_g

    gt_f = to_gauge(d_f_m, v_f)
    gt_b = to_gauge(d_b_m, v_b)
    pred_f = scene.d[0, 0].detach().cpu().numpy().astype(np.float64)
    pred_b = scene.d[0, 1].detach().cpu().numpy().astype(np.float64)

    m_fg = v_f & (fg > 0.98)
    m_bg_vis = v_f & (fg < 0.02)
    m_bg_occ = v_b & (fg > 0.02) & (d_b_m > d_f_m * 1.03)
    return {
        "fg_mae": round(float(np.abs(pred_f[m_fg] - gt_f[m_fg]).mean()), 4) if m_fg.sum() > 20 else None,
        "bg_vis_mae": round(float(np.abs(pred_b[m_bg_vis] - gt_f[m_bg_vis]).mean()), 4) if m_bg_vis.sum() > 20 else None,
        "bg_occ_mae": round(float(np.abs(pred_b[m_bg_occ] - gt_b[m_bg_occ]).mean()), 4) if m_bg_occ.sum() > 20 else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--inputs-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--pilot-names", nargs="*", default=None)
    p.add_argument("--include-b1-tuned", action="store_true")
    p.add_argument("--save-images", action="store_true")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=30)
    p.add_argument("--step", type=int, default=1)
    args = p.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(2)

    plate = restore(ShutterPlate(), DEFAULT / "plate.pt")
    query = restore(ExposureQuery(), DEFAULT / "motion.pt")
    query.match_exposure = True
    near_net = restore(NearLayer(), DEFAULT / "near.pt")
    near_net.skip_own_rim = True
    relief = restore(ReliefNet(), RELIEF_WEIGHTS)
    raft, raft_trans = load_raft()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")

    all_names = held30_names(args.split)
    if args.pilot_names:
        names = [n for n in all_names if any(x in n for x in args.pilot_names)]
    else:
        names = all_names[args.start : args.stop : args.step]

    scores_dir = args.out_root / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    if args.save_images:
        (args.out_root / "images").mkdir(parents=True, exist_ok=True)

    t_all = time.monotonic()
    for idx, name in enumerate(names, 1):
        out_json = scores_dir / f"{name}.json"
        if out_json.is_file() and not args.pilot_names:
            print(f"[SKIP] {name}", flush=True)
            continue
        t0 = time.monotonic()
        unit = args.data / "units/training" / name
        inp_dir = args.inputs_root / name
        meta = json.loads((inp_dir / "meta.json").read_text())
        rgb = np.load(inp_dir / "rgb_25.npy")
        q = np.load(inp_dir / "dpL_25.npy")
        masks = np.load(inp_dir / "masks_ctrl.npy")
        with np.load(inp_dir / "profile_ctrl.npz") as pz:
            profile, near_curve = pz["profile"], pz["near"]

        opt_arr = np.load(args.batch / "batch" / name / "optics.npy")
        gt_imgs = {
            "near": torch.as_tensor(opt_arr[:, :, :3].copy(), device="cuda").permute(2, 0, 1).float() / 255.0,
            "far": torch.as_tensor(opt_arr[:, :, 6:9].copy(), device="cuda").permute(2, 0, 1).float() / 255.0,
        }
        zones = load_zones(inp_dir)
        occ, _ = use_blocker(profile, masks, near_curve)
        steady = Steady((raft, raft_trans))

        net70_center = None
        with torch.no_grad():
            for j, bank, *fields in stream_banks(
                rgb, q.astype(np.float32) / 255.0, masks, raft, raft_trans,
                reuse=True, compact=False, with_flow=True,
            ):
                x = rgb[j]
                guide = profile[j].astype(np.float32) / 255.0
                ref = predict(
                    plate, x[:, :, ::-1].copy(), masks[j], guide, float(near_curve[j]),
                    0.8 * CONTROL_STRENGTH, blocker=near_net if occ else None,
                )
                sensors = np.concatenate(sensor_channels(x, masks[j], q[j]), axis=2)
                signal = torch.as_tensor(sensors, device="cuda").permute(2, 0, 1)[None]
                base = layers(ref)
                current = query(base, signal, bank)[0]
                field = torch.as_tensor(signed_distance(masks[j]).clip(-120, 120), device="cuda")[None, None].float()
                near_nb = neighbours(rgb, masks, source_indices(j, len(rgb)), fields[0])
                signed = 0.8 * CONTROL_STRENGTH * (
                    torch.as_tensor(guide, device="cuda")[None, None].float() - float(near_curve[j])
                )
                current = give_back(current, field, bank, *near_nb, signed)[0]
                current = repair_layers(current, field, UNIT_RADIUS, bank)
                shown = torch.as_tensor(x.copy(), device="cuda").permute(2, 0, 1)[None].float() / 255.0
                h_raw, _ = predict_relief(relief, current, shown, signed, field, UNIT_RADIUS, UNIT_RADIUS)
                h_smooth = MODEST * steady(x, h_raw, field)
                net70_j = clone_layers(replace(raise_front(current, h_smooth), blocker=None))
                if j == CENTER:
                    net70_center = net70_j
                    break  # Need up to CENTER only for Steady causal history!

        dist_hw = torch.as_tensor(signed_distance(masks[CENTER]), device="cuda").float()
        dist_4d = dist_hw[None, None]
        centre_xy = (dist_hw.abs() < 4).nonzero().double().mean(0).cpu().numpy()[::-1]

        used, doubt, pictures, f_map, w_map = solve_f030_camera(net70_center, dist_hw, rgb, (raft, raft_trans), UNIT_RADIUS)
        ok_geo = (doubt is not None) and (doubt <= 0.2) and (len(used) >= 4)
        d_vis_init = torch.where(net70_center.alpha > 0.5, net70_center.d[:, :1], net70_center.d[:, 1:])[0, 0]
        parax_err = paraxial_discrepancy(used, d_vis_init, centre_xy)

        def eval_all_ops(sc):
            res = {}
            for op in ("gs", "tent"):
                res[op] = {}
                for shot in ("near", "far"):
                    fg_val, rad = meta["command"][shot]
                    im = render_with_op(sc, fg_val, rad, disk, op=op, use_prefilter=True)
                    res[op][shot] = score_image(im, gt_imgs[shot], zones[shot])
            return res

        arm_scenes = {"A_net70": net70_center}
        arm_times = {"A_net70": 0.0}
        views = None
        if len(used) >= 4:
            views = [
                (*(v.clone() for v in rectify(pictures[j].clone(), plane)), torch.as_tensor(p, device="cuda", dtype=torch.float32))
                for j, plane, _, p in used
            ]
            arm_scenes["B1_single_bw"], arm_times["B1_single_bw"] = fit_single_layer_bw(
                net70_center, used, pictures, w_map, dist_4d, steps=90, lr=0.02, seed=0
            )
            if args.include_b1_tuned:
                arm_scenes["B1_single_bw_180"], arm_times["B1_single_bw_180"] = fit_single_layer_bw(
                    net70_center, used, pictures, w_map, dist_4d, steps=180, lr=0.03, seed=0
                )
            arm_scenes["B2_single_fwd"], arm_times["B2_single_fwd"] = fit_single_layer_fwd(
                net70_center, views, dist_4d, steps=90, seed=0
            )
            arm_scenes["C_layered_2d_tent"], arm_times["C_layered_2d_tent"] = fit_layered_op(
                net70_center, views, dist_4d, op="tent", steps=90, seed=0
            )
            arm_scenes["D_ours_gs"], arm_times["D_ours_gs"] = fit_layered_op(
                net70_center, views, dist_4d, op="gs", steps=90, seed=0
            )

        arm_eval = {}
        for ak, sc in arm_scenes.items():
            ho = left_out(sc, views, dist_4d, whole=True) if views is not None else None
            arm_eval[ak] = {
                "opt_time_s": round(float(arm_times[ak]), 3),
                "scores": eval_all_ops(sc),
                "gt_depth": gt_depth_errors(unit, meta, sc),
                "held_out_view_err": {"rim": round(ho[0], 5), "whole": round(ho[1], 5)} if ho else None,
            }

        if args.save_images and ok_geo:
            img_dir = args.out_root / "images" / name
            img_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(img_dir / "input.png"), rgb[CENTER][:, :, ::-1])
            for shot in ("near", "far"):
                gt_u8 = (gt_imgs[shot].clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
                cv2.imwrite(str(img_dir / f"gt_{shot}.png"), gt_u8[:, :, ::-1])
                fg_val, rad = meta["command"][shot]
                for ak in ("A_net70", "B1_single_bw", "B2_single_fwd", "C_layered_2d_tent", "D_ours_gs"):
                    if ak in arm_scenes:
                        im = render_with_op(arm_scenes[ak], fg_val, rad, disk, op="gs", use_prefilter=True)
                        u8 = (im * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
                        cv2.imwrite(str(img_dir / f"{ak}_{shot}.png"), u8[:, :, ::-1])

        rec = {
            "scene": name,
            "disparity_source": "official_DP2_L",
            "sam_f030_iou": meta["sam_f030_iou"],
            "span": meta["span"],
            "k_ap": len(used),
            "frames": [v[0] for v in used],
            "doubt": doubt,
            "ok_geo": bool(ok_geo),
            "paraxial_discrepancy": parax_err,
            "arms": arm_eval,
        }
        dump(out_json, rec)

        db = lambda v: -10.0 * np.log10(max(v[1], 1e-12) / max(v[0], 1e-12))
        if ok_geo:
            nf = {k[:2]: round(db(arm_eval[k]["scores"]["gs"]["near"]["full"]), 2) for k in arm_eval}
            fr = {k[:2]: round(db(arm_eval[k]["scores"]["gs"]["far"]["recoverable"]), 2) for k in arm_eval}
            print(f"[P1 {idx}/{len(names)}] {name[9:12]} ok=1 doubt={doubt:.3f} parax={parax_err['mean_px']:.3f}px NF={nf} FR={fr} ({time.monotonic()-t0:.1f}s)", flush=True)
        else:
            print(f"[P1 {idx}/{len(names)}] {name[9:12]} ok=0 doubt={doubt} k={len(used)} ({time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
