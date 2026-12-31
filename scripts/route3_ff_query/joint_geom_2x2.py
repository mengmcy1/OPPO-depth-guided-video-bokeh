"""P1 2x2 cross-ablation: Camera Initial Geometry (flat vs net70) x Depth Optimization Init (flat vs net70)
on existing synthetic development 3D scenes (held-30 and fresh-29; early VDA disparity cache).

Strictly read-only with respect to frozen src/ code (eeced1e) and does not touch the sealed test set.

Four arms:
  A_flat_cam__flat_opt   : flat depth for camera solve + flat depth as optimization init
  B_flat_cam__net70_opt  : flat depth for camera solve + net70 depth as optimization init (NEW)
  C_net70_cam__flat_opt  : net70 depth for camera solve + flat depth as optimization init
  D_net70_cam__net70_opt : net70 depth for camera solve + net70 depth as optimization init

Under the same camera solve (flat_cam or net70_cam), both optimization initializations receive the
EXACT same reference frames, order, homographies (plane), pupil positions (p), random seed, 90 steps
(logging 15/30/45/60/90), and 32-pt split-pupil renderer.

Also records diagnostic-only true camera geometry error (pupil position L2 error and d=0 plane
homography reprojection error) from labels/scene-geometry.npz to separate camera estimation error
from reference frame selection differences.
"""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.ff_backing_range import bounded_backing
from src.ff_depth_edges import settle_backing
from src.ff_joint_motion import disagreement
from src.ff_optical_gs import display
from src.ff_parallax import RATE, SPREAD, STEEP, left_out, mismatch, offset, rectify, verdict
from src.ff_quadrature import pupil
from src.ff_query_inference import RADIUS
from src.ff_relief import apply as raise_front
from src.ff_relief_shape import render
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .contour_audit import SHOTS
from .contour_data import Kit, options, rays
from .parallax_fit import CENTRE, choose, joint_views, picture
from .relief_data import load
from .static_width import parser

PARTS_DEPTH = ("front", "back")
CHECKPOINTS = (15, 30, 45, 60, 90)


def clone_layers(sc):
    return replace(sc, **{k: getattr(sc, k).detach().clone().float() for k in ("fg", "bg", "alpha", "d", "gs")})


@torch.no_grad()
def build_flat_and_net70(kit, name):
    s = load(name, kit.masks, kit.plate, kit.query)
    h_net, _ = kit.relief(s.base, s.rgb, s.signed, s.dist, RADIUS, s.scale)

    def finish(amount):
        layer = bounded_backing(raise_front(s.base, h_net, amount), s.dist, s.bank)
        return clone_layers(settle_backing(layer, float(s.command[0, 1]), window=3, rounds=1))

    return s, finish(0.0), finish(0.7)


@torch.no_grad()
def score_scene(record, scene, disk):
    out = {}
    for i, (shot, k) in enumerate(SHOTS.items()):
        e = (display(render(scene, record["command"][k][None], disk, fill=True)[0]) - record["target"][k]).square().mean(0)
        for z, w in (("full", torch.ones_like(e)), ("edge", record["edge"]), ("recoverable", record["recover"][i])):
            out[f"{shot}_{z}"] = [float(w.sum()), float((e * w).sum())]
    return out


def safe_doubt(path, used, centre):
    if path is None or not used:
        return None
    d = disagreement(path, [v[0] for v in used], lambda a, b: offset(a, b, centre))
    return float(d) if d is not None and np.isfinite(d) else None


def analytic_true_views(s, unit: Path, centre):
    """Diagnostic-only ground-truth plane homography & pupil offset at centre from scene-geometry.npz."""
    offset_g, strength_g, top_g, gap_g = s.gauge
    lens = float(s.item.meta["lens"])
    # Exact inverse-depth gauge: 1 / Z_m = a + b * d
    a = (offset_g + strength_g * (top_g - gap_g)) / lens
    b = (strength_g * gap_g) / lens
    with np.load(unit / "labels/scene-geometry.npz") as z:
        cameras = np.linalg.inv(z["camera_c2w_opencv"])
        k = z["intrinsics"]
    half = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    inv_half, inv_k, inv_c0 = np.linalg.inv(half), np.linalg.inv(k), np.linalg.inv(cameras[CENTRE - 1])
    truth = {}
    for j in range(1, len(cameras) + 1):
        if j == CENTRE:
            continue
        m = cameras[j - 1] @ inv_c0
        plane = inv_half @ k @ (m[:3, :3] + np.outer(m[:3, 3], [0.0, 0.0, 1.0]) * a) @ inv_k @ half
        direction = inv_half @ (k @ m[:3, 3] * b)
        scale = float(plane[2, 2])
        plane = plane / scale
        direction = direction / scale
        p_true = offset(plane, direction, centre)
        truth[j] = (plane, p_true)
    return truth


def _plane_reproj_err(h_est, h_true, size=512, grid_n=16):
    xs = np.linspace(16.0, size - 17.0, grid_n)
    yy, xx = np.meshgrid(xs, xs, indexing="ij")
    pts = np.stack([xx.ravel(), yy.ravel(), np.ones(grid_n * grid_n)], axis=1)
    q1 = pts @ h_est.T
    q1 = q1[:, :2] / q1[:, 2:3]
    q2 = pts @ h_true.T
    q2 = q2[:, :2] / q2[:, 2:3]
    return float(np.linalg.norm(q1 - q2, axis=1).mean())


def camera_error_stats(views, truth, radius):
    """Diagnostic GT pupil & d=0 plane error over a list of (frame, plane, p) views."""
    if not views:
        return None
    p_errs, p_rel, p_over_r, h_errs, base_true, base_est = [], [], [], [], [], []
    per_frame = {}
    for j, h_est, p_est in views:
        if j not in truth:
            continue
        h_true, p_true = truth[j]
        pe = float(np.linalg.norm(np.asarray(p_est) - np.asarray(p_true)))
        bt = float(np.linalg.norm(p_true))
        be = float(np.linalg.norm(p_est))
        he = _plane_reproj_err(h_est, h_true)
        p_errs.append(pe)
        p_rel.append(pe / max(bt, 1e-6))
        p_over_r.append(pe / max(radius, 1e-6))
        h_errs.append(he)
        base_true.append(bt)
        base_est.append(be)
        per_frame[str(int(j))] = {
            "pupil_err_px": round(pe, 4),
            "plane_err_px": round(he, 4),
            "p_true_norm": round(bt, 4),
            "p_est_norm": round(be, 4),
        }
    if not p_errs:
        return None
    return {
        "n": len(p_errs),
        "pupil_err_px_mean": round(float(np.mean(p_errs)), 4),
        "pupil_err_px_median": round(float(np.median(p_errs)), 4),
        "pupil_err_rel_mean": round(float(np.mean(p_rel)), 4),
        "pupil_err_over_R_mean": round(float(np.mean(p_over_r)), 4),
        "plane_err_px_mean": round(float(np.mean(h_errs)), 4),
        "plane_err_px_median": round(float(np.median(h_errs)), 4),
        "base_true_mean": round(float(np.mean(base_true)), 4),
        "base_est_mean": round(float(np.mean(base_est)), 4),
        "per_frame": per_frame,
    }


def fit_depth_trace(scene, views, distance, *, steps=90, prior=0.01, noise=0.012, seed=0, checkpoints=CHECKPOINTS):
    """Exact mirror of src.ff_parallax.fit(..., parts=('front','back'), whole=True) with step checkpoints."""
    torch.manual_seed(seed)
    h, w = scene.alpha.shape[-2:]
    near = torch.ones_like(distance)
    region = torch.ones((h, w), device=scene.alpha.device, dtype=torch.float32)
    deep = torch.ones_like(scene.alpha)
    area = (near > 0).float().mean()
    v = {
        k: torch.zeros(1, 1, h // STEEP[k][1], w // STEEP[k][1], device=scene.alpha.device, requires_grad=True)
        for k in PARTS_DEPTH
    }
    opt = torch.optim.Adam([dict(params=[v[k]], lr=RATE[k]) for k in PARTS_DEPTH], betas=(0.9, 0.99))

    def build():
        get = lambda k: F.interpolate(v[k], (h, w), mode="bilinear", align_corners=False)
        front = scene.d[:, :1] + near * get("front")
        back = torch.minimum(scene.d[:, 1:] + near * deep * get("back"), torch.maximum(front - 0.02, scene.d[:, 1:]))
        return replace(scene, d=torch.cat([front, back], 1))

    def cost():
        total = 0.0
        for k in PARTS_DEPTH:
            q, n = STEEP[k]
            total = total + v[k].square().mean() / SPREAD[k] ** 2 + (
                v[k].diff(dim=-1).square().mean() + v[k].diff(dim=-2).square().mean()
            ) / (q * n) ** 2
        return total / area

    train = [u for i, u in enumerate(views) if i % 4 != 1]
    before = left_out(scene, views, distance, whole=True)
    snaps, times = {}, {}
    t0 = time.monotonic()
    for st in range(1, steps + 1):
        layers = build()
        chosen = torch.randperm(len(train))[:3]
        loss = sum(mismatch(layers, train[i], region, noise) for i in chosen) / len(chosen) + prior * cost()
        opt.zero_grad()
        loss.backward()
        opt.step()
        for g in opt.param_groups:
            g["lr"] *= 0.985
        if st in checkpoints:
            with torch.no_grad():
                snaps[st] = clone_layers(build())
                times[st] = time.monotonic() - t0
    final = snaps[steps]
    b_v, a_v = verdict(before, left_out(final, views, distance, whole=True))
    return snaps, times, float(b_v), float(a_v)


def main(args):
    torch.set_num_threads(2)
    kit, raft, start = Kit(args), load_raft(), time.monotonic()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    pool = kit.names[1] if args.part == "held" else kit.names[0][args.first :: 9]

    results = {}
    for name in pool[args.start : args.stop : args.step]:
        t_scene = time.monotonic()
        try:
            s, sc_flat, sc_net70 = build_flat_and_net70(kit, name)
        except ValueError as error:
            print("skipped", name, error, flush=True)
            continue

        unit, distance = args.data / "units/training" / name, s.dist.float()
        edge = torch.zeros(512 * 512, device="cuda")
        edge[torch.as_tensor(s.item.edge.astype("int64"), device="cuda")] = 1
        record = dict(
            command=s.command,
            edge=edge.view(512, 512),
            recover=rays(name, kit.data)[3].float().mean(1).cuda(),
            target=torch.as_tensor(np.array(s.item.target)).permute(2, 0, 1).reshape(4, 3, 512, 512).cuda().float() / 255,
        )
        centre = (distance[0, 0].abs() < 4).nonzero().double().mean(0).cpu().numpy()[::-1]
        radius = float(s.command[0, 1])

        base_scores = {
            "flat": score_scene(record, sc_flat, disk),
            "net70": score_scene(record, sc_net70, disk),
        }

        truth = analytic_true_views(s, unit, centre)
        raw_pic_cache = {}
        def get_pic(j):
            if j not in raw_pic_cache:
                raw_pic_cache[j] = torch.as_tensor(picture(unit, j), device="cuda").permute(2, 0, 1).float()
            return raw_pic_cache[j]

        def materialize(used):
            return [
                (*rectify(get_pic(j), h), torch.as_tensor(p, device="cuda", dtype=torch.float32))
                for j, h, p in used
            ]

        cams = {}
        cam_views = {}
        cam_found = {}
        cam_used = {}
        for cam_key, cam_scene in (("flat_cam", sc_flat), ("net70_cam", sc_net70)):
            t0 = time.monotonic()
            with torch.no_grad():
                found, path = joint_views(unit, cam_scene, distance, raft, centre)
            t_cam = time.monotonic() - t0
            used = choose(found, radius)
            d_val = safe_doubt(path, used, centre)
            ok_geo = (d_val is not None) and (d_val <= 0.2) and (len(used) >= 4)
            cam_found[cam_key] = found
            cam_used[cam_key] = used
            cams[cam_key] = {
                "solved_total": len(found),
                "k_ap": len(used),
                "frames": [int(v[0]) for v in used],
                "doubt": d_val,
                "ok_geo": bool(ok_geo),
                "residual": float(path.residual) if path is not None else None,
                "focal": float(path.focal) if path is not None else None,
                "cam_time_s": round(t_cam, 3),
                "err_selected": camera_error_stats(used, truth, radius),
                "err_all_solved": camera_error_stats(found, truth, radius),
            }
            cam_views[cam_key] = materialize(used) if len(used) >= 4 else None

        # Common selected frames diagnostic (separates pose accuracy from frame selection)
        f_frames = cams["flat_cam"]["frames"]
        n_frames = cams["net70_cam"]["frames"]
        common_sel = sorted(set(f_frames) & set(n_frames))
        f_map = {int(v[0]): v for v in cam_used["flat_cam"]}
        n_map = {int(v[0]): v for v in cam_used["net70_cam"]}
        cam_compare = {
            "same_frame_set": set(f_frames) == set(n_frames) and len(f_frames) > 0,
            "same_frame_order": f_frames == n_frames and len(f_frames) > 0,
            "n_common_selected": len(common_sel),
            "jaccard_selected": round(len(common_sel) / max(1, len(set(f_frames) | set(n_frames))), 4),
            "flat_err_on_common_sel": camera_error_stats([f_map[j] for j in common_sel], truth, radius),
            "net70_err_on_common_sel": camera_error_stats([n_map[j] for j in common_sel], truth, radius),
        }

        # Run 2x2 arms: A=(flat_cam, flat_opt), B=(flat_cam, net70_opt), C=(net70_cam, flat_opt), D=(net70_cam, net70_opt)
        arms = {}
        for arm_name, cam_key, opt_scene in (
            ("A_flatCam_flatOpt", "flat_cam", sc_flat),
            ("B_flatCam_net70Opt", "flat_cam", sc_net70),
            ("C_net70Cam_flatOpt", "net70_cam", sc_flat),
            ("D_net70Cam_net70Opt", "net70_cam", sc_net70),
        ):
            views = cam_views[cam_key]
            if views is None:
                arms[arm_name] = {"ran": False, "held": None, "opt_time_s": None, "scores_steps": {}, "scores_final": None}
                continue
            snaps, times, b_v, a_v = fit_depth_trace(
                opt_scene, views, distance, steps=args.steps, seed=args.seed, checkpoints=CHECKPOINTS
            )
            st_scores = {str(st): score_scene(record, sc_st, disk) for st, sc_st in snaps.items()}
            arms[arm_name] = {
                "ran": True,
                "held": [b_v, a_v],
                "opt_time_s": {str(st): round(times[st], 3) for st in CHECKPOINTS if st in times},
                "scores_steps": st_scores,
                "scores_final": st_scores[str(args.steps)],
            }

        results[name] = {
            "radius": round(radius, 3),
            "base": base_scores,
            "cams": cams,
            "cam_compare": cam_compare,
            "arms": arms,
        }
        db = lambda v: -10.0 * np.log10(max(v[1], 1e-12) / max(v[0], 1e-12))
        def s90(a_k, c_k):
            ok = cams[c_k]["ok_geo"] and arms[a_k]["ran"]
            sc = arms[a_k]["scores_final"] if ok else base_scores["net70"]
            return round(db(sc["near_full"]), 2)
        print(
            f"[2x2-{args.part}] {name[9:12]} ok(F/N)={int(cams['flat_cam']['ok_geo'])}{int(cams['net70_cam']['ok_geo'])} "
            f"sameOrd={int(cam_compare['same_frame_order'])} "
            f"A={s90('A_flatCam_flatOpt','flat_cam'):.2f} B={s90('B_flatCam_net70Opt','flat_cam'):.2f} "
            f"C={s90('C_net70Cam_flatOpt','net70_cam'):.2f} D={s90('D_net70Cam_net70Opt','net70_cam'):.2f} "
            f"t={time.monotonic()-t_scene:.1f}s (tot {time.monotonic()-start:.1f}s)",
            flush=True,
        )

    dump(
        args.report,
        dict(
            part=args.part,
            disparity_source="VDA_cached_route3_ff_optics",
            mask_protocol="raw-masks (GT box + <=5 interior points -> SAM 2.1 best-of-3 by GT IoU, no perturbation)",
            steps=args.steps,
            seed=args.seed,
            checkpoints=list(CHECKPOINTS),
            scenes=results,
        ),
    )


if __name__ == "__main__":
    c = parser()
    options(c)
    c.add_argument("--part", choices=("held", "fresh"), default="held")
    c.add_argument("--first", type=int, default=4)
    c.add_argument("--step", type=int, default=1)
    c.add_argument("--steps", type=int, default=90)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--report", type=Path, required=True)
    main(c.parse_args())
