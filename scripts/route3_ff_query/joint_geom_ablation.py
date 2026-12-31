"""Six-group initialization x multi-view depth-only refinement ablation + ReliefNet gate diagnostic
on existing development 3D scenes (held-30 and fresh-29). Strictly read-only with respect to
frozen src/ code and does not touch the sealed test set.

Data & Disparity Provenance (audited 2026-12-31):
  - Disparity source: early VDA cache (route3_ff_optics/prepare.py -> vda(key, frames)), NOT DP2 L.
  - Splits: held-30 = split.json['validation'] (30 internal dev units); fresh-29 = split.json['train'][4::9]
    (29-scene subsample of the 265-scene base training partition; not unseen by base networks).
  - Mask protocol: raw-masks (relief_inputs.py --raw), SAM 2.1 prompted with GT actor box + <=5 interior
    points on f030, picking best-of-3 by GT IoU (mask-assisted protocol; 0 simulated fallbacks).

Groups:
  A_flat          : flat subject (relief=0), no refine
  B_prior         : VDA cached raw prior relief (amount=1.0), no refine
  C_net70         : ReliefNet (amount=0.7), no refine
  D_flat_refine   : flat + depth-only multi-view refine (front, back, whole=True)
  E_prior_refine  : VDA cached prior + depth-only multi-view refine
  F_net70_refine  : net70 + depth-only multi-view refine

For D/E/F, evaluates BOTH:
  1. own_cam   : each init runs its own joint_views camera solve, aperture-band selection, and doubt<=0.2 gating
  2. fixed_cam : shares C_net70's camera solve & aperture-band views, recording convergence at steps (0,15,30,45,60,90)

Also computes ReliefNet `gate` correlation with true monocular depth error and true relief magnitude
on solid subject pixels (`s.solid` & `s.height`).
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
from src.ff_relief import apply as raise_front, measured
from src.ff_relief_shape import render
from src.ff_shutter import feasible
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .contour_audit import SHOTS
from .contour_data import Kit, options, rays
from .parallax_fit import choose, joint_views, picture
from .relief_data import load
from .static_width import parser

PARTS_DEPTH = ("front", "back")
CHECKPOINTS = (15, 30, 45, 60, 90)


def clone_layers(sc):
    return replace(sc, **{k: getattr(sc, k).detach().clone().float() for k in ("fg", "bg", "alpha", "d", "gs")})


@torch.no_grad()
def build_inits(kit, name):
    """Build A_flat, B_prior, C_net70 on the exact same base layers and bank, plus ReliefNet gate."""
    s = load(name, kit.masks, kit.plate, kit.query)
    h_net, gate = kit.relief(s.base, s.rgb, s.signed, s.dist, RADIUS, s.scale)
    h_prior = measured(s.signed, s.dist, RADIUS)[2][:, :1]

    def finish(height, amount):
        layer = bounded_backing(raise_front(s.base, height, amount), s.dist, s.bank)
        return clone_layers(settle_backing(layer, float(s.command[0, 1]), window=3, rounds=1))

    inits = {
        "flat": finish(h_net, 0.0),
        "prior": finish(h_prior, 1.0),
        "net70": finish(h_net, 0.7),
    }
    return s, inits, h_prior.detach(), h_net.detach(), gate.detach()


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
    snaps = {}
    t0 = time.monotonic()
    times = {}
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


def _rankdata(x):
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def _corr(a, b):
    if len(a) < 10 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


@torch.no_grad()
def gate_diagnostic(s, h_prior, h_net, gate, fixed_net_d=None):
    """Analyze how ReliefNet's per-pixel gate relates to true monocular depth error & true relief."""
    # Solid interior subject pixels where GT height is valid
    m = (s.solid[0, 0] & (s.dist[0, 0] > 2.5)).cpu().numpy()
    if m.sum() < 50:
        m = s.solid[0, 0].cpu().numpy()
    g = gate[0, 0].cpu().numpy()[m].astype(np.float64)
    true_h = s.height[0, 0].cpu().numpy()[m].astype(np.float64)
    raw_h = h_prior[0, 0].cpu().numpy()[m].astype(np.float64)
    net70_h = (0.7 * h_net[0, 0]).cpu().numpy()[m].astype(np.float64)

    err_prior = np.abs(raw_h - true_h)
    err_net70 = np.abs(net70_h - true_h)
    err_flat = np.abs(true_h)
    abs_prior = np.abs(raw_h)
    abs_net70 = np.abs(net70_h)

    # Subsample up to 8000 pixels for fast Spearman
    if len(g) > 8000:
        idx = np.linspace(0, len(g) - 1, 8000).round().astype(int)
        gs, ep, en, ef, ap = g[idx], err_prior[idx], err_net70[idx], err_flat[idx], abs_prior[idx]
    else:
        gs, ep, en, ef, ap = g, err_prior, err_net70, err_flat, abs_prior

    # Stratified quartiles by gate
    qs = np.quantile(g, [0.25, 0.5, 0.75])
    bins = [
        g <= qs[0],
        (g > qs[0]) & (g <= qs[1]),
        (g > qs[1]) & (g <= qs[2]),
        g > qs[2],
    ]
    quartiles = []
    for b in bins:
        if b.sum() == 0:
            quartiles.append(None)
        else:
            quartiles.append({
                "n": int(b.sum()),
                "gate_mean": float(g[b].mean()),
                "err_prior_mae": float(err_prior[b].mean()),
                "err_net70_mae": float(err_net70[b].mean()),
                "true_abs_relief": float(err_flat[b].mean()),
            })

    out = {
        "n_pixels": int(m.sum()),
        "gate_mean": float(g.mean()),
        "gate_std": float(g.std()),
        "scale_spread": float(s.scale[0, 0]),
        "scale_backing": float(s.scale[0, 1]),
        "mae_flat": float(err_flat.mean()),
        "mae_prior": float(err_prior.mean()),
        "mae_net70": float(err_net70.mean()),
        "pearson_gate_vs_err_prior": _corr(g, err_prior),
        "spearman_gate_vs_err_prior": _corr(_rankdata(gs), _rankdata(ep)),
        "pearson_gate_vs_err_net70": _corr(g, err_net70),
        "spearman_gate_vs_err_net70": _corr(_rankdata(gs), _rankdata(en)),
        "pearson_gate_vs_abs_true": _corr(g, err_flat),
        "spearman_gate_vs_abs_true": _corr(_rankdata(gs), _rankdata(ef)),
        "pearson_gate_vs_abs_prior": _corr(g, abs_prior),
        "spearman_gate_vs_abs_prior": _corr(_rankdata(gs), _rankdata(ap)),
        "quartiles": quartiles,
    }
    if fixed_net_d is not None:
        ref_h = (fixed_net_d[0, 0] - 1.0).cpu().numpy()[m].astype(np.float64)
        out["mae_net70_refined"] = float(np.abs(ref_h - true_h).mean())
        out["corr_gate_vs_refine_delta"] = _corr(g, np.abs(ref_h - net70_h))
    return out


def main(args):
    torch.set_num_threads(2)
    kit, raft, start = Kit(args), load_raft(), time.monotonic()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    pool = kit.names[1] if args.part == "held" else kit.names[0][args.first :: 9]

    results = {}
    for name in pool[args.start : args.stop : args.step]:
        t_scene = time.monotonic()
        try:
            s, inits, h_prior, h_net, gate = build_inits(kit, name)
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

        # Base (no refine) scores: A_flat, B_prior, C_net70
        base_scores = {
            "A_flat": score_scene(record, inits["flat"], disk),
            "B_prior": score_scene(record, inits["prior"], disk),
            "C_net70": score_scene(record, inits["net70"], disk),
        }

        # Cache source RGB images on GPU per frame index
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

        # 1) Own-camera solve & refine for flat, prior, net70
        own_cam = {}
        net70_used, net70_views, net70_doubt = [], None, None
        net70_refined_d = None
        for tag, init_key in (("D_flat", "flat"), ("E_prior", "prior"), ("F_net70", "net70")):
            t0 = time.monotonic()
            with torch.no_grad():
                found, path = joint_views(unit, inits[init_key], distance, raft, centre)
            t_cam = time.monotonic() - t0
            used = choose(found, radius)
            d_val = safe_doubt(path, used, centre)
            ok_geo = (d_val is not None) and (d_val <= 0.2) and (len(used) >= 4)
            entry = {
                "solved_total": len(found),
                "k_ap": len(used),
                "frames": [int(v[0]) for v in used],
                "doubt": d_val,
                "ok_geo": bool(ok_geo),
                "cam_time_s": round(t_cam, 3),
                "opt_time_s": None,
                "held": None,
                "scores_steps": {},
                "scores_final": None,
            }
            if len(used) >= 4:
                views = materialize(used)
                if init_key == "net70":
                    net70_used, net70_views, net70_doubt = used, views, d_val
                snaps, times, b_v, a_v = fit_depth_trace(
                    inits[init_key], views, distance, steps=args.steps, seed=args.seed, checkpoints=CHECKPOINTS
                )
                entry["held"] = [b_v, a_v]
                entry["opt_time_s"] = {str(st): round(times[st], 3) for st in CHECKPOINTS if st in times}
                for st, sc_st in snaps.items():
                    entry["scores_steps"][str(st)] = score_scene(record, sc_st, disk)
                entry["scores_final"] = entry["scores_steps"][str(args.steps)]
                if init_key == "net70":
                    net70_refined_d = snaps[args.steps].d.detach()
            elif init_key == "net70":
                net70_used, net70_doubt = used, d_val
            own_cam[tag] = entry

        # 2) Fixed-camera controlled comparison (using net70's camera solve & views for D_flat & E_prior; F_net70 reuses own_cam)
        fixed_cam = {
            "ref_doubt": net70_doubt,
            "ref_k_ap": len(net70_used),
            "ref_ok_geo": bool(net70_doubt is not None and net70_doubt <= 0.2 and len(net70_used) >= 4),
            "arms": {"F_net70": own_cam["F_net70"]},
        }
        if net70_views is not None:
            for tag, init_key in (("D_flat", "flat"), ("E_prior", "prior")):
                snaps, times, b_v, a_v = fit_depth_trace(
                    inits[init_key], net70_views, distance, steps=args.steps, seed=args.seed, checkpoints=CHECKPOINTS
                )
                steps_scores = {str(st): score_scene(record, sc_st, disk) for st, sc_st in snaps.items()}
                fixed_cam["arms"][tag] = {
                    "held": [b_v, a_v],
                    "opt_time_s": {str(st): round(times[st], 3) for st in CHECKPOINTS if st in times},
                    "scores_steps": steps_scores,
                    "scores_final": steps_scores[str(args.steps)],
                }

        # 3) ReliefNet gate diagnostic against true relief s.height
        gate_diag = gate_diagnostic(s, h_prior, h_net, gate, net70_refined_d)

        results[name] = {
            "radius": round(radius, 3),
            "base": base_scores,
            "own_cam": own_cam,
            "fixed_cam": fixed_cam,
            "gate_diag": gate_diag,
        }
        db = lambda v: -10.0 * np.log10(v[1] / v[0])
        def show_arm(tag, base_k):
            e = own_cam[tag]
            sc = e["scores_final"] if (e["ok_geo"] and e["scores_final"]) else base_scores[base_k]
            return round(db(sc["near_full"]), 2)
        print(
            f"[{args.part}] {name[9:12]} "
            f"base=({db(base_scores['A_flat']['near_full']):.2f}/{db(base_scores['B_prior']['near_full']):.2f}/{db(base_scores['C_net70']['near_full']):.2f}) "
            f"own=({show_arm('D_flat','A_flat'):.2f}/{show_arm('E_prior','B_prior'):.2f}/{show_arm('F_net70','C_net70'):.2f}) "
            f"ok=({int(own_cam['D_flat']['ok_geo'])}{int(own_cam['E_prior']['ok_geo'])}{int(own_cam['F_net70']['ok_geo'])}) "
            f"r_gp={gate_diag['spearman_gate_vs_err_prior'] and round(gate_diag['spearman_gate_vs_err_prior'],2)} "
            f"t={time.monotonic()-t_scene:.1f}s (tot {time.monotonic()-start:.1f}s)",
            flush=True,
        )

    dump(
        args.report,
        dict(
            part=args.part,
            masks=str(args.masks),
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
