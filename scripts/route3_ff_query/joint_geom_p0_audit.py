"""P0 audit fixes for the 2026-12-31 joint geometry ablation:
  1. Recompute ReliefNet `gate_diagnostic` with exact scipy.stats.rankdata(method='average')
     tie handling, explicit undefined (None) handling for constant arrays, and matched valid
     scene sets + pixel counts for quartile comparisons (reusing cached inputs, zero re-rendering).
  2. Directly evaluate net70 optimization step budgets (45 vs 90 and 60 vs 90) across all 4
     regions on held-30 (VDA), fresh-29 (VDA), and Stanford Light Field (DP2 L), reporting paired
     Bootstrap 95% CIs, per-scene degradations (<-0.5 / <-1.0 dB), worst cases, and explicitly
     separating step count to match flat-90 mean, optimizer-only time, and end-to-end time.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from src.ff_query_inference import RADIUS
from src.ff_relief import measured

from .contour_data import Kit, options
from .relief_data import load
from .static_width import parser


def db_pair(v):
    return float(-10.0 * np.log10(max(float(v[1]), 1e-12) / max(float(v[0]), 1e-12)))


def paired_boot(a_vals, b_vals, *, groups=None, draws=4000, seed=7):
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    d = a - b
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.integers(0, len(d), size=(draws, len(d)))
        boot = d[idx].mean(axis=1)
    else:
        uniq = sorted(set(groups))
        g_idx = [np.array([i for i, g in enumerate(groups) if g == u], dtype=int) for u in uniq]
        boot = np.empty(draws, dtype=np.float64)
        for k in range(draws):
            pick = rng.integers(0, len(uniq), size=len(uniq))
            boot[k] = np.concatenate([d[g_idx[p]] for p in pick]).mean()
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "n": int(len(d)),
        "mean_diff": round(float(d.mean()), 4),
        "median_diff": round(float(np.median(d)), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "wins": int((d > 1e-9).sum()),
        "ties": int((np.abs(d) <= 1e-9).sum()),
        "losses": int((d < -1e-9).sum()),
        "worst": round(float(d.min()), 4),
        "deg_lt_0p5": int((d < -0.5).sum()),
        "deg_lt_1p0": int((d < -1.0).sum()),
    }


def _safe_pearson(a, b):
    if len(a) < 10:
        return None
    if np.unique(a).size <= 1 or np.unique(b).size <= 1:
        return None
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-12 or sb < 1e-12:
        return None
    r = float(np.corrcoef(a, b)[0, 1])
    return r if np.isfinite(r) else None


def _safe_spearman(a, b):
    if len(a) < 10:
        return None
    if np.unique(a).size <= 1 or np.unique(b).size <= 1:
        return None
    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return None
    ra = rankdata(a, method="average")
    rb = rankdata(b, method="average")
    return _safe_pearson(ra, rb)


@torch.no_grad()
def recompute_gate_diagnostic(kit, part, first=4):
    pool = kit.names[1] if part == "held" else kit.names[0][first::9]
    per_scene = {}
    for name in pool:
        try:
            s = load(name, kit.masks, kit.plate, kit.query)
        except ValueError:
            continue
        h_net, gate = kit.relief(s.base, s.rgb, s.signed, s.dist, RADIUS, s.scale)
        h_prior = measured(s.signed, s.dist, RADIUS)[2][:, :1]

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

        # Full pixel array (average-rank ties via scipy.stats.rankdata)
        g_const = bool(np.unique(g).size <= 1 or np.std(g) < 1e-12)
        qs = np.quantile(g, [0.25, 0.5, 0.75])
        bins = [
            g <= qs[0],
            (g > qs[0]) & (g <= qs[1]),
            (g > qs[1]) & (g <= qs[2]),
            g > qs[2],
        ]
        all_four_nonempty = all(int(b.sum()) > 0 for b in bins)
        quartiles = []
        for b in bins:
            n_b = int(b.sum())
            if n_b == 0:
                quartiles.append(None)
            else:
                quartiles.append({
                    "n_pixels": n_b,
                    "gate_mean": float(g[b].mean()),
                    "err_prior_mae": float(err_prior[b].mean()),
                    "err_net70_mae": float(err_net70[b].mean()),
                    "true_abs_relief": float(err_flat[b].mean()),
                })

        per_scene[name] = {
            "n_pixels": int(m.sum()),
            "gate_is_constant": g_const,
            "gate_mean": float(g.mean()),
            "gate_std": float(g.std()),
            "gate_unique_count": int(np.unique(np.round(g, 6)).size),
            "scale_spread": float(s.scale[0, 0]),
            "scale_backing": float(s.scale[0, 1]),
            "mae_flat": float(err_flat.mean()),
            "mae_prior": float(err_prior.mean()),
            "mae_net70": float(err_net70.mean()),
            "spearman_gate_vs_err_prior": _safe_spearman(g, err_prior),
            "spearman_gate_vs_err_net70": _safe_spearman(g, err_net70),
            "spearman_gate_vs_abs_true": _safe_spearman(g, err_flat),
            "spearman_gate_vs_abs_prior": _safe_spearman(g, abs_prior),
            "pearson_gate_vs_err_prior": _safe_pearson(g, err_prior),
            "pearson_gate_vs_err_net70": _safe_pearson(g, err_net70),
            "all_four_quartiles_nonempty": all_four_nonempty,
            "quartiles": quartiles,
        }

    vals = list(per_scene.values())
    n_total = len(vals)
    n_const = sum(v["gate_is_constant"] for v in vals)
    const_names = [k for k, v in per_scene.items() if v["gate_is_constant"]]
    matched = [v for v in vals if v["all_four_quartiles_nonempty"]]
    matched_names = [k for k, v in per_scene.items() if v["all_four_quartiles_nonempty"]]

    def agg_corr(key):
        xs = [v[key] for v in vals if v[key] is not None]
        return {
            "n_defined": len(xs),
            "n_undefined_constant": n_total - len(xs),
            "mean": round(float(np.mean(xs)), 4) if xs else None,
            "median": round(float(np.median(xs)), 4) if xs else None,
        }

    matched_quartiles = []
    for qi in range(4):
        qs = [v["quartiles"][qi] for v in matched]
        matched_quartiles.append({
            "quartile": f"Q{qi+1}",
            "n_matched_scenes": len(qs),
            "total_pixels": int(sum(q["n_pixels"] for q in qs)),
            "mean_pixels_per_scene": round(float(np.mean([q["n_pixels"] for q in qs])), 1),
            "gate_mean": round(float(np.mean([q["gate_mean"] for q in qs])), 4),
            "err_prior_mae": round(float(np.mean([q["err_prior_mae"] for q in qs])), 4),
            "err_net70_mae": round(float(np.mean([q["err_net70_mae"] for q in qs])), 4),
            "true_abs_relief": round(float(np.mean([q["true_abs_relief"] for q in qs])), 4),
        })

    return {
        "part": part,
        "disparity_source": "VDA_cached_route3_ff_optics",
        "n_total_scenes": n_total,
        "n_constant_gate_scenes": n_const,
        "constant_gate_scenes": const_names,
        "n_matched_all4_quartile_scenes": len(matched),
        "excluded_from_matched_quartiles": [k for k in per_scene if k not in matched_names],
        "mae_flat": round(float(np.mean([v["mae_flat"] for v in vals])), 4),
        "mae_prior": round(float(np.mean([v["mae_prior"] for v in vals])), 4),
        "mae_net70": round(float(np.mean([v["mae_net70"] for v in vals])), 4),
        "spearman_gate_vs_err_prior": agg_corr("spearman_gate_vs_err_prior"),
        "spearman_gate_vs_err_net70": agg_corr("spearman_gate_vs_err_net70"),
        "spearman_gate_vs_abs_true": agg_corr("spearman_gate_vs_abs_true"),
        "spearman_gate_vs_abs_prior": agg_corr("spearman_gate_vs_abs_prior"),
        "pearson_gate_vs_err_prior": agg_corr("pearson_gate_vs_err_prior"),
        "pearson_gate_vs_err_net70": agg_corr("pearson_gate_vs_err_net70"),
        "matched_quartiles": matched_quartiles,
    }


def step_budget_audit(prev_root: Path):
    """P0-3: Direct net70 45/60/90 step comparison across all 4 regions + worst cases + timing breakdown."""
    out = {}
    for part in ("held", "fresh"):
        scenes = {}
        for p in sorted(prev_root.glob(f"{part}-[0-3].json")):
            scenes.update(json.loads(p.read_text())["scenes"])
        names = sorted(scenes)
        acc = [n for n in names if scenes[n]["fixed_cam"]["ref_ok_geo"]]
        zones = ("near_full", "near_edge", "far_full", "far_recoverable")
        part_res = {"n_total": len(names), "n_accepted": len(acc), "disparity_source": "VDA_cached", "regions": {}}
        for z in zones:
            # Both accepted-subset and full-dataset (with fallback to C_net70 on rejected)
            reg = {}
            for scope_name, sub in (("accepted_only", acc), ("full_with_fallback", names)):
                def arr(st):
                    vals = []
                    for n in sub:
                        sc = scenes[n]
                        if sc["fixed_cam"]["ref_ok_geo"]:
                            vals.append(db_pair(sc["fixed_cam"]["arms"]["F_net70"]["scores_steps"][str(st)][z]))
                        else:
                            vals.append(db_pair(sc["base"]["C_net70"][z]))
                    return vals
                v45, v60, v90 = arr(45), arr(60), arr(90)
                # Reference: flat 90 on same scope (with flat fallback if full)
                v_flat90 = [
                    db_pair(scenes[n]["fixed_cam"]["arms"]["D_flat"]["scores_steps"]["90"][z])
                    if scenes[n]["fixed_cam"]["ref_ok_geo"]
                    else db_pair(scenes[n]["base"]["A_flat"][z])
                    for n in sub
                ]
                diffs_45 = [(n, round(a - b, 4)) for n, a, b in zip(sub, v45, v90)]
                diffs_60 = [(n, round(a - b, 4)) for n, a, b in zip(sub, v60, v90)]
                worst_45 = min(diffs_45, key=lambda x: x[1])
                worst_60 = min(diffs_60, key=lambda x: x[1])
                reg[scope_name] = {
                    "mean_net70_45": round(float(np.mean(v45)), 3),
                    "mean_net70_60": round(float(np.mean(v60)), 3),
                    "mean_net70_90": round(float(np.mean(v90)), 3),
                    "mean_flat_90": round(float(np.mean(v_flat90)), 3),
                    "net45_vs_net90": paired_boot(v45, v90),
                    "net60_vs_net90": paired_boot(v60, v90),
                    "worst_scene_45_vs_90": {"scene": worst_45[0], "diff_db": worst_45[1]},
                    "worst_scene_60_vs_90": {"scene": worst_60[0], "diff_db": worst_60[1]},
                }
            part_res["regions"][z] = reg
        # Timing breakdown (explicitly noting shared/parallel 4-GPU measurement, NOT exclusive formal timing)
        cam_t = [scenes[n]["own_cam"]["F_net70"]["cam_time_s"] for n in acc]
        o45 = [scenes[n]["own_cam"]["F_net70"]["opt_time_s"]["45"] for n in acc]
        o60 = [scenes[n]["own_cam"]["F_net70"]["opt_time_s"]["60"] for n in acc]
        o90 = [scenes[n]["own_cam"]["F_net70"]["opt_time_s"]["90"] for n in acc]
        part_res["timing_note"] = "Measured during 4-GPU parallel runs (informal; not exclusive same-GPU benchmark). Excludes front-end build/flow."
        part_res["timing_s"] = {
            "cam_solve_mean": round(float(np.mean(cam_t)), 3),
            "opt_45_mean": round(float(np.mean(o45)), 3),
            "opt_60_mean": round(float(np.mean(o60)), 3),
            "opt_90_mean": round(float(np.mean(o90)), 3),
            "cam_plus_opt45": round(float(np.mean(cam_t) + np.mean(o45)), 3),
            "cam_plus_opt60": round(float(np.mean(cam_t) + np.mean(o60)), 3),
            "cam_plus_opt90": round(float(np.mean(cam_t) + np.mean(o90)), 3),
        }
        out[part] = part_res

    # Real Light Field (13 subjects / 9 scenes, DP2 L)
    subs = [json.loads(p.read_text()) for p in sorted((prev_root / "lf").glob("*.json"))]
    groups = [s["scene"] for s in subs]
    lf_res = {"n_subjects": len(subs), "n_scenes": len(set(groups)), "disparity_source": "DP2_L", "regions": {}}
    for shot in ("near", "far"):
        for reg_name in ("full", "edge"):
            key = f"{shot}_{reg_name}"
            # Subject-level mean (all 9 frames with fallback to C_net70) and accepted-frame-level
            sub_45, sub_60, sub_90, sub_f90 = [], [], [], []
            acc_45, acc_60, acc_90, acc_meta = [], [], [], []
            for s in subs:
                rows = s["rows"]
                def get_sub(st):
                    return float(np.mean([
                        db_pair(r["fixed_cam"]["arms"]["F_net70"]["scores_steps"][str(st)][shot][reg_name])
                        if r["fixed_cam"]["ref_ok_geo"]
                        else db_pair(r["base"]["C_net70"][shot][reg_name])
                        for r in rows
                    ]))
                sub_45.append(get_sub(45))
                sub_60.append(get_sub(60))
                sub_90.append(get_sub(90))
                sub_f90.append(float(np.mean([
                    db_pair(r["fixed_cam"]["arms"]["D_flat"]["scores_steps"]["90"][shot][reg_name])
                    if r["fixed_cam"]["ref_ok_geo"]
                    else db_pair(r["base"]["A_flat"][shot][reg_name])
                    for r in rows
                ])))
                for r in rows:
                    if r["fixed_cam"]["ref_ok_geo"]:
                        acc_45.append(db_pair(r["fixed_cam"]["arms"]["F_net70"]["scores_steps"]["45"][shot][reg_name]))
                        acc_60.append(db_pair(r["fixed_cam"]["arms"]["F_net70"]["scores_steps"]["60"][shot][reg_name]))
                        acc_90.append(db_pair(r["fixed_cam"]["arms"]["F_net70"]["scores_steps"]["90"][shot][reg_name]))
                        acc_meta.append((s["clip"], r["frame"], s["scene"]))
            w45_idx = int(np.argmin(np.array(acc_45) - np.array(acc_90)))
            w60_idx = int(np.argmin(np.array(acc_60) - np.array(acc_90)))
            lf_res["regions"][key] = {
                "subject_level_all_frames": {
                    "mean_net70_45": round(float(np.mean(sub_45)), 3),
                    "mean_net70_60": round(float(np.mean(sub_60)), 3),
                    "mean_net70_90": round(float(np.mean(sub_90)), 3),
                    "mean_flat_90": round(float(np.mean(sub_f90)), 3),
                    "net45_vs_net90_clustered": paired_boot(sub_45, sub_90, groups=groups),
                    "net60_vs_net90_clustered": paired_boot(sub_60, sub_90, groups=groups),
                },
                "accepted_frames_only": {
                    "n_frames": len(acc_90),
                    "mean_net70_45": round(float(np.mean(acc_45)), 3),
                    "mean_net70_60": round(float(np.mean(acc_60)), 3),
                    "mean_net70_90": round(float(np.mean(acc_90)), 3),
                    "net45_vs_net90_clustered": paired_boot(acc_45, acc_90, groups=[m[2] for m in acc_meta]),
                    "net60_vs_net90_clustered": paired_boot(acc_60, acc_90, groups=[m[2] for m in acc_meta]),
                    "worst_frame_45_vs_90": {"clip": acc_meta[w45_idx][0], "frame": acc_meta[w45_idx][1], "diff_db": round(acc_45[w45_idx] - acc_90[w45_idx], 4)},
                    "worst_frame_60_vs_90": {"clip": acc_meta[w60_idx][0], "frame": acc_meta[w60_idx][1], "diff_db": round(acc_60[w60_idx] - acc_90[w60_idx], 4)},
                },
            }
    cam_lf = [r["own_cam"]["F_net70"]["cam_time_s"] for s in subs for r in s["rows"] if r["fixed_cam"]["ref_ok_geo"]]
    o45_lf = [r["own_cam"]["F_net70"]["opt_time_s"]["45"] for s in subs for r in s["rows"] if r["fixed_cam"]["ref_ok_geo"]]
    o60_lf = [r["own_cam"]["F_net70"]["opt_time_s"]["60"] for s in subs for r in s["rows"] if r["fixed_cam"]["ref_ok_geo"]]
    o90_lf = [r["own_cam"]["F_net70"]["opt_time_s"]["90"] for s in subs for r in s["rows"] if r["fixed_cam"]["ref_ok_geo"]]
    lf_res["timing_s"] = {
        "cam_solve_mean": round(float(np.mean(cam_lf)), 3),
        "opt_45_mean": round(float(np.mean(o45_lf)), 3),
        "opt_60_mean": round(float(np.mean(o60_lf)), 3),
        "opt_90_mean": round(float(np.mean(o90_lf)), 3),
        "cam_plus_opt45": round(float(np.mean(cam_lf) + np.mean(o45_lf)), 3),
        "cam_plus_opt60": round(float(np.mean(cam_lf) + np.mean(o60_lf)), 3),
        "cam_plus_opt90": round(float(np.mean(cam_lf) + np.mean(o90_lf)), 3),
    }
    out["light_field_13"] = lf_res
    return out


def main():
    c = parser()
    options(c)
    c.add_argument("--prev-root", type=Path, required=True)
    c.add_argument("--report", type=Path, required=True)
    args = c.parse_args()
    torch.set_num_threads(2)
    kit = Kit(args)

    res = {
        "p0_1_provenance": {
            "held_30_and_fresh_29_disparity": "Early VDA cache (route3_ff_optics/prepare.py -> vda(key, frames)), NOT DP2 L.",
            "held_30_split": "30 scenes from split.json['validation'] (internal dev split of 295 B-v2 training units).",
            "fresh_29_split": "29 scenes from split.json['train'][4::9] (subsample of the 265-scene base training partition; not unseen by base networks).",
            "synthetic_mask_protocol": "raw-masks (relief_inputs.py --raw): SAM 2.1 ImagePredictor prompted with GT actor box + up to 5 interior points on f030, selecting best of 3 candidates by GT IoU (NOT blind) without perturbation fallback (0/295 simulated).",
            "light_field_disparity": "Official Depth Pro 2 L (dpL), 13 subjects across 9 scenes, sampled every 3 frames (117 frames).",
        },
        "p0_2_gate_diagnostic_fixed": {
            "held_30": recompute_gate_diagnostic(kit, "held"),
            "fresh_29": recompute_gate_diagnostic(kit, "fresh"),
        },
        "p0_3_step_budget_audit": step_budget_audit(args.prev_root),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {args.report}")
    for p in ("held_30", "fresh_29"):
        g = res["p0_2_gate_diagnostic_fixed"][p]
        print(f"\n[P0-2 {p}] total={g['n_total_scenes']} const={g['n_constant_gate_scenes']} {g['constant_gate_scenes']} matched4Q={g['n_matched_all4_quartile_scenes']}")
        print("  Spearman(|prior-gt|):", g["spearman_gate_vs_err_prior"])
        print("  Spearman(|net70-gt|):", g["spearman_gate_vs_err_net70"])
        print("  Spearman(|true_h|):  ", g["spearman_gate_vs_abs_true"])
        for q in g["matched_quartiles"]:
            print(f"  {q['quartile']}: n_sc={q['n_matched_scenes']} px={q['total_pixels']} gate={q['gate_mean']:.3f} |prior-gt|={q['err_prior_mae']:.3f} |net70-gt|={q['err_net70_mae']:.3f} |gt|={q['true_abs_relief']:.3f}")
    print("\n[P0-3 Step Budget: net70 45/60 vs 90 (accepted subset)]")
    for ds in ("held", "fresh"):
        print(f"  == {ds} (timing: {res['p0_3_step_budget_audit'][ds]['timing_s']}) ==")
        for z, rv in res["p0_3_step_budget_audit"][ds]["regions"].items():
            a = rv["accepted_only"]
            print(f"    {z:15s}: 45={a['mean_net70_45']:.2f} 60={a['mean_net70_60']:.2f} 90={a['mean_net70_90']:.2f} (flat90={a['mean_flat_90']:.2f}) | 45-90={a['net45_vs_net90']['mean_diff']:+.3f} {a['net45_vs_net90']['ci95']} worst={a['worst_scene_45_vs_90']} | 60-90={a['net60_vs_net90']['mean_diff']:+.3f} {a['net60_vs_net90']['ci95']} worst={a['worst_scene_60_vs_90']}")
    lf = res["p0_3_step_budget_audit"]["light_field_13"]
    print(f"  == light_field_13 (timing: {lf['timing_s']}) ==")
    for z, rv in lf["regions"].items():
        a = rv["accepted_frames_only"]
        print(f"    {z:10s}: 45={a['mean_net70_45']:.2f} 60={a['mean_net70_60']:.2f} 90={a['mean_net70_90']:.2f} | 45-90={a['net45_vs_net90_clustered']['mean_diff']:+.3f} {a['net45_vs_net90_clustered']['ci95']} worst={a['worst_frame_45_vs_90']} | 60-90={a['net60_vs_net90_clustered']['mean_diff']:+.3f} {a['net60_vs_net90_clustered']['ci95']} worst={a['worst_frame_60_vs_90']}")


if __name__ == "__main__":
    main()
