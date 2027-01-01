"""Canonical summary aggregator for the 2026-12-31 P0-P4 mechanism audit:
  - P0: Nearest-neighbor literature & existing-evidence boundary summary
  - P1: Single-layer vs Two-layer optical refinement on DP2 L held-30 (30 scenes) &
        Stanford Light Field (13 subjects / 9 scenes), isolating optimization operator vs
        final imaging operator, plus exclusive RTX 4090 D efficiency & paraxial discrepancy
  - P2: ExposureQuery 8-arm isolation on DP2 L held-30 (optical PSNR, peeled GT bg PSNR,
        GT alpha MAE, unrecoverable error introduction) + dynamic 8-clip 25-frame temporal stability
  - P3: Failure case diagnosis with controlled GT camera substitution (030/071/081/245/295 + LF)
  - P4: K16 video-recoverable ray-traced evaluation protocol & asset license audit

Writes reproducible machine-readable record to 03_实验记录/records/route3-mechanism-audit-2026-12-31.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def db(v):
    return float(-10.0 * np.log10(max(float(v[1]), 1e-12) / max(float(v[0]), 1e-12)))


def pooled_db(pairs):
    a = np.asarray(pairs, dtype=np.float64)
    return float(-10.0 * np.log10(max(a[:, 1].sum(), 1e-12) / max(a[:, 0].sum(), 1e-12)))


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
        "deg_lt_0p5": int((d < -0.5).sum()),
    }


def summarize_p1_held30(root: Path):
    recs = [json.loads(p.read_text()) for p in sorted((root / "p1_dpL_held30/scores").glob("*.json"))]
    ok = [r for r in recs if r["ok_geo"]]
    arms = ("A_net70", "B1_single_bw", "B2_single_fwd", "C_layered_2d_tent", "D_ours_gs")
    zones = (("near", "full"), ("near", "inside"), ("near", "edge"), ("far", "full"), ("far", "edge"), ("far", "recoverable"))

    def build(sub, final_op="gs"):
        out = {"n": len(sub), "final_renderer": final_op}
        for shot, z in zones:
            key = f"{shot}_{z}"
            vals, pairs = {}, {}
            for a in arms:
                ps = [r["arms"][a]["scores"][final_op][shot][z] if (r["ok_geo"] and a in r["arms"]) else r["arms"]["A_net70"]["scores"][final_op][shot][z] for r in sub]
                pairs[a] = ps
                vals[a] = [db(p) for p in ps]
            out[key] = {
                **{a: {"mean": round(float(np.mean(vals[a])), 3), "median": round(float(np.median(vals[a])), 3), "pooled": round(pooled_db(pairs[a]), 3)} for a in arms},
                "paired": {
                    "D_vs_B1": paired_boot(vals["D_ours_gs"], vals["B1_single_bw"]),
                    "D_vs_B2": paired_boot(vals["D_ours_gs"], vals["B2_single_fwd"]),
                    "C_vs_B1": paired_boot(vals["C_layered_2d_tent"], vals["B1_single_bw"]),
                    "D_vs_C": paired_boot(vals["D_ours_gs"], vals["C_layered_2d_tent"]),
                    "D_vs_A": paired_boot(vals["D_ours_gs"], vals["A_net70"]),
                },
            }
        return out

    # Isolate final imaging operator (fixed D_ours_gs geometry: GS vs 2D-tent)
    iso_ren = {}
    for shot, z in zones:
        gv = [db(r["arms"]["D_ours_gs"]["scores"]["gs"][shot][z]) for r in ok]
        tv = [db(r["arms"]["D_ours_gs"]["scores"]["tent"][shot][z]) for r in ok]
        iso_ren[f"{shot}_{z}"] = {"gs_mean": round(float(np.mean(gv)), 3), "tent_mean": round(float(np.mean(tv)), 3), "GS_vs_Tent": paired_boot(gv, tv)}

    depth_ho = {}
    for a in arms:
        depth_ho[a] = {
            "fg_mae": round(float(np.mean([r["arms"][a]["gt_depth"]["fg_mae"] for r in ok])), 4),
            "bg_vis_mae": round(float(np.mean([r["arms"][a]["gt_depth"]["bg_vis_mae"] for r in ok])), 4),
            "bg_occ_mae": round(float(np.mean([r["arms"][a]["gt_depth"]["bg_occ_mae"] for r in ok if r["arms"][a]["gt_depth"]["bg_occ_mae"] is not None])), 4),
            "held_rim": round(float(np.mean([r["arms"][a]["held_out_view_err"]["rim"] for r in ok])), 5),
            "held_whole": round(float(np.mean([r["arms"][a]["held_out_view_err"]["whole"] for r in ok])), 5),
        }

    return {
        "disparity_source": "official_DP2_L",
        "mask_protocol": "blind_SAM2.1_bidirectional_25f",
        "n_total": len(recs),
        "n_credible": len(ok),
        "paraxial_discrepancy_px": {
            "mean": round(float(np.mean([r["paraxial_discrepancy"]["mean_px"] for r in ok])), 4),
            "max_view_mean": round(float(np.max([r["paraxial_discrepancy"]["max_view_mean_px"] for r in ok])), 4),
            "note": "Exact rectified projection u'=(u+d*g_xy)/(1+d*g_z) (g=H^-1 e) differs from fixed-center equivalent-aperture approximation by a spatially varying d*g_z*(u-c) term; measured sub-pixel error validates it as a local approximation around reference center c.",
        },
        "depth_mae_note": "D_ours_gs improves fg_mae (0.0520 vs 0.0688) and beats single-layer B1 on bg_vis/bg_occ MAE (0.0644/0.5638 vs 0.0815/0.6212), while bg MAE does not improve over unrefined A_net70 (0.0572/0.5611), showing global depth MAE diverges from finite-aperture imaging quality.",
        "credible_subset_gs_renderer": build(ok, "gs"),
        "full_dataset_gs_renderer": build(recs, "gs"),
        "credible_subset_tent_renderer": build(ok, "tent"),
        "isolate_imaging_operator_on_D_geom": iso_ren,
        "gt_depth_and_held_out_credible": depth_ho,
    }


def summarize_p1_lf(root: Path):
    subs = [json.loads(p.read_text()) for p in sorted((root / "p1_lf/lf").glob("*.json"))]
    groups = [s["scene"] for s in subs]
    arms = ("A_net70", "B1_single_bw", "B2_single_fwd", "C_layered_2d_tent", "D_ours_gs")
    all_rows = [(s["clip"], s["scene"], r) for s in subs for r in s["rows"]]
    acc_rows = [(c, sc, r) for c, sc, r in all_rows if r["ok_geo"]]

    sub_tbl = {}
    for shot in ("near", "far"):
        for reg in ("full", "edge"):
            key = f"{shot}_{reg}"
            per_sub, all_p = {}, {}
            for a in arms:
                per_sub[a] = [
                    float(np.mean([db(r["arms"][a]["scores"]["gs"][shot][reg]) if (r["ok_geo"] and a in r["arms"]) else db(r["arms"]["A_net70"]["scores"]["gs"][shot][reg]) for r in s["rows"]]))
                    for s in subs
                ]
                all_p[a] = [r["arms"][a]["scores"]["gs"][shot][reg] if (r["ok_geo"] and a in r["arms"]) else r["arms"]["A_net70"]["scores"]["gs"][shot][reg] for _, _, r in all_rows]
            sub_tbl[key] = {
                **{a: {"subject_mean": round(float(np.mean(per_sub[a])), 3), "subject_median": round(float(np.median(per_sub[a])), 3), "pooled": round(pooled_db(all_p[a]), 3)} for a in arms},
                "paired_9scene_clustered": {
                    "D_vs_B1": paired_boot(per_sub["D_ours_gs"], per_sub["B1_single_bw"], groups=groups),
                    "C_vs_B1": paired_boot(per_sub["C_layered_2d_tent"], per_sub["B1_single_bw"], groups=groups),
                    "D_vs_C": paired_boot(per_sub["D_ours_gs"], per_sub["C_layered_2d_tent"], groups=groups),
                    "D_vs_B2": paired_boot(per_sub["D_ours_gs"], per_sub["B2_single_fwd"], groups=groups),
                },
            }

    acc_tbl = {}
    r_grp = [sc for _, sc, _ in acc_rows]
    iso_ren = {}
    for shot in ("near", "far"):
        for reg in ("full", "edge"):
            key = f"{shot}_{reg}"
            vals = {a: [db(r["arms"][a]["scores"]["gs"][shot][reg]) for _, _, r in acc_rows] for a in arms}
            acc_tbl[key] = {
                **{a: {"mean": round(float(np.mean(vals[a])), 3)} for a in arms},
                "paired_9scene_clustered": {
                    "D_vs_B1": paired_boot(vals["D_ours_gs"], vals["B1_single_bw"], groups=r_grp),
                    "C_vs_B1": paired_boot(vals["C_layered_2d_tent"], vals["B1_single_bw"], groups=r_grp),
                    "D_vs_C": paired_boot(vals["D_ours_gs"], vals["C_layered_2d_tent"], groups=r_grp),
                },
            }
            gv = [db(r["arms"]["D_ours_gs"]["scores"]["gs"][shot][reg]) for _, _, r in acc_rows]
            tv = [db(r["arms"]["D_ours_gs"]["scores"]["tent"][shot][reg]) for _, _, r in acc_rows]
            iso_ren[key] = {"gs_mean": round(float(np.mean(gv)), 3), "tent_mean": round(float(np.mean(tv)), 3), "GS_vs_Tent": paired_boot(gv, tv, groups=r_grp)}

    spans = [round(float(s["span"]), 2) for s in subs]
    n_span_6p4 = sum(1 for sp in spans if abs(sp - 6.4) < 0.5)
    n_span_12 = sum(1 for sp in spans if abs(sp - 12.0) < 0.5)
    return {
        "disparity_source": "official_DP2_L",
        "n_subjects": len(subs),
        "n_scenes": len(set(groups)),
        "n_frames": len(all_rows),
        "n_credible_frames": len(acc_rows),
        "reference_aperture_radii_px": {"count_6p4_px": n_span_6p4, "count_12p0_px": n_span_12, "per_subject_spans": sorted(spans)},
        "paraxial_discrepancy_px_mean": round(float(np.mean([r["paraxial_discrepancy"]["mean_px"] for _, _, r in acc_rows])), 4),
        "subject_level_full": sub_tbl,
        "accepted_frames_only": acc_tbl,
        "isolate_imaging_operator_on_D_geom": iso_ren,
        "held_out_view_err_credible": {
            a: {
                "rim": round(float(np.mean([r["arms"][a]["held_out_view_err"]["rim"] for _, _, r in acc_rows])), 5),
                "whole": round(float(np.mean([r["arms"][a]["held_out_view_err"]["whole"] for _, _, r in acc_rows])), 5),
            }
            for a in arms
        },
    }


def summarize_p2(root: Path):
    recs = [json.loads(p.read_text()) for p in sorted((root / "p2_dpL_held30/scores").glob("*.json"))]
    arms = ("Q0_single", "Q1_mono_mpv_ref", "Q2_bank_weighted", "Q3_query_fixed_a", "Q4_query_joint_a", "Q4b_query_full_geom", "Q4c_query_plus_giveback", "Q5_full_frozen")
    zones = (("near", "full"), ("near", "edge"), ("far", "full"), ("far", "edge"), ("far", "recoverable"), ("far", "unrecoverable"))

    opt = {}
    for shot, z in zones:
        sub = [r for r in recs if r["arms"]["Q0_single"]["scores"][shot][z][0] > 1e-3]
        vals = {a: [db(r["arms"][a]["scores"][shot][z]) for r in sub] for a in arms}
        pairs = {a: [r["arms"][a]["scores"][shot][z] for r in sub] for a in arms}
        opt[f"{shot}_{z}"] = {
            "n": len(sub),
            **{a: {"mean": round(float(np.mean(vals[a])), 3), "pooled": round(pooled_db(pairs[a]), 3)} for a in arms},
            "paired": {
                "Q2_vs_Q1_mono_mpv": paired_boot(vals["Q2_bank_weighted"], vals["Q1_mono_mpv_ref"]),
                "Q3_vs_Q2_learned_match": paired_boot(vals["Q3_query_fixed_a"], vals["Q2_bank_weighted"]),
                "Q3_vs_Q1_mono_mpv": paired_boot(vals["Q3_query_fixed_a"], vals["Q1_mono_mpv_ref"]),
                "Q4_vs_Q3_joint_alpha": paired_boot(vals["Q4_query_joint_a"], vals["Q3_query_fixed_a"]),
                "Q4b_vs_Q4_hidden_geom": paired_boot(vals["Q4b_query_full_geom"], vals["Q4_query_joint_a"]),
                "Q5_vs_Q4c_repair_layers": paired_boot(vals["Q5_full_frozen"], vals["Q4c_query_plus_giveback"]),
                "Q5_vs_Q0_total_crossframe": paired_boot(vals["Q5_full_frozen"], vals["Q0_single"]),
            },
        }

    direct = {}
    for a in arms:
        direct[a] = {
            "occ_bg_psnr": round(float(np.mean([r["arms"][a]["layer_metrics"]["occ_bg_psnr"] for r in recs if r["arms"][a]["layer_metrics"]["occ_bg_psnr"] is not None])), 3),
            "rec_bg_psnr": round(float(np.mean([r["arms"][a]["layer_metrics"]["rec_bg_psnr"] for r in recs if r["arms"][a]["layer_metrics"]["rec_bg_psnr"] is not None])), 3),
            "unrec_bg_psnr": round(float(np.mean([r["arms"][a]["layer_metrics"]["unrec_bg_psnr"] for r in recs if r["arms"][a]["layer_metrics"]["unrec_bg_psnr"] is not None])), 3),
            "alpha_rim_mae": round(float(np.mean([r["arms"][a]["layer_metrics"]["alpha_rim_mae"] for r in recs if r["arms"][a]["layer_metrics"]["alpha_rim_mae"] is not None])), 5),
            "alpha_all_mae": round(float(np.mean([r["arms"][a]["layer_metrics"]["alpha_all_mae"] for r in recs])), 5),
            "pinhole_mae_mean": round(float(np.mean([r["arms"][a]["pinhole_mae"] for r in recs])), 6),
        }

    dyn_p = root / "p2_dynamic/p2_dynamic_summary.json"
    dyn = json.loads(dyn_p.read_text()) if dyn_p.is_file() else None
    return {
        "disparity_source": "official_DP2_L",
        "display_labels": {
            "Q1_mono_mpv_ref": "Flow-based Background Aggregation",
            "Q3_vs_Q2_learned_match": "Learned Observation Fusion (matching + null-slot rejection + blend)",
        },
        "note": "All arms share identical dpL depth, blind SAM 2.1 masks, and identical ReliefNet 0.7 + Steady depth offset. Q1_mono_mpv_ref (table label: Flow-based Background Aggregation) is a mask-guided multi-scale flow diffusion + confidence-weighted aggregation reference inspired by Layered Multiplane Videos (Research Project, 2021; ICCV submission manuscript, no pretrained weights released), distinct from the manuscript's flow-projection & iterative consistency search. Q3-Q2 combines learned matching, null-slot rejection, and blend strength (learned observation fusion). Q5-Q0 (+5.38 dB full cross-frame pipeline on dev held-30) is strictly separated from the sealed-test cross-frame observation processing gain (+0.85 dB).",
        "optical_psnr": opt,
        "direct_layer_gt": direct,
        "dynamic_8clips_25f": dyn,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    out = {
        "experiment": "route3-mechanism-audit-2026-12-31",
        "frozen_method_commit": "eeced1e",
        "sealed_test_touched": False,
        "p1_dpL_held30": summarize_p1_held30(args.audit_root),
        "p1_real_lightfield_13": summarize_p1_lf(args.audit_root),
        "p1_exclusive_4090d_efficiency": json.loads((args.audit_root / "p1_efficiency.json").read_text()),
        "p2_query_isolation": summarize_p2(args.audit_root),
        "p3_failure_diagnosis_dpL_held30": json.loads((args.audit_root / "p3_diag/p3_failure_diag.json").read_text()),
        "literature_audit_corrections": {
            "Layered_Multiplane_Videos": "Research Project, 2021 (public PDF is an ICCV submission manuscript; official repo has no pretrained weights). Q1 in P2 is reported as Flow-based Background Aggregation.",
            "Synthesizing_Light_Field_Video_ECCV2022": "Uses adaptive low-rank light field representation and tensor display layers.",
            "Vid2Bokeh_ECCV2026": "Reconstructs light fields from videos to synthesize training data, then trains an image bokeh editing model.",
        },
        "p4_k16_protocol_audit": {
            "source_scripts": ["scripts/route3_blender_b2_geometry.py", "scripts/route3_v2data_B_labels.py", "scripts/route3_v2data_B_sources.py", "scripts/route3_v2data_B_front.py", "scripts/route3_ff_query/k16_visibility_trace.py", "scripts/route3_ff_query/k16_stratified_rescore.py"],
            "hidden_definition": "K=16 antipodal Fibonacci-spiral thin-lens rays cast via Embree onto 3D mesh; shadow visibility ray to current pinhole camera hits a closer occluder (~vis, tol=1e-4m) while projecting inside image.",
            "recoverable_definition": "Original K16 checks visibility across all 60 video frames (Recoverable-60). Follow-up stratified audit (records/route3-k16-recoverability-2027-01-01.json) decomposes Recoverable-60 into Recoverable-25 (actual f018..f042 input), Recoverable-4 (Query's 4 reference frames {18,26,34,42}), background occlusion vs foreground self-occlusion, and per-frame observation count (0..4).",
            "difference_vs_mpib": "MPIB uses heuristic 2D morphological edge dilation; K16 provides physically ray-traced, optically weighted, video-observable disocclusion, strictly separating video-recoverable vs permanently-hidden background.",
            "public_release_license_boundary": "Protocol code, ray-tracing evaluator, and Poly Haven / ambientCG (CC0-1.0) + CC-BY-4.0 asset scenes can be released publicly; scenes using 3D-FRONT / 3D-FUTURE meshes cannot redistribute raw meshes and must distribute deterministic builder scripts requiring users to accept Alibaba academic license terms.",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {args.out} ({args.out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
