"""Canonical summary aggregator for the 2026-12-31 P0+P1+P2 audit & 2x2 cross-ablation:
  - P0: disparity/mask provenance, fixed average-rank Spearman + matched-4Q gate diagnostic,
        and direct net70 45/60/90 step-budget audit
  - P1: Camera Initial Geometry (flat vs net70) x Depth Opt Init (flat vs net70) 2x2 on
        VDA held-30, VDA fresh-29, and Real Light Field (DP2 L, 13 subjects / 9 scenes),
        including GT camera geometry error and focus case breakdowns (051/172/208/046/bracelet)
  - P2: Official DP2 L held-30 (f030 + clip-level carry 2x2 + DP2 L gate diagnostic) and
        Real Light Field 25-frame carry optical + temporal stability verification (net70/D_carry/B_carry)

Writes compact reproducible JSON to 03_实验记录/records/route3-joint-geom-2x2-2026-12-31.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def db_pair(v):
    return float(-10.0 * np.log10(max(float(v[1]), 1e-12) / max(float(v[0]), 1e-12)))


def pooled_db(pairs):
    a = np.asarray(pairs, dtype=np.float64)
    return float(-10.0 * np.log10(max(a[:, 1].sum(), 1e-12) / max(a[:, 0].sum(), 1e-12)))


def paired_boot(a_vals, b_vals, *, groups=None, draws=4000, seed=7):
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    d = a - b
    if len(d) == 0:
        return None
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
        "deg_lt_1p0": int((d < -1.0).sum()),
        "worst": round(float(d.min()), 4),
    }


ARMS_2X2 = (
    ("A_flatCam_flatOpt", "flat_cam", "flat"),
    ("B_flatCam_net70Opt", "flat_cam", "net70"),
    ("C_net70Cam_flatOpt", "net70_cam", "flat"),
    ("D_net70Cam_net70Opt", "net70_cam", "net70"),
)


def summarize_vda_2x2(root: Path, part: str):
    scenes = {}
    for f in sorted(root.glob(f"{part}-2x2-[0-3].json")):
        scenes.update(json.loads(f.read_text())["scenes"])
    names = sorted(scenes)
    both_ok = [n for n in names if scenes[n]["cams"]["flat_cam"]["ok_geo"] and scenes[n]["cams"]["net70_cam"]["ok_geo"]]
    same_set = [n for n in both_ok if scenes[n]["cam_compare"]["same_frame_set"]]
    same_ord = [n for n in both_ok if scenes[n]["cam_compare"]["same_frame_order"]]
    zones = ("near_full", "near_edge", "far_full", "far_recoverable")

    def build_slice(sub, unified_net70_fb: bool):
        out = {"n": len(sub)}
        for z in zones:
            arm_vals, arm_pairs = {}, {}
            for ak, ck, ofb in ARMS_2X2:
                fb = "net70" if unified_net70_fb else ofb
                ps = [
                    scenes[n]["arms"][ak]["scores_final"][z]
                    if (scenes[n]["cams"][ck]["ok_geo"] and scenes[n]["arms"][ak]["ran"])
                    else scenes[n]["base"][fb][z]
                    for n in sub
                ]
                arm_pairs[ak] = ps
                arm_vals[ak] = [db_pair(p) for p in ps]
            zres = {
                ak: {
                    "mean": round(float(np.mean(arm_vals[ak])), 3),
                    "median": round(float(np.median(arm_vals[ak])), 3),
                    "pooled": round(pooled_db(arm_pairs[ak]), 3),
                }
                for ak, _, _ in ARMS_2X2
            }
            zres["base_flat_mean"] = round(float(np.mean([db_pair(scenes[n]["base"]["flat"][z]) for n in sub])), 3)
            zres["base_net70_mean"] = round(float(np.mean([db_pair(scenes[n]["base"]["net70"][z]) for n in sub])), 3)
            zres["paired"] = {
                "B_vs_D": paired_boot(arm_vals["B_flatCam_net70Opt"], arm_vals["D_net70Cam_net70Opt"]),
                "B_vs_A": paired_boot(arm_vals["B_flatCam_net70Opt"], arm_vals["A_flatCam_flatOpt"]),
                "A_vs_C": paired_boot(arm_vals["A_flatCam_flatOpt"], arm_vals["C_net70Cam_flatOpt"]),
                "D_vs_C": paired_boot(arm_vals["D_net70Cam_net70Opt"], arm_vals["C_net70Cam_flatOpt"]),
            }
            out[z] = zres
        return out

    # Step curves on BOTH_OK for B vs D (near_full & far_full)
    step_curves = {}
    for z in ("near_full", "near_edge", "far_full", "far_recoverable"):
        sc_z = {}
        for ak, bk in (("A_flatCam_flatOpt", "flat"), ("B_flatCam_net70Opt", "net70"), ("C_net70Cam_flatOpt", "flat"), ("D_net70Cam_net70Opt", "net70")):
            c = {"0": round(float(np.mean([db_pair(scenes[n]["base"][bk][z]) for n in both_ok])), 3)}
            for st in ("15", "30", "45", "60", "90"):
                c[st] = round(float(np.mean([db_pair(scenes[n]["arms"][ak]["scores_steps"][st][z]) for n in both_ok])), 3)
            sc_z[ak] = c
        step_curves[z] = sc_z

    # Diagnostic GT camera error
    cam_err = {}
    for lbl, sub in (("both_ok", both_ok), ("same_frame_order", same_ord)):
        def mean_e(getter):
            xs = [getter(scenes[n]) for n in sub]
            xs = [x for x in xs if x is not None]
            return round(float(np.mean(xs)), 4) if xs else None
        cam_err[lbl] = {
            "n": len(sub),
            "selected_pupil_err_px": {
                "flat_cam": mean_e(lambda s: s["cams"]["flat_cam"]["err_selected"]["pupil_err_px_mean"] if s["cams"]["flat_cam"]["err_selected"] else None),
                "net70_cam": mean_e(lambda s: s["cams"]["net70_cam"]["err_selected"]["pupil_err_px_mean"] if s["cams"]["net70_cam"]["err_selected"] else None),
            },
            "selected_plane_err_px": {
                "flat_cam": mean_e(lambda s: s["cams"]["flat_cam"]["err_selected"]["plane_err_px_mean"] if s["cams"]["flat_cam"]["err_selected"] else None),
                "net70_cam": mean_e(lambda s: s["cams"]["net70_cam"]["err_selected"]["plane_err_px_mean"] if s["cams"]["net70_cam"]["err_selected"] else None),
            },
            "common_pupil_err_px": {
                "flat_cam": mean_e(lambda s: s["cam_compare"]["flat_err_on_common_sel"]["pupil_err_px_mean"] if s["cam_compare"]["flat_err_on_common_sel"] else None),
                "net70_cam": mean_e(lambda s: s["cam_compare"]["net70_err_on_common_sel"]["pupil_err_px_mean"] if s["cam_compare"]["net70_err_on_common_sel"] else None),
            },
            "common_plane_err_px": {
                "flat_cam": mean_e(lambda s: s["cam_compare"]["flat_err_on_common_sel"]["plane_err_px_mean"] if s["cam_compare"]["flat_err_on_common_sel"] else None),
                "net70_cam": mean_e(lambda s: s["cam_compare"]["net70_err_on_common_sel"]["plane_err_px_mean"] if s["cam_compare"]["net70_err_on_common_sel"] else None),
            },
        }

    # Focus cases
    focus = {}
    for n in names:
        if any(x in n for x in ("051", "172", "208", "046")):
            sc = scenes[n]
            focus[n] = {
                "flat_ok": sc["cams"]["flat_cam"]["ok_geo"],
                "net70_ok": sc["cams"]["net70_cam"]["ok_geo"],
                "flat_doubt": sc["cams"]["flat_cam"]["doubt"],
                "net70_doubt": sc["cams"]["net70_cam"]["doubt"],
                "flat_frames": sc["cams"]["flat_cam"]["frames"],
                "net70_frames": sc["cams"]["net70_cam"]["frames"],
                "same_frame_order": sc["cam_compare"]["same_frame_order"],
                "cam_err_selected": {
                    "flat": sc["cams"]["flat_cam"]["err_selected"],
                    "net70": sc["cams"]["net70_cam"]["err_selected"],
                },
                "psnr": {
                    z: {
                        "base_flat": round(db_pair(sc["base"]["flat"][z]), 3),
                        "base_net70": round(db_pair(sc["base"]["net70"][z]), 3),
                        **{
                            ak: round(db_pair(sc["arms"][ak]["scores_final"][z]), 3)
                            if (sc["cams"][ck]["ok_geo"] and sc["arms"][ak]["ran"])
                            else round(db_pair(sc["base"]["net70"][z]), 3)
                            for ak, ck, _ in ARMS_2X2
                        },
                    }
                    for z in zones
                },
            }

    return {
        "disparity_source": "VDA_cached_route3_ff_optics",
        "mask_protocol": "raw-masks (GT box + <=5 interior pts -> SAM 2.1 best-of-3 by GT IoU, 0 simulated)",
        "n_scenes": len(names),
        "flat_cam_pass": sum(scenes[n]["cams"]["flat_cam"]["ok_geo"] for n in names),
        "net70_cam_pass": sum(scenes[n]["cams"]["net70_cam"]["ok_geo"] for n in names),
        "both_ok_count": len(both_ok),
        "same_frame_set_count": len(same_set),
        "same_frame_order_count": len(same_ord),
        "slices": {
            "full_unified_net70_fallback": build_slice(names, True),
            "full_original_4arm_fallback": build_slice(names, False),
            "both_ok_intersection": build_slice(both_ok, True),
            "both_ok_same_frame_order": build_slice(same_ord, True),
        },
        "step_curves_both_ok": step_curves,
        "gt_camera_error": cam_err,
        "focus_cases": focus,
    }


def summarize_lf_2x2(root: Path):
    subs = [json.loads(p.read_text()) for p in sorted((root / "lf_2x2").glob("*.json"))]
    groups = [s["scene"] for s in subs]
    all_rows = [(s["clip"], s["scene"], r) for s in subs for r in s["rows"]]
    both_rows = [(c, sc, r) for c, sc, r in all_rows if r["cams"]["flat_cam"]["ok_geo"] and r["cams"]["net70_cam"]["ok_geo"]]
    same_ord = [(c, sc, r) for c, sc, r in both_rows if r["cam_compare"]["same_frame_order"]]

    def sub_slice(unified_net70_fb: bool):
        out = {"n_subjects": len(subs), "n_scenes": len(set(groups))}
        for shot in ("near", "far"):
            for reg in ("full", "edge"):
                key = f"{shot}_{reg}"
                per_sub, all_p = {}, {}
                for ak, ck, ofb in ARMS_2X2:
                    fb = "net70" if unified_net70_fb else ofb
                    per_sub[ak] = [
                        float(np.mean([
                            db_pair((r["arms"][ak]["scores_final"] if (r["cams"][ck]["ok_geo"] and r["arms"][ak]["ran"]) else r["base"][fb])[shot][reg])
                            for r in s["rows"]
                        ]))
                        for s in subs
                    ]
                    all_p[ak] = [
                        (r["arms"][ak]["scores_final"] if (r["cams"][ck]["ok_geo"] and r["arms"][ak]["ran"]) else r["base"][fb])[shot][reg]
                        for _, _, r in all_rows
                    ]
                out[key] = {
                    **{
                        ak: {
                            "subject_mean": round(float(np.mean(per_sub[ak])), 3),
                            "subject_median": round(float(np.median(per_sub[ak])), 3),
                            "pooled": round(pooled_db(all_p[ak]), 3),
                        }
                        for ak, _, _ in ARMS_2X2
                    },
                    "paired_9scene_clustered": {
                        "B_vs_D": paired_boot(per_sub["B_flatCam_net70Opt"], per_sub["D_net70Cam_net70Opt"], groups=groups),
                        "B_vs_A": paired_boot(per_sub["B_flatCam_net70Opt"], per_sub["A_flatCam_flatOpt"], groups=groups),
                        "A_vs_C": paired_boot(per_sub["A_flatCam_flatOpt"], per_sub["C_net70Cam_flatOpt"], groups=groups),
                        "D_vs_C": paired_boot(per_sub["D_net70Cam_net70Opt"], per_sub["C_net70Cam_flatOpt"], groups=groups),
                    },
                }
        return out

    def frame_slice(rows_sub):
        r_grp = [sc for _, sc, _ in rows_sub]
        out = {"n_frames": len(rows_sub), "n_scenes": len(set(r_grp))}
        for shot in ("near", "far"):
            for reg in ("full", "edge"):
                key = f"{shot}_{reg}"
                vals = {ak: [db_pair(r["arms"][ak]["scores_final"][shot][reg]) for _, _, r in rows_sub] for ak, _, _ in ARMS_2X2}
                out[key] = {
                    **{ak: {"mean": round(float(np.mean(vals[ak])), 3), "median": round(float(np.median(vals[ak])), 3)} for ak, _, _ in ARMS_2X2},
                    "paired_9scene_clustered": {
                        "B_vs_D": paired_boot(vals["B_flatCam_net70Opt"], vals["D_net70Cam_net70Opt"], groups=r_grp),
                        "B_vs_A": paired_boot(vals["B_flatCam_net70Opt"], vals["A_flatCam_flatOpt"], groups=r_grp),
                    },
                }
        return out

    per_sub_tbl = []
    for s in subs:
        rows = s["rows"]
        rec = {
            "clip": s["clip"],
            "scene": s["scene"],
            "flat_ok": sum(r["cams"]["flat_cam"]["ok_geo"] for r in rows),
            "net70_ok": sum(r["cams"]["net70_cam"]["ok_geo"] for r in rows),
            "same_ord": sum(r["cam_compare"]["same_frame_order"] for r in rows if r["cams"]["flat_cam"]["ok_geo"] and r["cams"]["net70_cam"]["ok_geo"]),
        }
        for ak, ck, _ in ARMS_2X2:
            rec[f"{ak}_near"] = round(float(np.mean([
                db_pair((r["arms"][ak]["scores_final"] if (r["cams"][ck]["ok_geo"] and r["arms"][ak]["ran"]) else r["base"]["net70"])["near"]["full"])
                for r in rows
            ])), 3)
        rec["B_minus_D_near"] = round(rec["B_flatCam_net70Opt_near"] - rec["D_net70Cam_net70Opt_near"], 3)
        per_sub_tbl.append(rec)

    return {
        "disparity_source": "official_DP2_L",
        "n_subjects": len(subs),
        "n_scenes": len(set(groups)),
        "n_frames": len(all_rows),
        "flat_ok_frames": sum(r["cams"]["flat_cam"]["ok_geo"] for _, _, r in all_rows),
        "net70_ok_frames": sum(r["cams"]["net70_cam"]["ok_geo"] for _, _, r in all_rows),
        "both_ok_frames": len(both_rows),
        "same_frame_order_frames": len(same_ord),
        "slices": {
            "subject_unified_net70_fallback": sub_slice(True),
            "subject_original_4arm_fallback": sub_slice(False),
            "frame_both_ok": frame_slice(both_rows),
            "frame_both_ok_same_order": frame_slice(same_ord),
        },
        "per_subject": per_sub_tbl,
    }


def summarize_dpL_held30(root: Path):
    recs = [json.loads(p.read_text()) for p in sorted((root / "held30_dpL_2x2/scores").glob("*.json"))]
    both_f030 = [r for r in recs if r["f030_cams"]["flat_cam"]["ok_geo"] and r["f030_cams"]["net70_cam"]["ok_geo"]]
    same_ord = [r for r in both_f030 if r["f030_cam_compare"]["same_frame_order"]]
    diff_ord = [r for r in both_f030 if not r["f030_cam_compare"]["same_frame_order"]]
    clip_both = [r for r in recs if r["clip_arms"]["B_clip"]["used_clip"] and r["clip_arms"]["D_clip"]["used_clip"]]

    def f030_slice(sub, uni: bool):
        out = {"n": len(sub)}
        for shot, reg in (("near", "full"), ("near", "edge"), ("far", "full"), ("far", "recoverable")):
            key = f"{shot}_{reg}"
            vals, pairs = {}, {}
            for ak, ck, ofb in ARMS_2X2:
                fb = "net70" if uni else ofb
                ps = [
                    (r["f030_arms"][ak]["scores_final"] if (r["f030_cams"][ck]["ok_geo"] and r["f030_arms"][ak]["ran"]) else r["base"][fb])[shot][reg]
                    for r in sub
                ]
                pairs[ak] = ps
                vals[ak] = [db_pair(p) for p in ps]
            out[key] = {
                **{ak: {"mean": round(float(np.mean(vals[ak])), 3), "median": round(float(np.median(vals[ak])), 3), "pooled": round(pooled_db(pairs[ak]), 3)} for ak, _, _ in ARMS_2X2},
                "base_net70_mean": round(float(np.mean([db_pair(r["base"]["net70"][shot][reg]) for r in sub])), 3),
                "paired": {
                    "B_vs_D": paired_boot(vals["B_flatCam_net70Opt"], vals["D_net70Cam_net70Opt"]),
                    "B_vs_A": paired_boot(vals["B_flatCam_net70Opt"], vals["A_flatCam_flatOpt"]),
                },
            }
        return out

    def clip_slice(sub, uni: bool):
        out = {"n": len(sub)}
        c_arms = (("A_clip", "flat"), ("B_clip", "net70"), ("C_clip", "flat"), ("D_clip", "net70"))
        for shot, reg in (("near", "full"), ("near", "edge"), ("far", "full"), ("far", "recoverable")):
            key = f"{shot}_{reg}"
            vals, pairs = {}, {}
            for ck_arm, ofb in c_arms:
                fb = "net70" if uni else ofb
                ps = [
                    (r["clip_arms"][ck_arm]["scores"] if r["clip_arms"][ck_arm]["used_clip"] else r["base"][fb])[shot][reg]
                    for r in sub
                ]
                pairs[ck_arm] = ps
                vals[ck_arm] = [db_pair(p) for p in ps]
            out[key] = {
                **{ck_arm: {"mean": round(float(np.mean(vals[ck_arm])), 3), "median": round(float(np.median(vals[ck_arm])), 3), "pooled": round(pooled_db(pairs[ck_arm]), 3)} for ck_arm, _ in c_arms},
                "base_net70_mean": round(float(np.mean([db_pair(r["base"]["net70"][shot][reg]) for r in sub])), 3),
                "paired": {
                    "B_vs_D": paired_boot(vals["B_clip"], vals["D_clip"]),
                    "B_vs_A": paired_boot(vals["B_clip"], vals["A_clip"]),
                    "B_vs_baseNet70": paired_boot(vals["B_clip"], [db_pair(r["base"]["net70"][shot][reg]) for r in sub]),
                    "D_vs_baseNet70": paired_boot(vals["D_clip"], [db_pair(r["base"]["net70"][shot][reg]) for r in sub]),
                },
            }
        return out

    diff_ord_details = []
    for r in diff_ord:
        b_nf = db_pair(r["f030_arms"]["B_flatCam_net70Opt"]["scores_final"]["near"]["full"])
        d_nf = db_pair(r["f030_arms"]["D_net70Cam_net70Opt"]["scores_final"]["near"]["full"])
        diff_ord_details.append({
            "scene": r["scene"],
            "flat_frames": r["f030_cams"]["flat_cam"]["frames"],
            "net70_frames": r["f030_cams"]["net70_cam"]["frames"],
            "flat_pupil_err_px": r["f030_cams"]["flat_cam"]["err_selected"]["pupil_err_px_mean"],
            "net70_pupil_err_px": r["f030_cams"]["net70_cam"]["err_selected"]["pupil_err_px_mean"],
            "B_near_full": round(b_nf, 3),
            "D_near_full": round(d_nf, 3),
            "B_minus_D": round(b_nf - d_nf, 3),
        })

    gds = [r["dpL_gate_diag"] for r in recs]
    sp_p = [g["spearman_gate_vs_err_prior"] for g in gds if g["spearman_gate_vs_err_prior"] is not None]
    sp_n = [g["spearman_gate_vs_err_net70"] for g in gds if g["spearman_gate_vs_err_net70"] is not None]
    sp_t = [g["spearman_gate_vs_abs_true"] for g in gds if g["spearman_gate_vs_abs_true"] is not None]

    return {
        "disparity_source": "official_DP2_L",
        "mask_protocol": "blind_SAM2.1_bidirectional_25f (identical to sealed Track A)",
        "reference_aperture_px": 6.4,
        "n_scenes": len(recs),
        "mean_sam_f030_iou": round(float(np.mean([r["sam_f030_iou"] for r in recs])), 4),
        "f030_flat_ok": sum(r["f030_cams"]["flat_cam"]["ok_geo"] for r in recs),
        "f030_net70_ok": sum(r["f030_cams"]["net70_cam"]["ok_geo"] for r in recs),
        "f030_both_ok": len(both_f030),
        "f030_same_frame_order": len(same_ord),
        "clip_flat_ok": sum(r["clip_arms"]["B_clip"]["used_clip"] for r in recs),
        "clip_net70_ok": sum(r["clip_arms"]["D_clip"]["used_clip"] for r in recs),
        "clip_both_ok": len(clip_both),
        "f030_slices": {
            "full_unified_net70_fallback": f030_slice(recs, True),
            "full_original_4arm_fallback": f030_slice(recs, False),
            "both_ok": f030_slice(both_f030, True),
            "same_frame_order": f030_slice(same_ord, True),
        },
        "clip_carry_slices": {
            "full_unified_net70_fallback": clip_slice(recs, True),
            "full_original_4arm_fallback": clip_slice(recs, False),
            "both_ok": clip_slice(clip_both, True),
        },
        "diff_order_scenes_in_both_ok": diff_ord_details,
        "dpL_gate_diagnostic": {
            "n_total": len(gds),
            "n_constant_gate": sum(g["gate_is_constant"] for g in gds),
            "mae_flat": round(float(np.mean([g["mae_flat"] for g in gds])), 4),
            "mae_prior": round(float(np.mean([g["mae_prior"] for g in gds])), 4),
            "mae_net70": round(float(np.mean([g["mae_net70"] for g in gds])), 4),
            "spearman_prior_err": {"n_defined": len(sp_p), "mean": round(float(np.mean(sp_p)), 4), "median": round(float(np.median(sp_p)), 4)},
            "spearman_net70_err": {"n_defined": len(sp_n), "mean": round(float(np.mean(sp_n)), 4), "median": round(float(np.median(sp_n)), 4)},
            "spearman_true_abs": {"n_defined": len(sp_t), "mean": round(float(np.mean(sp_t)), 4), "median": round(float(np.median(sp_t)), 4)},
        },
    }


def summarize_lf_carry25(root: Path):
    files = sorted((root / "lf_carry25").glob("*.json"))
    subs = [json.loads(p.read_text()) for p in files]
    groups = [s["scene"] for s in subs]
    arms = ("net70", "D_carry", "B_carry")
    opt_tbl = {}
    for shot in ("near", "far"):
        for reg in ("full", "edge"):
            key = f"{shot}_{reg}"
            per_sub = {
                a: [float(np.mean([db_pair(r["scores"][a][shot][reg]) for r in s["rows"]])) for s in subs]
                for a in arms
            }
            all_p = {
                a: [r["scores"][a][shot][reg] for s in subs for r in s["rows"]]
                for a in arms
            }
            opt_tbl[key] = {
                **{a: {"subject_mean": round(float(np.mean(per_sub[a])), 3), "subject_median": round(float(np.median(per_sub[a])), 3), "pooled": round(pooled_db(all_p[a]), 3)} for a in arms},
                "paired_9scene_clustered": {
                    "B_vs_D": paired_boot(per_sub["B_carry"], per_sub["D_carry"], groups=groups),
                    "B_vs_net70": paired_boot(per_sub["B_carry"], per_sub["net70"], groups=groups),
                    "D_vs_net70": paired_boot(per_sub["D_carry"], per_sub["net70"], groups=groups),
                },
            }

    flk_tbl = {}
    for shot in ("near", "far"):
        for zone in ("rim", "fg", "bg"):
            vals = {a: [s["flicker"][a][shot][zone] for s in subs] for a in arms}
            flk_tbl[f"{shot}_{zone}"] = {
                **{a: {"mean": round(float(np.mean(vals[a])), 4), "median": round(float(np.median(vals[a])), 4)} for a in arms},
                "B_vs_D": paired_boot(vals["B_carry"], vals["D_carry"], groups=groups),
                "B_vs_net70": paired_boot(vals["B_carry"], vals["net70"], groups=groups),
            }

    foc_tbl = {}
    for metric in ("official85_smooth_max_jump_px", "official85_smooth_std_px", "proxy90_max_jump_px"):
        foc_tbl[metric] = {
            a: {
                "subject_mean": round(float(np.mean([s["focus_stats"][a][metric] for s in subs])), 4),
                "global_max": round(float(np.max([s["focus_stats"][a][metric] for s in subs])), 4),
                "worst_subject": max(subs, key=lambda s: s["focus_stats"][a][metric])["clip"],
            }
            for a in arms
        }

    per_sub_rows = [
        {
            "clip": s["clip"],
            "scene": s["scene"],
            "D_used": s["D_log"]["used"],
            "B_used": s["B_log"]["used"],
            "D_kfs": len(s["D_log"]["accepted_keyframes"]),
            "B_kfs": len(s["B_log"]["accepted_keyframes"]),
            "near_pooled": s["summary_near_pooled"],
            "far_pooled": s["summary_far_pooled"],
            "near_rim_flicker": {a: s["flicker"][a]["near"]["rim"] for a in arms},
            "focus_smooth_max_jump_px": {a: s["focus_stats"][a]["official85_smooth_max_jump_px"] for a in arms},
        }
        for s in subs
    ]

    return {
        "protocol": "25 continuous frames, stride=4 keyframes, doubt<=0.2, >=2 credible kfs, bidirectional carry, UNIT_RADIUS=6.4px",
        "n_subjects": len(subs),
        "n_scenes": len(set(groups)),
        "D_accepted_clips": sum(s["D_log"]["used"] for s in subs),
        "B_accepted_clips": sum(s["B_log"]["used"] for s in subs),
        "optical_25f": opt_tbl,
        "temporal_flicker": flk_tbl,
        "focus_stability": foc_tbl,
        "per_subject": per_sub_rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    p0 = json.loads((args.root / "p0_audit.json").read_text())
    out = {
        "experiment": "route3-joint-geom-2x2-audit-2026-12-31",
        "frozen_method_commit": "eeced1e",
        "sealed_test_touched": False,
        "p0_audit": p0,
        "p1_vda_held30": summarize_vda_2x2(args.root, "held"),
        "p1_vda_fresh29": summarize_vda_2x2(args.root, "fresh"),
        "p1_lf13_dpL_9f": summarize_lf_2x2(args.root),
        "p2_dpL_held30": summarize_dpL_held30(args.root),
        "p2_lf13_dpL_carry25": summarize_lf_carry25(args.root),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {args.out}")

    # Print key P2 LF 25f carry + diff_order_scenes
    lf25 = out["p2_lf13_dpL_carry25"]
    print(f"\n=== P2 REAL LF 25-FRAME CARRY (13 subjects / 9 scenes, D_acc={lf25['D_accepted_clips']}/13, B_acc={lf25['B_accepted_clips']}/13) ===")
    for k in ("near_full", "near_edge", "far_full", "far_edge"):
        t = lf25["optical_25f"][k]
        bd = t["paired_9scene_clustered"]["B_vs_D"]
        bn = t["paired_9scene_clustered"]["B_vs_net70"]
        print(f"  {k:10s}: net70={t['net70']['subject_mean']:.2f} D={t['D_carry']['subject_mean']:.2f} B={t['B_carry']['subject_mean']:.2f} | B-D={bd['mean_diff']:+.3f} (med {bd['median_diff']:+.3f}) {bd['ci95']} W/T/L={bd['wins']}/{bd['ties']}/{bd['losses']} deg05={bd['deg_lt_0p5']} | B-net70={bn['mean_diff']:+.3f} {bn['ci95']}")
    for k in ("near_rim", "far_rim", "near_fg"):
        f = lf25["temporal_flicker"][k]
        print(f"  flicker {k:8s}: net70={f['net70']['mean']:.3f} D={f['D_carry']['mean']:.3f} B={f['B_carry']['mean']:.3f} | B-D={f['B_vs_D']['mean_diff']:+.4f} {f['B_vs_D']['ci95']}")
    print("  focus:", json.dumps(lf25["focus_stability"]))
    print("\n=== P2 DP2 L HELD-30 DIFF-ORDER SCENES ===")
    print(json.dumps(out["p2_dpL_held30"]["diff_order_scenes_in_both_ok"], indent=2))
    print("\n=== P0-2 UPDATED CONST CHECK ===")
    for part in ("held_30", "fresh_29"):
        g = p0["p0_2_gate_diagnostic_fixed"][part]
        print(part, "const=", g["n_constant_gate_scenes"], "sp_prior=", g["spearman_gate_vs_err_prior"], "sp_net70=", g["spearman_gate_vs_err_net70"])


if __name__ == "__main__":
    main()
