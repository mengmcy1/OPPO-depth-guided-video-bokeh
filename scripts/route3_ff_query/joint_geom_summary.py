"""Aggregate 6-arm initialization x multi-view depth refinement ablation results across
held-30 (30 scenes), fresh-29 (29 scenes), and Stanford Light Field (13 subjects / 9 scenes),
plus ReliefNet gate diagnostic, writing a compact reproducible JSON record.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def db_pair(v):
    return float(-10.0 * np.log10(max(float(v[1]), 1e-12) / max(float(v[0]), 1e-12)))


def pooled_db(arr):
    a = np.asarray(arr, dtype=np.float64)
    return float(-10.0 * np.log10(max(a[:, 1].sum(), 1e-12) / max(a[:, 0].sum(), 1e-12)))


def paired_boot(a_vals, b_vals, *, groups=None, draws=4000, seed=7):
    """Mean diff (a - b), median diff, win count, and 95% Bootstrap CI (clustered by `groups` if given)."""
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
            vals = np.concatenate([d[g_idx[p]] for p in pick])
            boot[k] = vals.mean()
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "n": int(len(d)),
        "mean_diff": round(float(d.mean()), 4),
        "median_diff": round(float(np.median(d)), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "wins": int((d > 1e-9).sum()),
        "ties": int((np.abs(d) <= 1e-9).sum()),
        "losses": int((d < -1e-9).sum()),
    }


def summarize_synth_part(root: Path, part: str):
    scenes = {}
    for p in sorted(root.glob(f"{part}-[0-3].json")):
        scenes.update(json.loads(p.read_text())["scenes"])
    names = sorted(scenes)
    acc_names = [n for n in names if scenes[n]["fixed_cam"]["ref_ok_geo"]]
    rej_names = [n for n in names if not scenes[n]["fixed_cam"]["ref_ok_geo"]]

    zones = ("near_full", "near_edge", "far_full", "far_recoverable")
    # Build per-scene score maps
    def get_pair(n, arm, zone):
        sc = scenes[n]
        if arm in ("A_flat", "B_prior", "C_net70"):
            return sc["base"][arm][zone]
        if arm.endswith("_own"):
            base_map = {"D_flat_own": ("D_flat", "A_flat"), "E_prior_own": ("E_prior", "B_prior"), "F_net70_own": ("F_net70", "C_net70")}
            tag, bk = base_map[arm]
            e = sc["own_cam"][tag]
            return e["scores_final"][zone] if (e["ok_geo"] and e["scores_final"]) else sc["base"][bk][zone]
        if arm.endswith("_fix90"):
            base_map = {"D_flat_fix90": ("D_flat", "A_flat"), "E_prior_fix90": ("E_prior", "B_prior"), "F_net70_fix90": ("F_net70", "C_net70")}
            tag, bk = base_map[arm]
            e = sc["fixed_cam"]["arms"].get(tag)
            return e["scores_final"][zone] if (sc["fixed_cam"]["ref_ok_geo"] and e and e["scores_final"]) else sc["base"][bk][zone]
        raise ValueError(arm)

    all_arms = ("A_flat", "B_prior", "C_net70", "D_flat_own", "E_prior_own", "F_net70_own", "D_flat_fix90", "E_prior_fix90", "F_net70_fix90")
    tables = {}
    for split_name, sub in (("all", names), ("accepted_ref_ok", acc_names), ("rejected_fallback", rej_names)):
        tbl = {}
        for z in zones:
            zt = {}
            for a in all_arms:
                pairs = [get_pair(n, a, z) for n in sub]
                dbs = [db_pair(v) for v in pairs]
                zt[a] = {
                    "mean": round(float(np.mean(dbs)), 3),
                    "median": round(float(np.median(dbs)), 3),
                    "pooled": round(pooled_db(pairs), 3),
                }
            # Key paired CIs
            def arr(a): return [db_pair(get_pair(n, a, z)) for n in sub]
            zt["paired"] = {
                "F_own_vs_D_own": paired_boot(arr("F_net70_own"), arr("D_flat_own")),
                "F_own_vs_E_own": paired_boot(arr("F_net70_own"), arr("E_prior_own")),
                "F_own_vs_C_net70": paired_boot(arr("F_net70_own"), arr("C_net70")),
                "D_own_vs_A_flat": paired_boot(arr("D_flat_own"), arr("A_flat")),
                "D_own_vs_C_net70": paired_boot(arr("D_flat_own"), arr("C_net70")),
                "F_fix90_vs_D_fix90": paired_boot(arr("F_net70_fix90"), arr("D_flat_fix90")),
                "F_fix90_vs_E_fix90": paired_boot(arr("F_net70_fix90"), arr("E_prior_fix90")),
            }
            tbl[z] = zt
        tables[split_name] = tbl

    # Pass rate, degradation, timing per own_cam arm
    own_stats = {}
    for tag, bk in (("D_flat", "A_flat"), ("E_prior", "B_prior"), ("F_net70", "C_net70")):
        passed = [n for n in names if scenes[n]["own_cam"][tag]["ok_geo"]]
        diffs_nf = [db_pair(get_pair(n, f"{tag}_own", "near_full")) - db_pair(scenes[n]["base"][bk]["near_full"]) for n in names]
        diffs_ff = [db_pair(get_pair(n, f"{tag}_own", "far_full")) - db_pair(scenes[n]["base"][bk]["far_full"]) for n in names]
        cam_ts = [scenes[n]["own_cam"][tag]["cam_time_s"] for n in names]
        opt90_ts = [scenes[n]["own_cam"][tag]["opt_time_s"]["90"] for n in names if scenes[n]["own_cam"][tag]["opt_time_s"]]
        opt45_ts = [scenes[n]["own_cam"][tag]["opt_time_s"]["45"] for n in names if scenes[n]["own_cam"][tag]["opt_time_s"]]
        own_stats[tag] = {
            "pass_count": len(passed),
            "total": len(names),
            "pass_rate": round(len(passed) / len(names), 4),
            "near_full_gain_mean": round(float(np.mean(diffs_nf)), 3),
            "near_full_worst": round(float(np.min(diffs_nf)), 3),
            "near_full_deg_lt_0p5": int(sum(d < -0.5 for d in diffs_nf)),
            "near_full_deg_lt_1p0": int(sum(d < -1.0 for d in diffs_nf)),
            "far_full_gain_mean": round(float(np.mean(diffs_ff)), 3),
            "far_full_worst": round(float(np.min(diffs_ff)), 3),
            "cam_time_mean_s": round(float(np.mean(cam_ts)), 3),
            "opt45_time_mean_s": round(float(np.mean(opt45_ts)), 3) if opt45_ts else None,
            "opt90_time_mean_s": round(float(np.mean(opt90_ts)), 3) if opt90_ts else None,
        }

    # Convergence curves on accepted_ref_ok subset (fixed_cam)
    conv = {}
    for z in ("near_full", "near_edge", "far_full", "far_recoverable"):
        cz = {}
        for tag, bk in (("D_flat", "A_flat"), ("E_prior", "B_prior"), ("F_net70", "C_net70")):
            curve = {"0": round(float(np.mean([db_pair(scenes[n]["base"][bk][z]) for n in acc_names])), 3)}
            for st in ("15", "30", "45", "60", "90"):
                curve[st] = round(float(np.mean([db_pair(scenes[n]["fixed_cam"]["arms"][tag]["scores_steps"][st][z]) for n in acc_names])), 3)
            cz[tag] = curve
        conv[z] = cz

    # Gate diagnostic
    gds = [scenes[n]["gate_diag"] for n in names]
    def gstat(k):
        xs = [g[k] for g in gds if g.get(k) is not None]
        return {"mean": round(float(np.mean(xs)), 4), "median": round(float(np.median(xs)), 4), "n": len(xs)}

    quarts = []
    for qi in range(4):
        qs = [g["quartiles"][qi] for g in gds if g["quartiles"][qi] is not None]
        quarts.append({
            "quartile": f"Q{qi+1}",
            "gate_mean": round(float(np.mean([q["gate_mean"] for q in qs])), 4),
            "err_prior_mae": round(float(np.mean([q["err_prior_mae"] for q in qs])), 4),
            "err_net70_mae": round(float(np.mean([q["err_net70_mae"] for q in qs])), 4),
            "true_abs_relief": round(float(np.mean([q["true_abs_relief"] for q in qs])), 4),
        })
    gate_summary = {
        "n_scenes": len(gds),
        "mae_flat": round(float(np.mean([g["mae_flat"] for g in gds])), 4),
        "mae_prior": round(float(np.mean([g["mae_prior"] for g in gds])), 4),
        "mae_net70": round(float(np.mean([g["mae_net70"] for g in gds])), 4),
        "mae_net70_refined": gstat("mae_net70_refined"),
        "spearman_gate_vs_err_prior": gstat("spearman_gate_vs_err_prior"),
        "spearman_gate_vs_err_net70": gstat("spearman_gate_vs_err_net70"),
        "spearman_gate_vs_abs_true": gstat("spearman_gate_vs_abs_true"),
        "spearman_gate_vs_abs_prior": gstat("spearman_gate_vs_abs_prior"),
        "corr_gate_vs_refine_delta": gstat("corr_gate_vs_refine_delta"),
        "quartiles": quarts,
    }

    return {
        "n_scenes": len(names),
        "n_accepted_ref_ok": len(acc_names),
        "n_rejected_ref_ok": len(rej_names),
        "tables": tables,
        "own_cam_stats": own_stats,
        "fixed_cam_convergence": conv,
        "gate_diagnostic": gate_summary,
    }


def summarize_lf(root: Path):
    files = sorted((root / "lf").glob("*.json"))
    subs = [json.loads(p.read_text()) for p in files]
    scenes_groups = [s["scene"] for s in subs]
    all_rows = [(s["clip"], s["scene"], r) for s in subs for r in s["rows"]]

    def frame_pair(r, arm, shot, region):
        if arm in ("A_flat", "B_prior", "C_net70"):
            return r["base"][arm][shot][region]
        if arm.endswith("_own"):
            mp = {"D_flat_own": ("D_flat", "A_flat"), "E_prior_own": ("E_prior", "B_prior"), "F_net70_own": ("F_net70", "C_net70")}
            tag, bk = mp[arm]
            e = r["own_cam"][tag]
            return e["scores_final"][shot][region] if (e["ok_geo"] and e["scores_final"]) else r["base"][bk][shot][region]
        if arm.endswith("_fix90"):
            mp = {"D_flat_fix90": ("D_flat", "A_flat"), "E_prior_fix90": ("E_prior", "B_prior"), "F_net70_fix90": ("F_net70", "C_net70")}
            tag, bk = mp[arm]
            e = r["fixed_cam"]["arms"].get(tag)
            return e["scores_final"][shot][region] if (r["fixed_cam"]["ref_ok_geo"] and e and e["scores_final"]) else r["base"][bk][shot][region]
        raise ValueError(arm)

    all_arms = ("A_flat", "B_prior", "C_net70", "D_flat_own", "E_prior_own", "F_net70_own", "D_flat_fix90", "E_prior_fix90", "F_net70_fix90")
    sub_tables = {}
    for shot in ("near", "far"):
        for reg in ("full", "edge"):
            key = f"{shot}_{reg}"
            st = {}
            per_sub = {a: [] for a in all_arms}
            for s in subs:
                for a in all_arms:
                    per_sub[a].append(float(np.mean([db_pair(frame_pair(r, a, shot, reg)) for r in s["rows"]])))
            for a in all_arms:
                all_pairs = [frame_pair(r, a, shot, reg) for _, _, r in all_rows]
                st[a] = {
                    "subject_mean": round(float(np.mean(per_sub[a])), 3),
                    "subject_median": round(float(np.median(per_sub[a])), 3),
                    "pooled": round(pooled_db(all_pairs), 3),
                }
            st["paired_9scene_clustered"] = {
                "F_own_vs_D_own": paired_boot(per_sub["F_net70_own"], per_sub["D_flat_own"], groups=scenes_groups),
                "F_own_vs_E_own": paired_boot(per_sub["F_net70_own"], per_sub["E_prior_own"], groups=scenes_groups),
                "F_own_vs_C_net70": paired_boot(per_sub["F_net70_own"], per_sub["C_net70"], groups=scenes_groups),
                "D_own_vs_A_flat": paired_boot(per_sub["D_flat_own"], per_sub["A_flat"], groups=scenes_groups),
                "D_own_vs_C_net70": paired_boot(per_sub["D_flat_own"], per_sub["C_net70"], groups=scenes_groups),
                "F_fix90_vs_D_fix90": paired_boot(per_sub["F_net70_fix90"], per_sub["D_flat_fix90"], groups=scenes_groups),
            }
            sub_tables[key] = st

    # Per-subject table (near_full & far_full)
    per_subject = []
    for s in subs:
        rows = s["rows"]
        rec = {
            "clip": s["clip"],
            "scene": s["scene"],
            "n_frames": len(rows),
            "acc_D": sum(r["own_cam"]["D_flat"]["ok_geo"] for r in rows),
            "acc_E": sum(r["own_cam"]["E_prior"]["ok_geo"] for r in rows),
            "acc_F": sum(r["own_cam"]["F_net70"]["ok_geo"] for r in rows),
        }
        for shot in ("near", "far"):
            for a in ("A_flat", "B_prior", "C_net70", "D_flat_own", "E_prior_own", "F_net70_own"):
                rec[f"{a}_{shot}"] = round(float(np.mean([db_pair(frame_pair(r, a, shot, "full")) for r in rows])), 3)
        per_subject.append(rec)

    # Frame-level pass rates, degradations, timing
    own_stats = {}
    for tag, bk in (("D_flat", "A_flat"), ("E_prior", "B_prior"), ("F_net70", "C_net70")):
        passed = [r for _, _, r in all_rows if r["own_cam"][tag]["ok_geo"]]
        diffs_nf = [db_pair(frame_pair(r, f"{tag}_own", "near", "full")) - db_pair(r["base"][bk]["near"]["full"]) for _, _, r in all_rows]
        cam_ts = [r["own_cam"][tag]["cam_time_s"] for _, _, r in all_rows]
        opt45 = [r["own_cam"][tag]["opt_time_s"]["45"] for _, _, r in all_rows if r["own_cam"][tag]["opt_time_s"]]
        opt90 = [r["own_cam"][tag]["opt_time_s"]["90"] for _, _, r in all_rows if r["own_cam"][tag]["opt_time_s"]]
        own_stats[tag] = {
            "pass_frames": len(passed),
            "total_frames": len(all_rows),
            "pass_rate": round(len(passed) / len(all_rows), 4),
            "frame_near_full_gain_mean": round(float(np.mean(diffs_nf)), 3),
            "frame_near_full_worst": round(float(np.min(diffs_nf)), 3),
            "frame_deg_lt_0p5": int(sum(d < -0.5 for d in diffs_nf)),
            "frame_deg_lt_1p0": int(sum(d < -1.0 for d in diffs_nf)),
            "cam_time_mean_s": round(float(np.mean(cam_ts)), 3),
            "opt45_time_mean_s": round(float(np.mean(opt45)), 3) if opt45 else None,
            "opt90_time_mean_s": round(float(np.mean(opt90)), 3) if opt90 else None,
        }

    # Convergence on accepted frames (fixed_cam)
    acc_rows = [(c, sc, r) for c, sc, r in all_rows if r["fixed_cam"]["ref_ok_geo"]]
    rej_rows = [(c, sc, r) for c, sc, r in all_rows if not r["fixed_cam"]["ref_ok_geo"]]
    conv = {}
    for shot in ("near", "far"):
        for reg in ("full", "edge"):
            cz = {}
            for tag, bk in (("D_flat", "A_flat"), ("E_prior", "B_prior"), ("F_net70", "C_net70")):
                curve = {"0": round(float(np.mean([db_pair(r["base"][bk][shot][reg]) for _, _, r in acc_rows])), 3)}
                for st in ("15", "30", "45", "60", "90"):
                    curve[st] = round(float(np.mean([db_pair(r["fixed_cam"]["arms"][tag]["scores_steps"][st][shot][reg]) for _, _, r in acc_rows])), 3)
                cz[tag] = curve
            conv[f"{shot}_{reg}"] = cz

    # Frame-level accepted vs rejected breakdown
    frame_splits = {}
    for sp_name, subset in (("accepted_frames", acc_rows), ("rejected_frames", rej_rows)):
        fs = {"n_frames": len(subset)}
        for shot in ("near", "far"):
            for reg in ("full", "edge"):
                fs[f"{shot}_{reg}"] = {
                    a: round(float(np.mean([db_pair(frame_pair(r, a, shot, reg)) for _, _, r in subset])), 3)
                    for a in ("A_flat", "B_prior", "C_net70", "D_flat_fix90", "E_prior_fix90", "F_net70_fix90")
                }
        frame_splits[sp_name] = fs

    return {
        "n_subjects": len(subs),
        "n_scenes": len(set(scenes_groups)),
        "n_frames": len(all_rows),
        "n_accepted_frames_ref_ok": len(acc_rows),
        "n_rejected_frames_ref_ok": len(rej_rows),
        "subject_tables": sub_tables,
        "per_subject": per_subject,
        "own_cam_stats": own_stats,
        "fixed_cam_convergence_accepted_frames": conv,
        "frame_splits": frame_splits,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    out = {
        "experiment": "route3-joint-geom-ablation-2026-12-31",
        "frozen_method_commit": "eeced1e",
        "sealed_test_touched": False,
        "held_30": summarize_synth_part(args.root, "held"),
        "fresh_29": summarize_synth_part(args.root, "fresh"),
        "light_field_13": summarize_lf(args.root),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {args.out}")

    # Concise stdout verification printout
    for k in ("held_30", "fresh_29"):
        d = out[k]
        print(f"\n=== {k.upper()} (N={d['n_scenes']}, acc={d['n_accepted_ref_ok']}, rej={d['n_rejected_ref_ok']}) ===")
        for z in ("near_full", "near_edge", "far_full", "far_recoverable"):
            t = d["tables"]["all"][z]
            p_fd = t["paired"]["F_own_vs_D_own"]
            p_fe = t["paired"]["F_own_vs_E_own"]
            p_dc = t["paired"]["D_own_vs_C_net70"]
            print(f"  ALL {z:15s}: A={t['A_flat']['mean']:.2f} B={t['B_prior']['mean']:.2f} C={t['C_net70']['mean']:.2f} | D={t['D_flat_own']['mean']:.2f} E={t['E_prior_own']['mean']:.2f} F={t['F_net70_own']['mean']:.2f} | F-D={p_fd['mean_diff']:+.3f} {p_fd['ci95']} | F-E={p_fe['mean_diff']:+.3f} {p_fe['ci95']}")
        for z in ("near_full", "near_edge"):
            t = d["tables"]["accepted_ref_ok"][z]
            p_fd = t["paired"]["F_fix90_vs_D_fix90"]
            print(f"  ACC {z:15s}: D90={t['D_flat_fix90']['mean']:.2f} E90={t['E_prior_fix90']['mean']:.2f} F90={t['F_net70_fix90']['mean']:.2f} | F-D={p_fd['mean_diff']:+.3f} {p_fd['ci95']}")
        print("  OWN_STATS:", json.dumps(d["own_cam_stats"]))

    lf = out["light_field_13"]
    print(f"\n=== LIGHT FIELD ({lf['n_subjects']} subjects / {lf['n_scenes']} scenes / {lf['n_frames']} frames, acc={lf['n_accepted_frames_ref_ok']}, rej={lf['n_rejected_frames_ref_ok']}) ===")
    for k in ("near_full", "near_edge", "far_full", "far_edge"):
        t = lf["subject_tables"][k]
        p_fd = t["paired_9scene_clustered"]["F_own_vs_D_own"]
        p_fe = t["paired_9scene_clustered"]["F_own_vs_E_own"]
        p_fc = t["paired_9scene_clustered"]["F_own_vs_C_net70"]
        print(f"  SUB {k:10s}: A={t['A_flat']['subject_mean']:.2f} B={t['B_prior']['subject_mean']:.2f} C={t['C_net70']['subject_mean']:.2f} | D={t['D_flat_own']['subject_mean']:.2f} E={t['E_prior_own']['subject_mean']:.2f} F={t['F_net70_own']['subject_mean']:.2f} | F-D={p_fd['mean_diff']:+.3f} {p_fd['ci95']} | F-E={p_fe['mean_diff']:+.3f} {p_fe['ci95']} | F-C={p_fc['mean_diff']:+.3f} {p_fc['ci95']}")
    print("  LF PER SUBJECT (near):")
    for r in lf["per_subject"]:
        print(f"    {r['clip']:14s} ({r['scene']:10s}) acc(D/E/F)={r['acc_D']}/{r['acc_E']}/{r['acc_F']} | A={r['A_flat_near']:.2f} B={r['B_prior_near']:.2f} C={r['C_net70_near']:.2f} | D={r['D_flat_own_near']:.2f} E={r['E_prior_own_near']:.2f} F={r['F_net70_own_near']:.2f} (F-D={r['F_net70_own_near']-r['D_flat_own_near']:+.2f})")
    print("  LF ACCEPTED CONV (near_full):", json.dumps(lf["fixed_cam_convergence_accepted_frames"]["near_full"]))
    print("  LF REJECTED FRAMES:", json.dumps(lf["frame_splits"]["rejected_frames"]))
    print("  LF OWN_STATS:", json.dumps(lf["own_cam_stats"]))


if __name__ == "__main__":
    main()
