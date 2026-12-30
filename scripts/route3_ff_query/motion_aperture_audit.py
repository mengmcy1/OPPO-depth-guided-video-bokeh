"""Reproducible aggregator for the 2026-12-30 motion-as-aperture audit and finalization benchmarks.

Unifies and explicitly reports BOTH:
  - per-frame / per-clip equal-weight mean PSNR
  - per-subject / pooled-SSE PSNR
as well as median across subjects and scene-grouped bootstrap 95% CIs (9 unique scenes for 13 LF subjects).

Usage:
  PYTHONPATH=.:scripts python -m route3_ff_query.motion_aperture_audit \
      --out 03_实验记录/records/route3-finalization-2026-12-30.json
"""

import argparse
import json
from pathlib import Path

import numpy as np


def db(v):
    return float(-10.0 * np.log10(v[1] / v[0]))


def boot_mean_diff(a, b, higher=True, n_boot=4000, seed=3):
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))
    ci = np.quantile(d[idx].mean(1), [0.025, 0.975])
    wins = int(((d > 1e-9) if higher else (d < -1e-9)).sum())
    losses = int(((d < -1e-9) if higher else (d > 1e-9)).sum())
    return dict(
        diff=round(float(d.mean()), 4),
        median=round(float(np.median(d)), 4),
        ci95=[round(float(ci[0]), 4), round(float(ci[1]), 4)],
        wins=wins,
        losses=losses,
        n=len(d),
    )


def boot_grouped_diff(values_a, values_b, groups, n_boot=4000, seed=3):
    """Scene-grouped bootstrap (e.g. 9 unique scenes for 13 light-field subjects)."""
    d = np.asarray(values_a, float) - np.asarray(values_b, float)
    uniq = sorted(set(groups))
    g2i = {g: [i for i, x in enumerate(groups) if x == g] for g in uniq}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        chosen = rng.integers(0, len(uniq), len(uniq))
        picked = [i for c in chosen for i in g2i[uniq[c]]]
        boots.append(float(d[picked].mean()))
    ci = np.quantile(boots, [0.025, 0.975])
    return dict(
        diff=round(float(d.mean()), 4),
        median=round(float(np.median(d)), 4),
        ci95_scene_grouped=[round(float(ci[0]), 4), round(float(ci[1]), 4)],
        wins=int((d > 1e-9).sum()),
        losses=int((d < -1e-9).sum()),
        subjects=len(d),
        scenes=len(uniq),
    )


def boot_pooled_diff(va, vb, n_boot=4000, seed=3):
    va, vb = np.asarray(va, float), np.asarray(vb, float)
    ok = (va[:, 0] > 0) & (vb[:, 0] > 0)
    va, vb = va[ok], vb[ok]
    idx = np.random.default_rng(seed).integers(0, len(va), (n_boot, len(va)))
    da = -10.0 * np.log10(va[idx].sum(1)[:, 1] / va[idx].sum(1)[:, 0])
    db_ = -10.0 * np.log10(vb[idx].sum(1)[:, 1] / vb[idx].sum(1)[:, 0])
    ci = np.quantile(da - db_, [0.025, 0.975])
    per = -10.0 * np.log10(va[:, 1] / va[:, 0]) + 10.0 * np.log10(vb[:, 1] / vb[:, 0])
    return dict(
        pooled_diff=round(db(va.sum(0)) - db(vb.sum(0)), 3),
        pooled_ci95=[round(float(ci[0]), 3), round(float(ci[1]), 3)],
        mean_diff=round(float(per.mean()), 3),
        median_diff=round(float(np.median(per)), 3),
        wins=int((per > 1e-9).sum()),
        losses=int((per < -1e-9).sum()),
        n=len(va),
    )


def summarize_p0_select(root: Path, prefix: str):
    files = sorted(root.glob(f"{prefix}-*.json"))
    if not files:
        return None
    raw, log = {}, {}
    for f in files:
        d = json.loads(f.read_text())
        raw.update(d["scenes"])
        log.update(d["log"])
    names = sorted(raw)
    arm_names = [a for a in ("B_nearest_time", "C1_uniform_mvs", "C2_wide_mvs", "D_aperture_4var", "D_aperture_depth") if any(a in raw[n] for n in names)]
    zones = ("near_full", "near_edge", "far_full", "far_edge", "far_recoverable")

    # Regime 1: Matched aperture-eligible & credible subset (doubt_ap <= 0.2 and k_ap >= 4)
    elig_cred = [n for n in names if log[n]["k_aperture"] >= 4 and log[n]["doubt_ap"] is not None and log[n]["doubt_ap"] <= 0.2]
    # Regime 2: All scenes with k_aperture >= 4 (ungated)
    elig_all = [n for n in names if log[n]["k_aperture"] >= 4]

    out = {
        "total_scenes": len(names),
        "aperture_eligible_scenes": len(elig_all),
        "aperture_credible_scenes": len(elig_cred),
        "matched_credible_head_to_head": {},
        "full_dataset_own_doubt_gate": {},
        "full_dataset_both_gates": {},
        "head_to_head_pairs_on_credible": {},
    }

    # Head-to-head on identical aperture-credible subset (exact same scenes, exact same K, exact same camera path)
    for a in ("A_net70", *arm_names):
        sub = [n for n in elig_cred if a in raw[n]]
        if not sub:
            continue
        out["matched_credible_head_to_head"][a] = {
            z: dict(
                pooled_psnr=round(db(np.sum([raw[n][a][z] for n in sub], 0)), 3),
                mean_psnr=round(float(np.mean([db(raw[n][a][z]) for n in sub])), 3),
                vs_net70=boot_pooled_diff([raw[n][a][z] for n in sub], [raw[n]["A_net70"][z] for n in sub]) if a != "A_net70" else None,
            )
            for z in zones
        }
    for a, b in [
        ("D_aperture_4var", "B_nearest_time"),
        ("D_aperture_4var", "C1_uniform_mvs"),
        ("D_aperture_4var", "C2_wide_mvs"),
        ("D_aperture_4var", "D_aperture_depth"),
        ("D_aperture_depth", "B_nearest_time"),
        ("D_aperture_depth", "C1_uniform_mvs"),
    ]:
        if a in arm_names and b in arm_names:
            sub = [n for n in elig_cred if a in raw[n] and b in raw[n]]
            out["head_to_head_pairs_on_credible"][f"{a}-vs-{b}"] = {
                z: boot_pooled_diff([raw[n][a][z] for n in sub], [raw[n][b][z] for n in sub]) for z in zones
            }

    # Full dataset with each arm's own doubt<=0.2 gate, and with both doubt<=0.2 & held<=0.95
    for key, use_held in (("full_dataset_own_doubt_gate", False), ("full_dataset_both_gates", True)):
        sel_map = {}
        for a in arm_names:
            acc = []
            sel = {}
            for n in names:
                info = log[n]["arms"].get(a, {})
                d = info.get("doubt")
                h = info.get("held")
                ok = (a in raw[n]) and (d is not None and d <= 0.2) and ((not use_held) or (h is not None and h[1] <= 0.95 * h[0]))
                if ok:
                    acc.append(n)
                sel[n] = raw[n][a] if ok else raw[n]["A_net70"]
            sel_map[a] = sel
            out[key][a] = {
                "accepted": len(acc),
                "total": len(names),
                "median_baseline_over_R": round(float(np.median([log[n]["arms"][a]["baseline_over_R_median"] for n in acc if log[n]["arms"][a]["baseline_over_R_median"] is not None])), 3) if acc else None,
                "metrics": {z: boot_pooled_diff([sel[n][z] for n in names], [raw[n]["A_net70"][z] for n in names]) for z in zones},
            }
        # Direct D vs B/C/depth pairs on full dataset
        out[key]["pairs"] = {}
        for a, b in [
            ("D_aperture_4var", "B_nearest_time"),
            ("D_aperture_4var", "C1_uniform_mvs"),
            ("D_aperture_4var", "C2_wide_mvs"),
            ("D_aperture_4var", "D_aperture_depth"),
        ]:
            if a in sel_map and b in sel_map:
                out[key]["pairs"][f"{a}-vs-{b}"] = {
                    z: boot_pooled_diff([sel_map[a][n][z] for n in names], [sel_map[b][n][z] for n in names]) for z in zones
                }
    return out


def summarize_lf_video(root: Path):
    sdir = root / "scores"
    if not sdir.exists():
        return None
    files = sorted(sdir.glob("*.json"))
    if not files:
        return None
    data = {f.stem: json.loads(f.read_text()) for f in files}
    names = sorted(data)
    scenes = [data[n]["scene"] for n in names]
    arms = list(data[names[0]]["stability"].keys())
    out = {
        "subjects": len(names),
        "unique_scenes": len(set(scenes)),
        "frames_per_subject": len(data[names[0]]["rows"]),
        "auto_masks": bool(data[names[0]].get("auto_masks", False)),
        "arms": {},
        "pairs_vs_net70": {},
        "pairs_head_to_head": {},
        "per_subject": {},
    }
    subj_pooled = {a: {"near": {}, "far": {}} for a in arms}
    subj_fmean = {a: {"near": {}, "far": {}} for a in arms}

    for a in arms:
        tot_acc = sum(data[n]["stability"][a]["accepted_frames"] for n in names)
        tot_sw = sum(data[n]["stability"][a]["switches"] for n in names)
        sw_subjs = sum(1 for n in names if data[n]["stability"][a]["switches"] > 0)
        tot_trans = sum(len(data[n]["rows"]) - 1 for n in names)
        a_out = {
            "accepted_frames": f"{tot_acc}/{sum(len(data[n]['rows']) for n in names)}",
            "switches": f"{tot_sw}/{tot_trans}",
            "subjects_with_switches": f"{sw_subjs}/{len(names)}",
            "focus_std_px_mean": round(float(np.mean([data[n]["stability"][a]["focus_std_px"] for n in names])), 4),
            "focus_max_jump_px_mean": round(float(np.mean([data[n]["stability"][a]["focus_max_jump_px"] for n in names])), 4),
            "shots": {},
        }
        for shot in ("near", "far"):
            s_out = {}
            for z in ("full", "inside", "edge"):
                # Both per-subject pooled-SSE PSNR AND per-frame equal-weight mean PSNR
                p_vals = [db(np.sum([r["scores"][a][shot][z] for r in data[n]["rows"]], 0)) for n in names]
                f_vals = [float(np.mean([db(r["scores"][a][shot][z]) for r in data[n]["rows"]])) for n in names]
                all_sse = np.sum([r["scores"][a][shot][z] for n in names for r in data[n]["rows"]], 0)
                subj_pooled[a][shot][z] = p_vals
                subj_fmean[a][shot][z] = f_vals
                s_out[z] = dict(
                    subj_pooled_mean=round(float(np.mean(p_vals)), 3),
                    subj_pooled_median=round(float(np.median(p_vals)), 3),
                    frame_mean_psnr=round(float(np.mean(f_vals)), 3),
                    global_pooled_psnr=round(db(all_sse), 3),
                )
            # Flicker stats
            fl = [data[n]["stability"][a]["flicker"][shot] for n in names]
            sw_vals = [x["rim_on_switch_mean"] for x in fl if x["rim_on_switch_mean"] is not None]
            nosw_vals = [x["rim_no_switch_mean"] for x in fl if x["rim_no_switch_mean"] is not None]
            s_out["flicker"] = dict(
                fg_mean=round(float(np.mean([x["fg_mean"] for x in fl])), 3),
                rim_mean=round(float(np.mean([x["rim_mean"] for x in fl])), 3),
                rim_max_mean=round(float(np.mean([x["rim_max"] for x in fl])), 3),
                bg_mean=round(float(np.mean([x["bg_mean"] for x in fl])), 3),
                rim_on_switch_mean=round(float(np.mean(sw_vals)), 3) if sw_vals else None,
                rim_no_switch_mean=round(float(np.mean(nosw_vals)), 3) if nosw_vals else None,
            )
            a_out["shots"][shot] = s_out
        out["arms"][a] = a_out
        if a != "net70":
            out["pairs_vs_net70"][a] = {
                shot: {
                    z: dict(
                        subj_pooled=boot_grouped_diff(subj_pooled[a][shot][z], subj_pooled["net70"][shot][z], scenes),
                        frame_mean=boot_grouped_diff(subj_fmean[a][shot][z], subj_fmean["net70"][shot][z], scenes),
                    )
                    for z in ("full", "inside", "edge")
                }
                for shot in ("near", "far")
            }

    for a, b in [
        ("carry_d_doubt", "pf_d_both"),
        ("carry_d_doubt", "pf_d_doubt"),
        ("carry_d_both", "carry_d_doubt"),
        ("carry_4_doubt", "carry_d_doubt"),
        ("pf_4_both", "pf_d_both"),
    ]:
        if a in arms and b in arms:
            out["pairs_head_to_head"][f"{a}-vs-{b}"] = {
                shot: {
                    z: boot_grouped_diff(subj_pooled[a][shot][z], subj_pooled[b][shot][z], scenes)
                    for z in ("full", "edge")
                }
                for shot in ("near", "far")
            }

    for i, n in enumerate(names):
        out["per_subject"][n] = {
            "scene": data[n]["scene"],
            "unseen": data[n]["unseen"],
            "elapsed_s": data[n]["elapsed_s"],
            "switches": {a: data[n]["stability"][a]["switches"] for a in arms},
            "near_full_pooled": {a: round(subj_pooled[a]["near"]["full"][i], 2) for a in arms},
            "far_full_pooled": {a: round(subj_pooled[a]["far"]["full"][i], 2) for a in arms},
            "near_rim_flicker": {a: data[n]["stability"][a]["flicker"]["near"]["rim_mean"] for a in arms},
        }
    return out


def summarize_p1_depth_selection(root: Path, raw_prefix: str, depth_prefix: str):
    """P1 complete depth-only selection ablation (reuses D_aperture_depth from raw_prefix + B/C1/C2 from depth_prefix)."""
    raw_files = sorted(root.glob(f"{raw_prefix}-*.json"))
    dep_files = sorted(root.glob(f"{depth_prefix}-*.json"))
    if not raw_files or not dep_files:
        return None
    raw, log = {}, {}
    for f in raw_files:
        d = json.loads(f.read_text())
        for n, v in d["scenes"].items():
            raw.setdefault(n, {}).update(v)
        for n, v in d["log"].items():
            log[n] = v
    for f in dep_files:
        d = json.loads(f.read_text())
        for n, v in d["scenes"].items():
            for a, sc in v.items():
                if a != "A_net70":
                    raw[n][a] = sc
        for n, v in d["log"].items():
            log[n]["arms"].update(v["arms"])
    names = sorted(raw)
    zones = ("near_full", "near_edge", "far_full", "far_edge", "far_recoverable")
    arms = ("B_nearest_depth", "C1_uniform_depth", "C2_wide_depth", "D_aperture_depth")
    cred = [n for n in names if log[n]["k_aperture"] >= 4 and log[n]["doubt_ap"] is not None and log[n]["doubt_ap"] <= 0.2]
    diff_bd = [n for n in cred if set(log[n]["arms"]["D_aperture_depth"]["frames"]) != set(log[n]["arms"]["B_nearest_depth"]["frames"])]

    sel_own, full_arms = {}, {}
    for a in arms:
        acc, sel = [], {}
        for n in names:
            info = log[n]["arms"].get(a, {})
            ok = (a in raw[n]) and (info.get("doubt") is not None and info["doubt"] <= 0.2)
            if ok:
                acc.append(n)
            sel[n] = raw[n][a] if ok else raw[n]["A_net70"]
        sel_own[a] = sel
        full_arms[a] = {
            "accepted": len(acc),
            "total": len(names),
            "metrics_vs_net70": {z: boot_pooled_diff([sel[n][z] for n in names], [raw[n]["A_net70"][z] for n in names]) for z in zones},
        }
    full_pairs = {
        f"D_aperture_depth-vs-{b}": {z: boot_pooled_diff([sel_own["D_aperture_depth"][n][z] for n in names], [sel_own[b][n][z] for n in names]) for z in zones}
        for b in ("B_nearest_depth", "C1_uniform_depth", "C2_wide_depth")
    }
    cred_arms = {
        a: {z: boot_pooled_diff([raw[n][a][z] for n in cred], [raw[n]["A_net70"][z] for n in cred]) for z in zones}
        for a in arms
    }
    cred_pairs = {
        f"D_aperture_depth-vs-{b}": {z: boot_pooled_diff([raw[n]["D_aperture_depth"][z] for n in cred], [raw[n][b][z] for n in cred]) for z in zones}
        for b in ("B_nearest_depth", "C1_uniform_depth", "C2_wide_depth")
    }
    diff_pair = (
        {z: boot_pooled_diff([raw[n]["D_aperture_depth"][z] for n in diff_bd], [raw[n]["B_nearest_depth"][z] for n in diff_bd]) for z in zones}
        if diff_bd
        else None
    )
    return {
        "total_scenes": len(names),
        "aperture_credible_scenes": len(cred),
        "differing_BD_in_credible": len(diff_bd),
        "full_dataset_own_doubt": full_arms,
        "full_dataset_pairs": full_pairs,
        "matched_credible_vs_net70": cred_arms,
        "matched_credible_pairs": cred_pairs,
        "differing_BD_pair": diff_pair,
    }


def summarize_lf_official(root: Path):
    odir = root / "official"
    if not odir.exists():
        return None
    files = sorted(odir.glob("*.json"))
    if not files:
        return None
    lf = {f.stem: json.loads(f.read_text()) for f in files}
    names = sorted(lf)
    scenes = [lf[n]["scene"] for n in names]
    arms = ("net70", "official_ref64", "official_clipspan")
    out = {"subjects": len(names), "unique_scenes": len(set(scenes)), "arms": {}, "pairs": {}, "per_subject": {}}
    for a in arms:
        nf_p = [lf[n]["summary_near_pooled"][a] for n in names]
        ff_p = [lf[n]["summary_far_pooled"][a] for n in names]
        nf_m = [float(np.mean([db(r["scores"][a]["near"]["full"]) for r in lf[n]["rows"]])) for n in names]
        ff_m = [float(np.mean([db(r["scores"][a]["far"]["full"]) for r in lf[n]["rows"]])) for n in names]
        rim_n = [lf[n]["flicker"][a]["near"]["rim"] for n in names]
        rim_mx = [lf[n]["flicker"][a]["near"]["rim_max"] for n in names]
        f85 = [lf[n]["focus_stats"][a]["official85_smooth_max_jump_px"] for n in names]
        f90 = [lf[n]["focus_stats"][a]["proxy90_max_jump_px"] for n in names]
        out["arms"][a] = {
            "near_subj_pooled_mean": round(float(np.mean(nf_p)), 3),
            "near_subj_pooled_median": round(float(np.median(nf_p)), 3),
            "near_frame_mean": round(float(np.mean(nf_m)), 3),
            "far_subj_pooled_mean": round(float(np.mean(ff_p)), 3),
            "far_frame_mean": round(float(np.mean(ff_m)), 3),
            "near_rim_flicker_mean": round(float(np.mean(rim_n)), 3),
            "near_rim_max_mean": round(float(np.mean(rim_mx)), 3),
            "near_rim_global_max": round(float(np.max(rim_mx)), 3),
            "focus_off85_max_jump_mean_px": round(float(np.mean(f85)), 4),
            "focus_off85_global_max_px": round(float(np.max(f85)), 4),
            "focus_off85_global_max_subject": names[int(np.argmax(f85))],
            "focus_proxy90_max_jump_mean_px": round(float(np.mean(f90)), 4),
            "focus_proxy90_global_max_px": round(float(np.max(f90)), 4),
        }
    for a, b in [("official_ref64", "net70"), ("official_clipspan", "net70"), ("official_ref64", "official_clipspan")]:
        na = [lf[n]["summary_near_pooled"][a] for n in names]
        nb = [lf[n]["summary_near_pooled"][b] for n in names]
        fa = [lf[n]["summary_far_pooled"][a] for n in names]
        fb = [lf[n]["summary_far_pooled"][b] for n in names]
        out["pairs"][f"{a}-vs-{b}"] = {
            "near": boot_grouped_diff(na, nb, scenes),
            "far": boot_grouped_diff(fa, fb, scenes),
        }
    for n in names:
        out["per_subject"][n] = {
            "scene": lf[n]["scene"],
            "span": lf[n]["span"],
            "near_pooled": lf[n]["summary_near_pooled"],
            "far_pooled": lf[n]["summary_far_pooled"],
            "focus_off85_max_px": {a: lf[n]["focus_stats"][a]["official85_smooth_max_jump_px"] for a in arms},
            "focus_proxy90_max_px": {a: lf[n]["focus_stats"][a]["proxy90_max_jump_px"] for a in arms},
        }
    return out


def main():
    c = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c.add_argument("--p0-dir", type=Path, default=Path("outputs/route3-p0-select-2026-12-30"))
    c.add_argument("--lf-dir", type=Path, default=Path("outputs/route3-lf-video25-2026-12-30"))
    c.add_argument("--lf-auto-dir", type=Path, default=Path("outputs/route3-lf-video25-auto-2026-12-30"))
    c.add_argument("--lf-official-dir", type=Path, default=Path("outputs/route3-prefreeze-2026-12-30/lf_official"))
    c.add_argument("--e2e-summary", type=Path, default=Path("outputs/route3-prefreeze-2026-12-30/e2e_p2_p3.json"))
    c.add_argument("--out", type=Path, required=True)
    a = c.parse_args()

    result = {
        "date": "2026-12-30",
        "protocol": "Pre-freeze verification audit: P0 Focus fix, P1 complete depth-only selection ablation (4 views), P2 unified official refine_clip + official Focus + reference-aperture 6.4px reuse, and P3 exclusive RTX 4090 D pairs=2 E2E timing & peak VRAM.",
        "p1_depth_selection_held30": summarize_p1_depth_selection(a.p0_dir, "held-raw", "held-depth"),
        "p1_depth_selection_fresh29": summarize_p1_depth_selection(a.p0_dir, "fresh-raw", "fresh-depth"),
        "p0_held30_blind_masks": summarize_p0_select(a.p0_dir, "held-blind"),
        "p2_lf_25f_unified_official": summarize_lf_official(a.lf_official_dir),
        "p2_lf_25f_official_masks_7arm": summarize_lf_video(a.lf_dir),
        "p2_lf_25f_auto_masks": summarize_lf_video(a.lf_auto_dir),
        "p3_e2e_rtx4090d_pairs2": json.loads(a.e2e_summary.read_text()) if a.e2e_summary.exists() else None,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved {a.out} ({a.out.stat().st_size} B)")


if __name__ == "__main__":
    main()
