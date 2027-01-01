"""Stratified K16 rescoring on saved P2 (Q0..Q5) & P1 (A/B1/B2/C/D) held-30 outputs.

Strictly reuses saved prediction images and peeled background outputs (ZERO retraining,
ZERO model re-inference, ZERO sealed test touch). Directly answers:
  1. Exact ray composition across Recoverable-60, Recoverable-25 (f018..f042),
     Recoverable-4 ({18,26,34,42}), and Background Occlusion vs Foreground Self-Occlusion.
  2. Where ExposureQuery (Q3 learned observation fusion, Q4 joint alpha revision, Q5 full)
     and Dual-Layer Geometry Refinement (D vs B1/B2) gain PSNR:
       - Recov-4 vs Recov-25\4 vs Recov-60\25 vs Unrecov-60
       - Pure Background Occlusion vs Foreground Self-Occlusion
  3. Observation-count dose-response: as hidden background is observed in 0 -> 1 -> 2 -> 3 -> 4
     of Query's reference frames (and 0 -> 1-2 -> 3-6 -> 7-12 -> 13-24 in 25f), does gain
     increase monotonically (both optical bokeh PSNR and direct peeled GT background RGB PSNR)?
  4. Error-introduction check on truly unobserved regions (cnt4==0, cnt25==0, unrec60, plus
     strict pixel-exclusive unobservable masks): does Q3/Q4 eliminate Q1/Q2 artifacts?
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def load_rgb01(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return bgr[:, :, ::-1].astype(np.float32) / 255.0


def psnr_from_sse(w_sum: float, sse: float) -> float | None:
    if w_sum < 1e-6:
        return None
    return float(-10.0 * np.log10(max(sse / w_sum, 1e-12)))


def paired_bootstrap(vals_a: list[float], vals_b: list[float], n_boot: int = 4000, seed: int = 20261231) -> dict:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    if n == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return {
        "n": int(n),
        "mean_diff": round(float(diff.mean()), 4),
        "median_diff": round(float(np.median(diff)), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "wins": int((diff > 1e-9).sum()),
        "ties": int((np.abs(diff) <= 1e-9).sum()),
        "losses": int((diff < -1e-9).sum()),
    }


def agg_zone(per_scene: dict[str, dict[str, tuple[float, float]]], arms: list[str], pairs: list[tuple[str, str, str]], min_w: float = 1.0):
    """Aggregate weighted SSE across scenes for each arm and paired comparisons.
    `per_scene[scene][arm] = (w_sum, sse)`.
    """
    valid_scenes = [s for s in sorted(per_scene) if per_scene[s][arms[0]][0] >= min_w]
    res = {"n_scenes": len(valid_scenes), "total_weight_px": round(float(sum(per_scene[s][arms[0]][0] for s in valid_scenes)), 2)}
    arm_psnrs = {}
    for arm in arms:
        vals = [psnr_from_sse(*per_scene[s][arm]) for s in valid_scenes]
        w_tot = sum(per_scene[s][arm][0] for s in valid_scenes)
        e_tot = sum(per_scene[s][arm][1] for s in valid_scenes)
        arm_psnrs[arm] = vals
        res[arm] = {
            "mean": round(float(np.mean(vals)), 3) if vals else None,
            "median": round(float(np.median(vals)), 3) if vals else None,
            "pooled": round(float(psnr_from_sse(w_tot, e_tot)), 3) if w_tot >= 1e-6 else None,
        }
    paired = {}
    for label, a, b in pairs:
        if valid_scenes:
            w_a = sum(per_scene[s][a][0] for s in valid_scenes)
            e_a = sum(per_scene[s][a][1] for s in valid_scenes)
            w_b = sum(per_scene[s][b][0] for s in valid_scenes)
            e_b = sum(per_scene[s][b][1] for s in valid_scenes)
            p_stat = paired_bootstrap(arm_psnrs[a], arm_psnrs[b])
            p_stat["pooled_diff"] = round(float(psnr_from_sse(w_a, e_a) - psnr_from_sse(w_b, e_b)), 4)
            paired[label] = p_stat
        else:
            paired[label] = {"n": 0}
    res["paired"] = paired
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k16-root", type=Path, required=True)
    p.add_argument("--p2-root", type=Path, required=True)
    p.add_argument("--p1-root", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="B-v2 root for f030-pinhole/peeled validity masks")
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    scenes = sorted(p.name.replace("_stats.json", "") for p in args.k16_root.glob("*_stats.json"))
    assert len(scenes) == 30, f"Expected 30 scenes, got {len(scenes)}"

    # 1. Aggregate exact K16 ray visibility statistics across all 30 scenes
    ray_agg = {}
    for tag in ("near", "far"):
        keys = [
            "valid_hidden_rays", "bvh_extra_vs_embree_rec60",
            "rec60_rays", "rec25_rays", "rec4_rays",
            "rec60_only_rays", "rec25_not4_rays", "unrec60_rays", "unrec25_rays", "unrec4_rays",
            "bg_hidden_rays", "bg_rec60_rays", "bg_rec25_rays", "bg_rec4_rays",
            "bg_rec60_only_rays", "bg_rec25_not4_rays", "bg_unrec60_rays",
            "fg_hidden_rays", "fg_rec60_rays", "fg_rec25_rays", "fg_rec4_rays", "fg_unrec60_rays",
            "first_vis_after_42_in_rec60",
        ]
        tot = {k: 0 for k in keys}
        all_c4 = {str(c): 0 for c in range(5)}
        bg_c4 = {str(c): 0 for c in range(5)}
        bg_c25 = {b: 0 for b in ("0", "1_2", "3_6", "7_12", "13_24")}
        for s in scenes:
            st = json.loads((args.k16_root / f"{s}_stats.json").read_text())[tag]
            for k in keys:
                tot[k] += int(st[k])
            for c in range(5):
                all_c4[str(c)] += int(st["all_c4_counts"][str(c)])
                bg_c4[str(c)] += int(st["bg_c4_counts"][str(c)])
            for b in bg_c25:
                bg_c25[b] += int(st["bg_c25_counts"][b])
        rec60 = max(tot["rec60_rays"], 1)
        hid = max(tot["valid_hidden_rays"], 1)
        tot["all_c4_counts"] = all_c4
        tot["bg_c4_counts"] = bg_c4
        tot["bg_c25_counts"] = bg_c25
        tot["fractions"] = {
            "rec60_of_hidden": round(tot["rec60_rays"] / hid, 4),
            "rec25_of_rec60": round(tot["rec25_rays"] / rec60, 4),
            "rec4_of_rec60": round(tot["rec4_rays"] / rec60, 4),
            "rec4_of_rec25": round(tot["rec4_rays"] / max(tot["rec25_rays"], 1), 4),
            "outside_25f_of_rec60": round(tot["rec60_only_rays"] / rec60, 4),
            "in_25f_missed_by_4f_of_rec60": round(tot["rec25_not4_rays"] / rec60, 4),
            "not_in_4f_of_rec60": round((tot["rec60_only_rays"] + tot["rec25_not4_rays"]) / rec60, 4),
            "fg_self_occ_of_rec60": round(tot["fg_rec60_rays"] / rec60, 4),
            "bg_occ_of_rec60": round(tot["bg_rec60_rays"] / rec60, 4),
            "bg_rec4_of_bg_rec60": round(tot["bg_rec4_rays"] / max(tot["bg_rec60_rays"], 1), 4),
        }
        ray_agg[tag] = tot

    # 2. Verify 8-bit PNG fidelity vs saved float32 JSON on original FarRecov (rec60)
    p2_arms = [
        "Q0_single",
        "Q1_mono_mpv_ref",
        "Q2_bank_weighted",
        "Q3_query_fixed_a",
        "Q4_query_joint_a",
        "Q5_full_frozen",
    ]
    p2_pairs = [
        ("Q2_vs_Q1_flow_agg", "Q2_bank_weighted", "Q1_mono_mpv_ref"),
        ("Q3_vs_Q2_learned_fusion", "Q3_query_fixed_a", "Q2_bank_weighted"),
        ("Q3_vs_Q1_flow_agg", "Q3_query_fixed_a", "Q1_mono_mpv_ref"),
        ("Q4_vs_Q3_joint_alpha", "Q4_query_joint_a", "Q3_query_fixed_a"),
        ("Q4_vs_Q0_query_total", "Q4_query_joint_a", "Q0_single"),
        ("Q5_vs_Q4_repair", "Q5_full_frozen", "Q4_query_joint_a"),
        ("Q5_vs_Q0_full_crossframe", "Q5_full_frozen", "Q0_single"),
    ]

    png_diffs = []
    # Zone lists to evaluate
    zones_optical = [
        "rec60", "rec25", "rec4",
        "rec60_only", "rec25_not4", "unrec60", "unrec25", "unrec4",
        "unrec60_pix_excl", "unrec25_pix_excl", "unrec4_pix_excl",
        "bg_rec60", "bg_rec25", "bg_rec4",
        "bg_rec60_only", "bg_rec25_not4", "bg_unrec60", "bg_unrec25", "bg_unrec4",
        "bg_unrec60_pix_excl", "bg_unrec25_pix_excl", "bg_unrec4_pix_excl",
        "fg_rec60", "fg_rec25", "fg_rec4", "fg_unrec60", "fg_unrec4",
        "all_c4_0", "all_c4_1", "all_c4_2", "all_c4_3", "all_c4_4",
        "bg_c4_0", "bg_c4_0_unrec60", "bg_c4_0_rec60", "bg_c4_1", "bg_c4_2", "bg_c4_3", "bg_c4_4",
        "bg_c25_0", "bg_c25_1_2", "bg_c25_3_6", "bg_c25_7_12", "bg_c25_13_24",
    ]
    p2_opt_data = {shot: {z: {s: {} for s in scenes} for z in zones_optical} for shot in ("near", "far")}
    p2_bg_zones = [
        "bg_rec60", "bg_rec25", "bg_rec4", "bg_rec60_only", "bg_rec25_not4",
        "bg_unrec60", "bg_unrec25", "bg_unrec4",
        "bg_c4_0_unrec60", "bg_c4_0_rec60", "bg_c4_1", "bg_c4_2", "bg_c4_3", "bg_c4_4",
        "bg_c25_0", "bg_c25_1_2", "bg_c25_3_6", "bg_c25_7_12", "bg_c25_13_24",
    ]
    p2_bg_data = {z: {s: {} for s in scenes} for z in p2_bg_zones}

    for s in scenes:
        img_dir = args.p2_root / "images" / s
        sc_json = json.loads((args.p2_root / "scores" / f"{s}.json").read_text())
        unit = args.data / "units/training" / s
        with np.load(unit / "labels/f030-pinhole.npz") as zp:
            d_f = zp["depth_axial_m"].astype(np.float32)
            v_f = zp["valid"] & zp["center_visible"] & (d_f > 0.05) & np.isfinite(d_f)
        with np.load(unit / "labels/f030-peeled.npz") as zb:
            d_b = zb["depth_axial_m"].astype(np.float32)
            v_b = (v_f & zb["center_visible"] & (d_b > 0.05) & np.isfinite(d_b) & (d_b > d_f * 1.03)).astype(np.float32)

        gt_bg = load_rgb01(img_dir / "gt_peeled_bg.png")
        pred_bgs = {ak: load_rgb01(img_dir / f"{ak}_bg.png") for ak in p2_arms}

        for fi, shot in ((0, "near"), (1, "far")):
            gt = load_rgb01(img_dir / f"gt_{shot}.png")
            preds = {ak: load_rgb01(img_dir / f"{ak}_{shot}.png") for ak in p2_arms}
            with np.load(args.k16_root / f"{s}_focus{fi}.npz") as kz:
                zmap = {k: kz[k].astype(np.float32) for k in kz.files}
            # Pixel-exclusive strictly unobserved masks (NO ray at that pixel observed in the window)
            zmap["unrec60_pix_excl"] = np.where(zmap["rec60"] == 0, zmap["unrec60"], 0.0).astype(np.float32)
            zmap["unrec25_pix_excl"] = np.where(zmap["rec25"] == 0, zmap["unrec25"], 0.0).astype(np.float32)
            zmap["unrec4_pix_excl"] = np.where(zmap["rec4"] == 0, zmap["unrec4"], 0.0).astype(np.float32)
            zmap["bg_unrec60_pix_excl"] = np.where(zmap["rec60"] == 0, zmap["bg_unrec60"], 0.0).astype(np.float32)
            zmap["bg_unrec25_pix_excl"] = np.where(zmap["rec25"] == 0, zmap["bg_unrec25"], 0.0).astype(np.float32)
            zmap["bg_unrec4_pix_excl"] = np.where(zmap["rec4"] == 0, zmap["bg_unrec4"], 0.0).astype(np.float32)

            for ak in p2_arms:
                sq = ((preds[ak] - gt) ** 2).mean(axis=-1)
                for zn in zones_optical:
                    wt = zmap[zn]
                    w_sum = float(wt.sum())
                    sse = float((sq * wt).sum()) if w_sum > 0 else 0.0
                    p2_opt_data[shot][zn][s][ak] = (w_sum, sse)
                if shot == "far":
                    ref_w, ref_e = sc_json["arms"][ak]["scores"]["far"]["recoverable"]
                    p_ref = psnr_from_sse(ref_w, ref_e)
                    p_png = psnr_from_sse(*p2_opt_data["far"]["rec60"][s][ak])
                    if p_ref is not None and p_png is not None:
                        png_diffs.append(abs(p_png - p_ref))

            # Direct peeled GT background RGB on far-focus K16 zones
            if shot == "far":
                for ak in p2_arms:
                    sq_bg = ((pred_bgs[ak] - gt_bg) ** 2).mean(axis=-1)
                    for zn in p2_bg_zones:
                        wt = zmap[zn] * v_b
                        w_sum = float(wt.sum())
                        sse = float((sq_bg * wt).sum()) if w_sum > 0 else 0.0
                        p2_bg_data[zn][s][ak] = (w_sum, sse)

    # 3. Also rescore P1 credible 19 scenes on saved PNGs across key K16 zones
    p1_arms = ["A_net70", "B1_single_bw", "B2_single_fwd", "C_layered_2d_tent", "D_ours_gs"]
    p1_pairs = [
        ("D_vs_B1", "D_ours_gs", "B1_single_bw"),
        ("D_vs_B2", "D_ours_gs", "B2_single_fwd"),
        ("C_vs_B1", "C_layered_2d_tent", "B1_single_bw"),
        ("D_vs_C", "D_ours_gs", "C_layered_2d_tent"),
        ("D_vs_A", "D_ours_gs", "A_net70"),
    ]
    p1_scenes = sorted(p.name for p in (args.p1_root / "images").iterdir() if p.is_dir())
    p1_zones = [
        "rec60", "rec25", "rec4", "unrec60", "unrec25",
        "bg_rec60", "bg_rec25", "bg_rec4", "bg_unrec25", "fg_rec25", "fg_rec60",
    ]
    p1_opt_data = {shot: {z: {s: {} for s in p1_scenes} for z in p1_zones} for shot in ("near", "far")}
    for s in p1_scenes:
        img_dir = args.p1_root / "images" / s
        for fi, shot in ((0, "near"), (1, "far")):
            gt = load_rgb01(img_dir / f"gt_{shot}.png")
            preds = {ak: load_rgb01(img_dir / f"{ak}_{shot}.png") for ak in p1_arms}
            with np.load(args.k16_root / f"{s}_focus{fi}.npz") as kz:
                zmap = {k: kz[k].astype(np.float32) for k in p1_zones}
            for ak in p1_arms:
                sq = ((preds[ak] - gt) ** 2).mean(axis=-1)
                for zn in p1_zones:
                    wt = zmap[zn]
                    w_sum = float(wt.sum())
                    sse = float((sq * wt).sum()) if w_sum > 0 else 0.0
                    p1_opt_data[shot][zn][s][ak] = (w_sum, sse)

    summary = {
        "experiment": "K16 actual-input recoverability (60f / 25f / 4f), fg self-occlusion vs bg occlusion, and observation-count dose-response on DP2 L held-30",
        "frozen_method_commit": "eeced1e",
        "sealed_test_touched": False,
        "n_scenes": len(scenes),
        "p1_credible_scenes": len(p1_scenes),
        "png_vs_float32_rec60_abs_diff_dB": {
            "n_checks": len(png_diffs),
            "mean": round(float(np.mean(png_diffs)), 5),
            "max": round(float(np.max(png_diffs)), 5),
        },
        "ray_visibility_audit": ray_agg,
        "p2_optical_far": {z: agg_zone(p2_opt_data["far"][z], p2_arms, p2_pairs) for z in zones_optical},
        "p2_optical_near": {z: agg_zone(p2_opt_data["near"][z], p2_arms, p2_pairs) for z in ("rec60", "rec25", "rec4", "bg_rec60", "bg_rec25", "bg_rec4", "fg_rec60", "fg_rec25", "fg_rec4", "unrec60", "bg_unrec60")},
        "p2_peeled_gt_bg_far": {z: agg_zone(p2_bg_data[z], p2_arms, p2_pairs) for z in p2_bg_zones},
        "p1_optical_far_credible19": {z: agg_zone(p1_opt_data["far"][z], p1_arms, p1_pairs) for z in p1_zones},
        "p1_optical_near_credible19": {z: agg_zone(p1_opt_data["near"][z], p1_arms, p1_pairs) for z in p1_zones},
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Compact console report
    far_st = ray_agg["far"]
    print(f"PNG vs float32 fidelity (N={len(png_diffs)}): mean={summary['png_vs_float32_rec60_abs_diff_dB']['mean']:.5f} dB, max={summary['png_vs_float32_rec60_abs_diff_dB']['max']:.5f} dB")
    print("\n=== Far K16 Ray Visibility Breakdown (30 scenes) ===")
    print(json.dumps(far_st, indent=2))

    print("\n=== P2 Far Optical Bokeh PSNR (mean dB) by K16 Zone ===")
    hdr = f"{'Zone':20s} {'N':>3s} {'W(px)':>7s} | {'Q0':>6s} {'Q1':>6s} {'Q2':>6s} {'Q3':>6s} {'Q4':>6s} {'Q5':>6s} | {'Q3-Q2':>7s} {'Q4-Q3':>7s} {'Q5-Q0':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for z in [
        "rec60", "rec25", "rec4", "rec25_not4", "rec60_only", "unrec60", "unrec60_pix_excl", "unrec4_pix_excl",
        "bg_rec60", "bg_rec25", "bg_rec4", "bg_rec25_not4", "bg_rec60_only", "bg_unrec60", "bg_unrec60_pix_excl",
        "fg_rec60", "fg_rec25", "fg_rec4", "fg_unrec60",
        "bg_c4_0_unrec60", "bg_c4_0_rec60", "bg_c4_1", "bg_c4_2", "bg_c4_3", "bg_c4_4",
        "bg_c25_0", "bg_c25_1_2", "bg_c25_3_6", "bg_c25_7_12", "bg_c25_13_24",
    ]:
        r = summary["p2_optical_far"][z]
        if r["n_scenes"] == 0:
            continue
        p = r["paired"]
        print(
            f"{z:20s} {r['n_scenes']:3d} {r['total_weight_px']:7.0f} | "
            f"{r['Q0_single']['mean']:6.2f} {r['Q1_mono_mpv_ref']['mean']:6.2f} {r['Q2_bank_weighted']['mean']:6.2f} "
            f"{r['Q3_query_fixed_a']['mean']:6.2f} {r['Q4_query_joint_a']['mean']:6.2f} {r['Q5_full_frozen']['mean']:6.2f} | "
            f"{p['Q3_vs_Q2_learned_fusion']['mean_diff']:+7.2f} {p['Q4_vs_Q3_joint_alpha']['mean_diff']:+7.2f} {p['Q5_vs_Q0_full_crossframe']['mean_diff']:+7.2f}"
        )

    print("\n=== P2 Direct Peeled GT Background RGB PSNR (mean dB) by Query 4f Observation Count ===")
    for z in ["bg_rec60", "bg_rec25", "bg_rec4", "bg_rec25_not4", "bg_rec60_only", "bg_unrec60",
              "bg_c4_0_unrec60", "bg_c4_0_rec60", "bg_c4_1", "bg_c4_2", "bg_c4_3", "bg_c4_4"]:
        r = summary["p2_peeled_gt_bg_far"][z]
        if r["n_scenes"] == 0:
            continue
        p = r["paired"]
        print(
            f"{z:20s} {r['n_scenes']:3d} {r['total_weight_px']:7.0f} | "
            f"{r['Q0_single']['mean']:6.2f} {r['Q1_mono_mpv_ref']['mean']:6.2f} {r['Q2_bank_weighted']['mean']:6.2f} "
            f"{r['Q3_query_fixed_a']['mean']:6.2f} {r['Q4_query_joint_a']['mean']:6.2f} {r['Q5_full_frozen']['mean']:6.2f} | "
            f"{p['Q3_vs_Q2_learned_fusion']['mean_diff']:+7.2f} {p['Q4_vs_Q3_joint_alpha']['mean_diff']:+7.2f} {p['Q5_vs_Q0_full_crossframe']['mean_diff']:+7.2f}"
        )

    print("\n=== P1 Credible-19 Far/Near Optical Bokeh PSNR by K16 Zone (D vs B1 / B2) ===")
    for shot in ("near", "far"):
        tbl = summary[f"p1_optical_{shot}_credible19"]
        print(f"-- {shot.upper()} --")
        for z in ["rec60", "rec25", "rec4", "bg_rec25", "fg_rec25", "bg_unrec25"]:
            r = tbl[z]
            if r["n_scenes"] == 0:
                continue
            p = r["paired"]
            print(
                f"  {z:14s} N={r['n_scenes']:2d} | A={r['A_net70']['mean']:5.2f} B1={r['B1_single_bw']['mean']:5.2f} "
                f"B2={r['B2_single_fwd']['mean']:5.2f} C={r['C_layered_2d_tent']['mean']:5.2f} D={r['D_ours_gs']['mean']:5.2f} | "
                f"D-B1={p['D_vs_B1']['mean_diff']:+5.2f} {p['D_vs_B1']['ci95']} | D-B2={p['D_vs_B2']['mean_diff']:+5.2f}"
            )


if __name__ == "__main__":
    main()
