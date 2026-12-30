"""Aggregate all Track A (controlled optical) and Track B (fully automatic official CLI)
results on the 30 sealed v2 3D test scenes into final paper tables and machine-readable JSON.

Computes for ALL 30 scenes (and split by test_unseen_assets vs test_unseen_occlusions):
  - Per-scene mean PSNR, median PSNR, pooled-SSE PSNR
  - Paired scene-level Bootstrap 95% CI (4000 draws, seed=3) for both pooled-SSE and per-scene mean
  - Win/loss counts, acceptance rate, worst cases and failure causes
  - All zones: Near & Far {full, edge, sharp, inside, recoverable}
  - All arms: ATB_single_fixed, ATB_single_oracle, ATB_video_fixed, ATB_video_oracle,
              SHARP_fixed, no_query, flat, net70, static_refine (plus unfiltered diagnostics)
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from src.ff_video_io import dump

SHOTS = ("near", "far")
ZONES = ("full", "edge", "sharp", "inside", "recoverable")
MAIN_ARMS = (
    "atb_single_fixed",
    "atb_single_oracle",
    "atb_video_fixed",
    "atb_video_oracle",
    "sharp",
    "no_query",
    "flat",
    "net70",
    "static_refine",
)


def psnr(w_sse):
    w = np.maximum(w_sse[..., 0], 1e-12)
    sse = np.maximum(w_sse[..., 1], 1e-12)
    return -10.0 * np.log10(sse / w)


def build_atb_oracle(atb_scores: dict, mode: str):
    """Per-scene/shot/zone best strength among evaluated gains (upper bound in baseline's favor)."""
    prefix = f"atb_{mode}_"
    candidates = [v for k, v in atb_scores.items() if k.startswith(prefix)]
    if not candidates:
        return None
    out = {}
    for shot in SHOTS:
        out[shot] = {}
        for z in ZONES:
            out[shot][z] = min(
                (c[shot][z] for c in candidates if shot in c and z in c[shot]),
                key=lambda pair: pair[1] / max(pair[0], 1e-12),
            )
    return out


def summarize_arm_zone(table, names, arm, shot, zone):
    arr = np.array([table[n][arm][shot][zone] for n in names], dtype=np.float64)
    ok = arr[:, 0] > 0
    arr_ok = arr[ok]
    if len(arr_ok) == 0:
        return None
    each = psnr(arr_ok)
    return dict(
        n=int(len(arr_ok)),
        pooled_db=round(float(psnr(arr_ok.sum(axis=0))), 4),
        mean_db=round(float(each.mean()), 4),
        median_db=round(float(np.median(each)), 4),
        min_db=round(float(each.min()), 4),
        max_db=round(float(each.max()), 4),
    )


def compare_pair(table, names, a, b, shot, zone, seed=3, draws=4000):
    xa = np.array([table[n][a][shot][zone] for n in names], dtype=np.float64)
    xb = np.array([table[n][b][shot][zone] for n in names], dtype=np.float64)
    ok = (xa[:, 0] > 0) & (xb[:, 0] > 0)
    xa, xb = xa[ok], xb[ok]
    valid_names = [n for n, m in zip(names, ok) if m]
    if len(xa) == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(xa), size=(draws, len(xa)))

    # Pooled-SSE bootstrap
    pooled_diff = float(psnr(xa.sum(0)) - psnr(xb.sum(0)))
    pooled_boot = psnr(xa[idx].sum(1)) - psnr(xb[idx].sum(1))

    # Per-scene mean bootstrap
    each_a, each_b = psnr(xa), psnr(xb)
    each_diff = each_a - each_b
    mean_diff = float(each_diff.mean())
    mean_boot = each_diff[idx].mean(axis=1)

    worst_i = int(np.argmin(each_diff))
    best_i = int(np.argmax(each_diff))

    return dict(
        n=int(len(xa)),
        pooled_diff=round(pooled_diff, 4),
        pooled_ci95=[round(float(v), 4) for v in np.quantile(pooled_boot, [0.025, 0.975])],
        mean_diff=round(mean_diff, 4),
        mean_ci95=[round(float(v), 4) for v in np.quantile(mean_boot, [0.025, 0.975])],
        median_diff=round(float(np.median(each_diff)), 4),
        wins=int((each_diff > 0).sum()),
        better_005=int((each_diff > 0.05).sum()),
        worse_005=int((each_diff < -0.05).sum()),
        worst_scene=valid_names[worst_i],
        worst_diff=round(float(each_diff[worst_i]), 4),
        best_scene=valid_names[best_i],
        best_diff=round(float(each_diff[best_i]), 4),
    )


def summarize_subset(table, names, pairs):
    arms = sorted({a for n in names for a in table[n]})
    metrics = {}
    for arm in arms:
        metrics[arm] = {}
        for shot in SHOTS:
            for z in ZONES:
                if all(arm in table[n] and shot in table[n][arm] and z in table[n][arm][shot] for n in names):
                    metrics[arm][f"{shot}_{z}"] = summarize_arm_zone(table, names, arm, shot, z)

    pair_out = {}
    for a, b in pairs:
        if all(a in table[n] and b in table[n] for n in names):
            pair_out[f"{a}_vs_{b}"] = {
                f"{shot}_{z}": compare_pair(table, names, a, b, shot, z)
                for shot in SHOTS
                for z in ZONES
            }
    return dict(n_scenes=len(names), metrics=metrics, pairs=pair_out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-root", type=Path, required=True)
    p.add_argument("--record-out", type=Path, required=True)
    args = p.parse_args()

    ours_dir = args.work_root / "ours/scores"
    sharp_dir = args.work_root / "sharp/scores"
    atb_dir = args.work_root / "atb/scores"
    tb_dir = args.work_root / "track_b/scores"
    inputs_dir = args.work_root / "inputs"

    names = sorted(p.stem for p in ours_dir.glob("*.json"))
    if len(names) != 30:
        raise RuntimeError(f"Expected 30 sealed scene scores in {ours_dir}, found {len(names)}")

    table = {}
    meta_rows = {}
    sr_logs = {}
    timing_rows = {}

    for name in names:
        o = json.loads((ours_dir / f"{name}.json").read_text())
        s = json.loads((sharp_dir / f"{name}.json").read_text())
        a = json.loads((atb_dir / f"{name}.json").read_text())
        m = json.loads((inputs_dir / name / "meta.json").read_text())

        row = {}
        row.update(o["scores"])
        row["sharp"] = s["scores"]["sharp"]
        row.update(a["scores"])
        for mode in ("single", "video"):
            orc = build_atb_oracle(a["scores"], mode)
            if orc is not None:
                row[f"atb_{mode}_oracle"] = orc

        table[name] = row
        meta_rows[name] = dict(
            partition=m["partition"],
            category=m["category"],
            span=round(m["span"], 3),
            sam_f030_iou=round(m["sam_f030_iou"], 4),
            gauge_fallback=m["gauge_fallback"],
            profile_fallback=m.get("profile_fallback", False),
            occluder_used=o["occluder_used"],
            sr_used=o["static_refine_log"]["used"],
            sr_accepted_kfs=len(o["static_refine_log"]["accepted_keyframes"]),
            sr_total_kfs=o["static_refine_log"]["total_keyframes"],
        )
        sr_logs[name] = o["static_refine_log"]
        timing_rows[name] = dict(
            ours_build_25f_s=o["timing"]["build_25f_s"],
            ours_sr_25f_s=o["timing"]["static_refine_25f_s"],
            ours_peak_build_gib=o["timing"]["peak_build_gib"],
            ours_peak_sr_gib=o["timing"]["peak_sr_gib"],
            sharp_s=s["seconds"],
            atb_total_s=a["seconds"],
        )

    pairs = [
        ("net70", "atb_single_fixed"),
        ("net70", "atb_single_oracle"),
        ("net70", "atb_video_fixed"),
        ("net70", "atb_video_oracle"),
        ("net70", "sharp"),
        ("static_refine", "atb_single_fixed"),
        ("static_refine", "atb_video_fixed"),
        ("static_refine", "atb_video_oracle"),
        ("static_refine", "sharp"),
        ("net70", "no_query"),
        ("net70", "flat"),
        ("static_refine", "net70"),
        ("static_refine_unfilt", "net70_unfilt"),
        ("atb_video_fixed", "atb_single_fixed"),
    ]

    assets_names = [n for n in names if meta_rows[n]["partition"] == "test_unseen_assets"]
    occl_names = [n for n in names if meta_rows[n]["partition"] == "test_unseen_occlusions"]
    accepted_names = [n for n in names if meta_rows[n]["sr_used"]]

    track_a = dict(
        all_30=summarize_subset(table, names, pairs),
        test_unseen_assets_15=summarize_subset(table, assets_names, pairs),
        test_unseen_occlusions_15=summarize_subset(table, occl_names, pairs),
        static_refine_accepted_subset=summarize_subset(table, accepted_names, [("static_refine", "net70"), ("static_refine_unfilt", "net70_unfilt")])
        if accepted_names
        else None,
        static_refine_acceptance=dict(
            accepted=len(accepted_names),
            total=len(names),
            rate=round(len(accepted_names) / len(names), 4),
            accepted_scenes=accepted_names,
            rejected_scenes=[n for n in names if not meta_rows[n]["sr_used"]],
        ),
        sam_f030_iou=dict(
            mean=round(float(np.mean([meta_rows[n]["sam_f030_iou"] for n in names])), 4),
            median=round(float(np.median([meta_rows[n]["sam_f030_iou"] for n in names])), 4),
            min=round(float(np.min([meta_rows[n]["sam_f030_iou"] for n in names])), 4),
        ),
    )

    # Track B summary (fully automatic official CLI)
    track_b = None
    tb_files = sorted(tb_dir.glob("*.json")) if tb_dir.is_dir() else []
    if len(tb_files) == 30:
        tb_rows = {p.stem: json.loads(p.read_text()) for p in tb_files}
        ok_def = [r for r in tb_rows.values() if r["default_run"]["exit_code"] == 0]
        ok_sr = [r for r in tb_rows.values() if r["static_refine_run"]["exit_code"] == 0]
        used_sr = [r for r in ok_sr if r.get("static_refine_used")]
        rej_sr = [r for r in ok_sr if not r.get("static_refine_used")]

        def _agg_flicker(rows, key):
            out = {}
            for z in ("all", "rim", "fg", "bg"):
                vals = [r[key][z] for r in rows if r.get(key) and r[key].get(z) is not None]
                if vals:
                    out[z] = dict(mean=round(float(np.mean(vals)), 4), median=round(float(np.median(vals)), 4), n=len(vals))
            return out

        def _agg_focus(rows, key):
            stds = [r[key]["std"] for r in rows if r.get(key) and r[key].get("std") is not None]
            jumps = [r[key]["max_jump"] for r in rows if r.get(key) and r[key].get("max_jump") is not None]
            return dict(
                n=len(stds),
                mean_std=round(float(np.mean(stds)), 4) if stds else None,
                mean_max_jump=round(float(np.mean(jumps)), 4) if jumps else None,
                global_max_jump=round(float(np.max(jumps)), 4) if jumps else None,
            )

        ious = [r["auto_linked_f030_iou"] for r in ok_def if r.get("auto_linked_f030_iou") is not None]
        rej_diffs = [r["sr_vs_def_max_px_diff"] for r in rej_sr if r.get("sr_vs_def_max_px_diff") is not None]
        track_b = dict(
            total_scenes=len(tb_rows),
            default_completed=len(ok_def),
            static_refine_completed=len(ok_sr),
            failed_default=[r["scene_id"] for r in tb_rows.values() if r["default_run"]["exit_code"] != 0],
            failed_static_refine=[r["scene_id"] for r in tb_rows.values() if r["static_refine_run"]["exit_code"] != 0],
            auto_linked_f030_iou=dict(
                mean=round(float(np.mean(ious)), 4) if ious else None,
                median=round(float(np.median(ious)), 4) if ious else None,
                min=round(float(np.min(ious)), 4) if ious else None,
                iou_ge_05=int(sum(v >= 0.5 for v in ious)),
                iou_ge_08=int(sum(v >= 0.8 for v in ious)),
            ),
            static_refine_acceptance=dict(
                accepted=len(used_sr),
                completed=len(ok_sr),
                rate=round(len(used_sr) / max(1, len(ok_sr)), 4),
                accepted_scenes=[r["scene_id"] for r in used_sr],
                rejected_max_px_diff=int(max(rej_diffs)) if rej_diffs else None,
            ),
            focus_default=_agg_focus(ok_def, "default_focus"),
            focus_static_refine=_agg_focus(ok_sr, "static_refine_focus"),
            flicker_default_all=_agg_flicker(ok_def, "flicker_default"),
            flicker_static_refine_all=_agg_flicker(ok_sr, "flicker_static_refine"),
            flicker_default_accepted=_agg_flicker(used_sr, "flicker_default"),
            flicker_static_refine_accepted=_agg_flicker(used_sr, "flicker_static_refine"),
            per_scene=tb_rows,
        )

    # Per-scene summary table (for failure analysis & webpage)
    per_scene_psnr = {}
    for n in names:
        per_scene_psnr[n] = dict(meta=meta_rows[n], timing=timing_rows[n], psnr={})
        for arm in MAIN_ARMS:
            if arm in table[n]:
                per_scene_psnr[n]["psnr"][arm] = {
                    f"{shot}_{z}": round(float(psnr(np.array(table[n][arm][shot][z], dtype=np.float64))), 3)
                    if table[n][arm][shot][z][0] > 0
                    else None
                    for shot in SHOTS
                    for z in ZONES
                }

    # Efficiency summary
    eff = {}
    for k in ("ours_build_25f_s", "ours_sr_25f_s", "ours_peak_build_gib", "ours_peak_sr_gib", "sharp_s", "atb_total_s"):
        vals = [timing_rows[n][k] for n in names]
        eff[k] = dict(mean=round(float(np.mean(vals)), 2), median=round(float(np.median(vals)), 2), max=round(float(np.max(vals)), 2))

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    record = dict(
        date="2026-12-30",
        frozen_commit="eeced1e",
        eval_commit=commit,
        dataset="B-v2 sealed independent 3D test set (test_unseen_assets 15 + test_unseen_occlusions 15, N=30)",
        protocol=dict(
            depth_prior="Depth Pro 2 L (dpL)",
            default_method="net70 (ShutterPlate + ExposureQuery evidence-20261224 + refine + ReliefNet soft17 @ 0.7 + 32pt split prefilter)",
            static_refine="depth-only (front, back), doubt<=0.2, stride=4, >=2 credible keyframes, bidirectional carry, 6.4px reference aperture",
            track_a="Annotation-assisted controlled optical evaluation (blind SAM 2.1 top-ranked mask, ZERO GT-IoU selection, shared 2-scalar gauge, fixed f/1.4 near/far focus)",
            track_b="Fully automatic official CLI (python -m route3_ff_query.infer, --subject linked, ZERO GT, ZERO clicks)",
            atb_fair_video="ATB evaluated on BOTH repeated single frame (atb_single) and actual 8 continuous frames f026..f033 with real dpL depth (atb_video), each with fixed 1.0x and Oracle [0.7, 1.0, 1.185, 1.3]",
            all_scenes_included=True,
        ),
        track_a=track_a,
        track_b=track_b,
        efficiency=eff,
        per_scene=per_scene_psnr,
    )
    dump(args.record_out, record)

    # Pretty console summary
    print("=== SEALED INDEPENDENT 30-SCENE TEST SUMMARY (TRACK A: CONTROLLED OPTICAL) ===")
    m30 = track_a["all_30"]["metrics"]
    print(f"{'Arm':18s} | {'NearFull':>8s} {'NearEdg':>8s} {'NearShp':>8s} | {'FarFull':>8s} {'FarEdg':>8s} {'FarRec':>8s} | {'MeanNF':>7s} {'MedNF':>7s}")
    print("-" * 105)
    for arm in MAIN_ARMS:
        if arm not in m30:
            continue
        g = lambda k, fld="pooled_db": f"{m30[arm][k][fld]:8.2f}" if m30[arm].get(k) else "     N/A"
        print(
            f"{arm:18s} | {g('near_full')} {g('near_edge')} {g('near_sharp')} | "
            f"{g('far_full')} {g('far_edge')} {g('far_recoverable')} | "
            f"{m30[arm]['near_full']['mean_db']:7.2f} {m30[arm]['near_full']['median_db']:7.2f}"
        )
    print("\n=== PAIRED BOOTSTRAP COMPARISONS (ALL 30 SCENES, POOLED-SSE / MEAN) ===")
    for k, v in track_a["all_30"]["pairs"].items():
        nf, ff, fr = v["near_full"], v["far_full"], v["far_recoverable"]
        print(
            f"{k:34s} | NF {nf['pooled_diff']:+.2f} [{nf['pooled_ci95'][0]:+.2f},{nf['pooled_ci95'][1]:+.2f}] ({nf['wins']}/{nf['n']}) | "
            f"FF {ff['pooled_diff']:+.2f} [{ff['pooled_ci95'][0]:+.2f},{ff['pooled_ci95'][1]:+.2f}] | "
            f"FR {fr['pooled_diff']:+.2f} [{fr['pooled_ci95'][0]:+.2f},{fr['pooled_ci95'][1]:+.2f}]"
        )
    print("\nStatic-refine acceptance (Track A):", track_a["static_refine_acceptance"]["accepted"], "/", track_a["static_refine_acceptance"]["total"])
    if track_b:
        print("\n=== TRACK B: FULLY AUTOMATIC OFFICIAL CLI (N=30) ===")
        print("Completed def/sr:", track_b["default_completed"], "/", track_b["static_refine_completed"])
        print("Auto linked f030 IoU:", track_b["auto_linked_f030_iou"])
        print("SR acceptance:", track_b["static_refine_acceptance"]["accepted"], "/", track_b["static_refine_acceptance"]["completed"],
              "rejected max px diff:", track_b["static_refine_acceptance"]["rejected_max_px_diff"])
        print("Flicker def (all):", track_b["flicker_default_all"])
        print("Flicker sr  (all):", track_b["flicker_static_refine_all"])


if __name__ == "__main__":
    main()
