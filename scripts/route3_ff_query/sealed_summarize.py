"""Aggregate all Track A (controlled optical) and Track B (fully automatic official CLI)
results on the 30 sealed v2 3D test scenes into final paper tables and machine-readable JSON.

Includes:
  - Corrected ATB continuous video (KEEP=5, CENTER_OFFSET=4, aligned to f030) from --atb-video-dir
  - External baselines: ATB (single & video, fixed 1.0x & Oracle), SHARP, Dr.Bokeh, MagicBokeh, VBR
  - Frozen Ours (eeced1e): no_query (all cross-frame observation processing off), flat (no 3D relief),
    net70 (default), static_refine (depth-only, doubt<=0.2, stride=4, >=2 kfs, bidirectional carry, 6.4px ref)
  - Track B time-varying unified evaluation mask temporal flicker (matched valid scenes + Bootstrap 95% CI)
  - Split breakdowns: test_unseen_assets (15, unseen assets/layouts) vs test_unseen_occlusions (15, unseen occlusion
    configurations, which by B-v2 specification may reuse training assets)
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
    "magicbokeh",
    "atb_single_fixed",
    "atb_single_oracle",
    "atb_video_fixed",
    "atb_video_oracle",
    "vbr",
    "drbokeh",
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
    candidates = [v for k, v in atb_scores.items() if k.startswith(prefix) and not k.endswith("_oracle")]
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

    pooled_diff = float(psnr(xa.sum(0)) - psnr(xb.sum(0)))
    pooled_boot = psnr(xa[idx].sum(1)) - psnr(xb[idx].sum(1))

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
    p.add_argument("--atb-video-dir", type=Path, default=None, help="Corrected ATB video scores dir (KEEP=5)")
    p.add_argument("--track-b-tv", type=Path, default=None, help="Time-varying Track B temporal JSON")
    p.add_argument("--efficiency-json", type=Path, default=None, help="Same-GPU exclusive efficiency benchmark JSON")
    p.add_argument("--perceptual-json", type=Path, default=None, help="Uniform SSIM/LPIPS JSON across all methods")
    p.add_argument("--record-out", type=Path, required=True)
    args = p.parse_args()

    ours_dir = args.work_root / "ours/scores"
    sharp_dir = args.work_root / "sharp/scores"
    atb_dir = args.work_root / "atb/scores"
    atb_vid_dir = (args.atb_video_dir / "scores") if args.atb_video_dir is not None else atb_dir
    drb_dir = args.work_root / "drbokeh/scores"
    mb_dir = args.work_root / "magicbokeh/scores"
    vbr_dir = args.work_root / "vbr/scores"
    tb_dir = args.work_root / "track_b/scores"
    inputs_dir = args.work_root / "inputs"

    names = sorted(p.stem for p in ours_dir.glob("*.json"))
    if len(names) != 30:
        raise RuntimeError(f"Expected 30 sealed scene scores in {ours_dir}, found {len(names)}")

    has_drb = drb_dir.is_dir() and len(list(drb_dir.glob("*.json"))) == 30
    has_mb = mb_dir.is_dir() and len(list(mb_dir.glob("*.json"))) == 30
    has_vbr = vbr_dir.is_dir() and len(list(vbr_dir.glob("*.json"))) == 30

    table = {}
    meta_rows = {}
    timing_rows = {}

    for name in names:
        o = json.loads((ours_dir / f"{name}.json").read_text())
        s = json.loads((sharp_dir / f"{name}.json").read_text())
        a_sgl = json.loads((atb_dir / f"{name}.json").read_text())
        a_vid = json.loads((atb_vid_dir / f"{name}.json").read_text())
        m = json.loads((inputs_dir / name / "meta.json").read_text())

        row = {}
        row.update(o["scores"])
        row["sharp"] = s["scores"]["sharp"]

        # ATB single-frame repeat from atb_dir, ATB continuous video from corrected atb_vid_dir (KEEP=5)
        atb_merged = {}
        for k_a, v_a in a_sgl["scores"].items():
            if k_a.startswith("atb_single_"):
                atb_merged[k_a] = v_a
        for k_a, v_a in a_vid["scores"].items():
            if k_a.startswith("atb_video_"):
                atb_merged[k_a] = v_a
        row.update(atb_merged)
        for mode in ("single", "video"):
            orc = build_atb_oracle(atb_merged, mode)
            if orc is not None:
                row[f"atb_{mode}_oracle"] = orc

        t_row = dict(
            ours_build_25f_s=o["timing"]["build_25f_s"],
            ours_sr_25f_s=o["timing"]["static_refine_25f_s"],
            ours_peak_build_gib=o["timing"]["peak_build_gib"],
            ours_peak_sr_gib=o["timing"]["peak_sr_gib"],
            sharp_s=s["seconds"],
            atb_video_4gains_s=a_vid["seconds"],
        )
        if has_drb:
            dr = json.loads((drb_dir / f"{name}.json").read_text())
            row["drbokeh"] = dr["scores"]["drbokeh"]
            t_row["drbokeh_2shots_s"] = dr["seconds"]
        if has_mb:
            mb = json.loads((mb_dir / f"{name}.json").read_text())
            row["magicbokeh"] = mb["scores"]["magicbokeh"]
            t_row["magicbokeh_2shots_s"] = mb["seconds"]
        if has_vbr:
            vb = json.loads((vbr_dir / f"{name}.json").read_text())
            row["vbr"] = vb["scores"]["vbr"]
            t_row["vbr_2shots_s"] = vb["seconds"]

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
            sr_rejected_reason=o["static_refine_log"].get("rejected_reason"),
        )
        timing_rows[name] = t_row

    pairs = [
        ("net70", "magicbokeh"),
        ("net70", "atb_single_fixed"),
        ("net70", "atb_single_oracle"),
        ("net70", "atb_video_fixed"),
        ("net70", "atb_video_oracle"),
        ("net70", "vbr"),
        ("net70", "drbokeh"),
        ("net70", "sharp"),
        ("static_refine", "magicbokeh"),
        ("static_refine", "atb_single_fixed"),
        ("static_refine", "atb_single_oracle"),
        ("static_refine", "atb_video_fixed"),
        ("static_refine", "atb_video_oracle"),
        ("static_refine", "vbr"),
        ("static_refine", "drbokeh"),
        ("static_refine", "sharp"),
        ("net70", "no_query"),
        ("net70", "flat"),
        ("static_refine", "net70"),
        ("static_refine_unfilt", "net70_unfilt"),
        ("atb_video_fixed", "atb_single_fixed"),
        ("atb_video_oracle", "atb_single_oracle"),
    ]

    assets_names = [n for n in names if meta_rows[n]["partition"] == "test_unseen_assets"]
    occl_names = [n for n in names if meta_rows[n]["partition"] == "test_unseen_occlusions"]
    accepted_names = [n for n in names if meta_rows[n]["sr_used"]]

    track_a = dict(
        all_30=summarize_subset(table, names, pairs),
        test_unseen_assets_15=summarize_subset(table, assets_names, pairs),
        test_unseen_occlusions_15=summarize_subset(table, occl_names, pairs),
        static_refine_accepted_subset=summarize_subset(
            table, accepted_names, [("static_refine", "net70"), ("static_refine_unfilt", "net70_unfilt")]
        )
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

    # Track B summary (fully automatic official CLI + time-varying unified mask temporal metrics)
    track_b = None
    tb_files = sorted(tb_dir.glob("*.json")) if tb_dir.is_dir() else []
    if len(tb_files) == 30:
        tb_rows = {p.stem: json.loads(p.read_text()) for p in tb_files}
        ok_def = [r for r in tb_rows.values() if r["default_run"]["exit_code"] == 0]
        ok_sr = [r for r in tb_rows.values() if r["static_refine_run"]["exit_code"] == 0]
        matched = [r for r in tb_rows.values() if r["default_run"]["exit_code"] == 0 and r["static_refine_run"]["exit_code"] == 0]
        used_sr = [r for r in matched if r.get("static_refine_used")]
        rej_sr = [r for r in matched if not r.get("static_refine_used")]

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
        tv_block = json.loads(args.track_b_tv.read_text()) if (args.track_b_tv and args.track_b_tv.is_file()) else None
        track_b = dict(
            total_scenes=len(tb_rows),
            default_completed=len(ok_def),
            static_refine_completed=len(ok_sr),
            matched_valid_scenes=len(matched),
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
                completed=len(matched),
                rate=round(len(used_sr) / max(1, len(matched)), 4),
                accepted_scenes=[r["scene_id"] for r in used_sr],
                rejected_max_px_diff=int(max(rej_diffs)) if rej_diffs else None,
            ),
            focus_default_matched=_agg_focus(matched, "default_focus"),
            focus_static_refine_matched=_agg_focus(matched, "static_refine_focus"),
            temporal_time_varying=(
                {k: v for k, v in tv_block.items() if k != "per_scene"} if tv_block is not None else None
            ),
            per_scene=tb_rows,
        )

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

    eff_multi = {}
    for k in sorted({kk for r in timing_rows.values() for kk in r}):
        vals = [timing_rows[n][k] for n in names if k in timing_rows[n]]
        eff_multi[k] = dict(mean=round(float(np.mean(vals)), 2), median=round(float(np.median(vals)), 2), max=round(float(np.max(vals)), 2))

    eff_exclusive = json.loads(args.efficiency_json.read_text()) if (args.efficiency_json and args.efficiency_json.is_file()) else None
    perceptual = json.loads(args.perceptual_json.read_text()) if (args.perceptual_json and args.perceptual_json.is_file()) else None

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    record = dict(
        date="2026-12-30",
        frozen_commit="eeced1e",
        eval_commit=commit,
        dataset=dict(
            total=30,
            test_unseen_assets=dict(n=15, description="Unseen 3D assets, HDRIs, materials, and layouts"),
            test_unseen_occlusions=dict(
                n=15,
                description="Unseen occlusion configurations/trajectories; per B-v2 protocol, training-pool 3D assets may be reused",
            ),
        ),
        protocol=dict(
            depth_prior="Depth Pro 2 L (dpL)",
            default_method="net70 (ShutterPlate + ExposureQuery evidence-20261224 + refine + ReliefNet soft17 @ 0.7 + 32pt split prefilter)",
            static_refine="depth-only (front, back), doubt<=0.2, stride=4, >=2 credible keyframes, bidirectional carry, 6.4px reference aperture",
            track_a="Annotation-assisted controlled optical evaluation: SAM 2.1 prompted with GT enclosing box + up to 5 interior points on f030, selecting SAM's own top-ranked candidate (ZERO GT-IoU selection), propagated across f018..f042; shared 2-scalar gauge and fixed f/1.4 near/far commands",
            track_b="Fully automatic official CLI (python -m route3_ff_query.infer, --subject linked, ZERO GT, ZERO clicks); temporal flicker evaluated with time-varying unified masks from 5 GT pinhole keyframes (f021,f026,f030,f035,f040) + independent input-RGB RAFT propagation on matched valid scenes",
            attribution_notes=dict(
                no_query="Disables ExposureQuery, give_back, cross-frame bank repair in repair_layers, and Steady temporal smoothing simultaneously -> net70 vs no_query (+0.846 dB FarRecov) is attributed to overall cross-frame observation processing, not ExposureQuery alone",
                relief_near_ci="net70 vs flat NearFull +0.60 dB has 95% CI [-0.06, +1.29] crossing zero (not statistically significant); FarFull +0.47 [+0.12, +0.69] and FarRecov +0.51 [+0.04, +0.92] are significant",
                atb_video_fix="Corrected off-by-one 1-based indexing in sealed_eval_atb.py (CENTER_OFFSET=4, KEEP=5 -> f030 in f026..f033); old c702bbc ATB video numbers (f029 mismatch) and diffusion-drift claim are withdrawn",
                frozen_3layer_blocker="Preserved frozen eeced1e behavior where refine_clip raises ValueError on 3-layer use_blocker scenes (Track A fallback on occlusions-004/012; Track B CLI exit 1 on occlusions-003)",
            ),
            baseline_audit=dict(
                ATB=dict(
                    source="Any-to-Bokeh (official repo, frozen commit verified via tree.json; SVD-XT base)",
                    inputs="RGB [0,1] on 1024x576 letterboxed canvas -> central 512x512 crop; shared dpL disparity normalized to [0,255]; focus=(focus_g-lo)/(hi-lo); strength K calibrated via SLOPE",
                    modes="Single-frame 8f repeat (atb_single) and continuous 8f video f026..f033 with CENTER_OFFSET=4, KEEP=5 -> f030 (atb_video), each at fixed 1.0x and Oracle [0.7, 1.0, 1.185, 1.3]",
                    non_alignable="Native 1024x576 letterbox canvas introduces ~42 dB resample round-trip floor; diffusion single-step response to K varies per scene (hence Oracle bound included)",
                ),
                SHARP=dict(
                    source="Apple SHARP (arXiv 2512.10685, sharp_2572gikvuh.pt, eps2d=0.0)",
                    inputs="Single RGB 512x512 + true focal length (in baseline's favor); two-scalar inverse-depth alignment using shared f030 blind SAM2 mask; 32-pt split pupil",
                    non_alignable="Single-view model cannot use multi-frame observations or shared dpL depth; uses its own internal metric 3DGS prediction",
                ),
                DrBokeh=dict(
                    source="Dr.Bokeh (CVPR 2023, commit 24d96e4fb76a698494e86835c84a7c45ae2ebc10, grid2d_16x16 CUDA scatter, lens=71)",
                    inputs="RGB float32 [0,1] 512x512; shared dpL disparity mapped via exact CoC-preserving map_geometry (radius px); shared blind SAM2 f030 mask passed as alpha_override (LDF/MiDaS bypassed); gamma=2.2, offset=0.0",
                    non_alignable="Single-frame LaMa RGB/depth inpainting cannot use cross-frame views; CUDA kernel uses scatter_dis=|CoC|+1.0 soft floor; disparity-domain occlusion threshold is not affine-invariant",
                ),
                MagicBokeh=dict(
                    source="MagicBokeh (CVPR 2026, official repo + lora.pkl + sd21-base; 6 ControlNet XFormersAttnProcessor swapped to identical PyTorch SDPA AttnProcessor2_0 while all 9 UNet LoRAAttnMaskProcessor remain intact)",
                    inputs="RGB uint8 512x512 (single tile); shared dpL disparity quantized to [0,255]; defocus=|d-f|*(K/32) with K=rad_px*span; prompt='high quality,' (matches official demo.py; synthetic probe verified identical blur radius to inference.py prompt='')",
                    non_alignable="Symmetric |d-f| ignores foreground/background CoC sign; native K-to-radius response on synthetic 512x512 step edge is R_eff/K ~= 0.30 (under-blurs at nominal K); single-frame diffusion generator + AdaIN color fix",
                ),
                VBR=dict(
                    source="Refocusing Any Video / VBR stage (SIGGRAPH Asia 2026, commit 21d08ffd7fb9a9ffa5c90e04b71f8abe60aeb2ac, vbr_weights/checkpoint-100000 + svdh, 25 steps fp16)",
                    inputs="14-frame continuous RGB window f024..f037 (512x512, RGB [-1,1]) with f030 at LOCAL_CENTER=6 (empirically verified 30/30 Near, 27/30 Far aligned to f030); signed defocus=(g-focus_g)*(2*rad_px)/100.0 (synthetic step-edge probe confirmed VBR coc is CoC diameter: R_eff/|coc| ~= 0.50, near=1 far=0 polarity matches VDA)",
                    non_alignable="14-frame even window places f030 at index 6 (6 before, 7 after); 25-step SVD diffusion stochasticity and VAE reconstruction loss at 512x512",
                ),
            ),
            all_scenes_included=True,
        ),
        track_a=track_a,
        track_a_perceptual=perceptual,
        track_b=track_b,
        efficiency_multi_gpu_run=eff_multi,
        efficiency_exclusive_4090d=eff_exclusive,
        per_scene=per_scene_psnr,
    )
    args.record_out.parent.mkdir(parents=True, exist_ok=True)
    args.record_out.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8")

    print("=== SEALED INDEPENDENT 30-SCENE TEST SUMMARY (TRACK A: CONTROLLED OPTICAL, CORRECTED) ===")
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
    print("\n=== PAIRED BOOTSTRAP COMPARISONS (ALL 30 SCENES, POOLED-SSE) ===")
    for k, v in track_a["all_30"]["pairs"].items():
        nf, ff, fr = v["near_full"], v["far_full"], v["far_recoverable"]
        print(
            f"{k:36s} | NF {nf['pooled_diff']:+.2f} [{nf['pooled_ci95'][0]:+.2f},{nf['pooled_ci95'][1]:+.2f}] ({nf['wins']}/{nf['n']}) | "
            f"FF {ff['pooled_diff']:+.2f} [{ff['pooled_ci95'][0]:+.2f},{ff['pooled_ci95'][1]:+.2f}] | "
            f"FR {fr['pooled_diff']:+.2f} [{fr['pooled_ci95'][0]:+.2f},{fr['pooled_ci95'][1]:+.2f}]"
        )


if __name__ == "__main__":
    main()
