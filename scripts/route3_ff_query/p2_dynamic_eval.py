"""P2 dynamic silhouette temporal stability & give_back activation audit on representative
25-frame dynamic focus-pull clips (take-00..07, official DP2 L depth & tracked masks).

Compares strictly isolated arms (sharing identical ReliefNet 0.7 + Steady depth & pull curve):
  Q0_single, Q1_mono_mpv_ref, Q2_bank_weighted, Q3_query_fixed_a, Q4_query_joint_a, Q5_full_frozen

Measures flow-aligned temporal flicker (rim / fg / bg) across 25 continuous frames, give_back
edited pixel fraction, and saves representative frames for the Tab 6 visual comparison webpage.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_alpha import distance as signed_distance
from src.ff_background_store import agreement, pixels
from src.ff_disparity import RADIUS as CONTROL_STRENGTH
from src.ff_exposure_query import ExposureQuery
from src.ff_layer_repair import repair_layers
from src.ff_motion_ownership import give_back, neighbours
from src.ff_near import NearLayer
from src.ff_quadrature import pupil
from src.ff_query_flow import raw_flow, source_indices, stream_banks
from src.ff_query_inference import RADIUS as UNIT_RADIUS
from src.ff_query_inference import decode, layers, predict, resize, restore, working_size
from src.ff_query_observations import sensor_channels
from src.ff_rack import pull_curve
from src.ff_rack_near import use_blocker
from src.ff_relief import MODEST, ReliefNet, Steady, apply as raise_front, predict as predict_relief
from src.ff_shutter import ShutterPlate
from src.ff_video_io import dump
from src.ff_video_models import load_raft
from src.ff_video_priors import lens_profile

from .assets import DEFAULT
from .motion_replay import images
from .p1_geom_ablation import clone_layers
from .p2_query_ablation import apply_fixed_alpha_bg, bank_confidence_aggregate, mono_mpv_alg1_aggregate
from .photo_lens_video import warp_img

RELIEF_WEIGHTS = Path("models/ours/relief/soft17-20261224/relief.pt")
ARMS = ("Q0_single", "Q1_mono_mpv_ref", "Q2_bank_weighted", "Q3_query_fixed_a", "Q4_query_joint_a", "Q5_full_frozen")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--clips", nargs="+", default=[f"take-{i:02d}" for i in range(8)])
    p.add_argument("--save-clips", nargs="*", default=["take-00", "take-02"])
    args = p.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(2)

    plate = restore(ShutterPlate(), DEFAULT / "plate.pt")
    query = restore(ExposureQuery(), DEFAULT / "motion.pt")
    query.match_exposure = True
    near_net = restore(NearLayer(), DEFAULT / "near.pt")
    near_net.skip_own_rim = True
    relief = restore(ReliefNet(), RELIEF_WEIGHTS)
    raft, raft_trans = load_raft()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")

    args.out_root.mkdir(parents=True, exist_ok=True)
    results = {}

    for name in args.clips:
        t0 = time.monotonic()
        folder = args.data / "more" / name
        seen = images(folder, range(25))
        rgb = np.stack([seen[j] for j in range(25)])
        q_raw = np.load(folder / "dpL.npy")
        masks_raw = np.load(folder / "track-cluster-dpL.npy")
        profile, near_curve, end_val = lens_profile(q_raw, masks_raw)
        pull = pull_curve(near_curve, end_val, 5, 21)[1]

        w_sz = working_size(rgb[0].shape)
        z = np.stack([resize(v) for v in q_raw])
        masks = np.stack([cv2.resize(v.astype("uint8"), w_sz, interpolation=cv2.INTER_NEAREST_EXACT) > 0 for v in masks_raw])
        occ, _ = use_blocker(profile, masks_raw, near_curve)
        steady = Steady((raft, raft_trans))
        uv = pixels(w_sz[1], w_sz[0], "cuda")

        prev_img = {}
        flk = {a: {"rim": [], "fg": [], "bg": []} for a in ARMS}
        gb_changed_px = 0
        gb_frames = 0
        save_this = name in set(args.save_clips)
        if save_this:
            (args.out_root / "frames" / name).mkdir(parents=True, exist_ok=True)

        with torch.no_grad():
            for j, bank, *fields in stream_banks(
                rgb, z.astype(np.float32) / 255.0, masks, raft, raft_trans,
                reuse=True, compact=False, with_flow=True,
            ):
                x = rgb[j]
                guide = resize(profile[j].astype(np.float32) / 255.0)
                ref = predict(
                    plate, x[:, :, ::-1].copy(), masks[j], guide, float(near_curve[j]),
                    0.8 * CONTROL_STRENGTH, blocker=near_net if occ else None,
                )
                sensors = np.concatenate(sensor_channels(x, masks[j], z[j]), axis=2)
                signal = torch.as_tensor(sensors, device="cuda").permute(2, 0, 1)[None]
                base = layers(ref)
                field = torch.as_tensor(signed_distance(masks[j]).clip(-120, 120), device="cuda")[None, None].float()
                signed = 0.8 * CONTROL_STRENGTH * (
                    torch.as_tensor(guide, device="cuda")[None, None].float() - float(near_curve[j])
                )
                q_full = query(base, signal, bank)[0]
                near_nb = neighbours(rgb, masks, source_indices(j, len(rgb)), fields[0])
                gb_sc, gb_mask = give_back(q_full, field, bank, *near_nb, signed)
                chg = int(gb_mask.sum()) if isinstance(gb_mask, torch.Tensor) else 0
                if chg > 0:
                    gb_changed_px += chg
                    gb_frames += 1
                cur_full = repair_layers(gb_sc, field, UNIT_RADIUS, bank)
                shown = torch.as_tensor(x.copy(), device="cuda").permute(2, 0, 1)[None].float() / 255.0
                h_raw, _ = predict_relief(relief, cur_full, shown, signed, field, UNIT_RADIUS, UNIT_RADIUS)
                h_smooth = MODEST * steady(x, h_raw, field)

                base_c = clone_layers(base)
                q_fix_a = replace(clone_layers(query(base, signal, bank, mode="fixed_coverage")[0]), d=base_c.d, gs=base_c.gs)
                q_joint = replace(clone_layers(q_full), d=base_c.d, gs=base_c.gs)
                q_mpv_bg, q_mpv_w = mono_mpv_alg1_aggregate(rgb, masks, j, source_indices(j, len(rgb)), fields[0])
                q_mpv = apply_fixed_alpha_bg(base_c, q_mpv_bg, q_mpv_w, field, do_exposure=True)
                q_bw = bank_confidence_aggregate(base_c, bank, field)

                arm_scenes = {
                    "Q0_single": clone_layers(raise_front(base_c, h_smooth)),
                    "Q1_mono_mpv_ref": clone_layers(raise_front(q_mpv, h_smooth)),
                    "Q2_bank_weighted": clone_layers(raise_front(q_bw, h_smooth)),
                    "Q3_query_fixed_a": clone_layers(raise_front(q_fix_a, h_smooth)),
                    "Q4_query_joint_a": clone_layers(raise_front(q_joint, h_smooth)),
                    "Q5_full_frozen": clone_layers(raise_front(clone_layers(cur_full), h_smooth)),
                }

                if j > 0:
                    fwd, bwd = raw_flow(raft, raft_trans, rgb[j], rgb[j - 1 : j], pairs=1)[0]
                    wt = agreement(
                        torch.as_tensor(rgb[j].copy(), device="cuda").permute(2, 0, 1).float() / 255.0,
                        torch.as_tensor(rgb[j - 1].copy(), device="cuda").permute(2, 0, 1).float() / 255.0,
                        fwd.double(), bwd.double(), uv,
                    ).float()
                    fl_f = fwd.float()
                    fg_m = (field[0, 0] > 2).float()
                    rim_m = (field[0, 0].abs() <= 6).float()
                    bg_m = (field[0, 0] < -2).float()

                amt = float(pull[j])
                for a in ARMS:
                    im_u8 = decode(arm_scenes[a], amt, disk, "adaptive", True, radius=UNIT_RADIUS)
                    im_t = torch.as_tensor(im_u8.copy(), device="cuda").permute(2, 0, 1).float() / 255.0
                    if j > 0:
                        diff = (im_t - warp_img(prev_img[a], fl_f)).abs().mean(0) * 255.0
                        for zn, zm in (("rim", rim_m), ("fg", fg_m), ("bg", bg_m)):
                            m = zm * wt
                            flk[a][zn].append(float((diff * m).sum() / m.sum().clamp_min(1.0)))
                    prev_img[a] = im_t
                    if save_this and j in (0, 12, 20):
                        cv2.imwrite(str(args.out_root / "frames" / name / f"{a}_f{j:02d}.png"), im_u8[:, :, ::-1])
                if save_this and j in (0, 12, 20):
                    cv2.imwrite(str(args.out_root / "frames" / name / f"input_f{j:02d}.png"), rgb[j][:, :, ::-1])

        results[name] = {
            "give_back_frames": gb_frames,
            "give_back_total_pixels": gb_changed_px,
            "flicker": {a: {zn: round(float(np.mean(v)), 4) for zn, v in flk[a].items()} for a in ARMS},
        }
        rims = {a[:2]: results[name]["flicker"][a]["rim"] for a in ARMS}
        print(f"[P2-dyn] {name} gb_fr={gb_frames} gb_px={gb_changed_px} rim_flk={rims} ({time.monotonic()-t0:.1f}s)", flush=True)

    summary = {
        "clips": args.clips,
        "mean_flicker": {
            a: {zn: round(float(np.mean([results[c]["flicker"][a][zn] for c in args.clips])), 4) for zn in ("rim", "fg", "bg")}
            for a in ARMS
        },
        "total_give_back_frames": sum(results[c]["give_back_frames"] for c in args.clips),
        "per_clip": results,
    }
    dump(args.out_root / "p2_dynamic_summary.json", summary)
    print("\nMEAN DYNAMIC FLICKER:", json.dumps(summary["mean_flicker"], indent=2))


if __name__ == "__main__":
    main()
