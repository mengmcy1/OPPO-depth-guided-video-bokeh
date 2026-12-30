"""Track A controlled optical evaluation of frozen Ours (eeced1e) arms on the 30 sealed scenes.

Evaluates on identical frozen inputs (dpL depth, blind SAM 2.1 masks, shared two-scalar gauge,
fixed f/1.4 near & far focus commands):
  - no_query      : single-frame ShutterPlate + ReliefNet 0.7 (no cross-frame ExposureQuery)
  - flat          : ExposureQuery + border repair without 3D subject relief (relief_amount=0.0)
  - net70         : exact frozen default (dpL + ExposureQuery evidence-20261224 + refine + ReliefNet 0.7)
  - static_refine : exact frozen --static-refine (refine_clip: depth-only, doubt<=0.2, stride=4,
                    >=2 credible keyframes, bidirectional carry, UNIT_RADIUS=6.4px reference aperture;
                    rejected clips fall back cleanly to net70 and are scored as part of all 30 scenes)

Scores BOTH the official prefiltered 32-pt split-pupil renderer (matching infer.py) and
unfiltered 32-pt split-pupil renderer (matching dev unified_static.py) for full transparency.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from route3_ff_optics.data import srgb
from src.ff_alpha import distance as signed_distance
from src.ff_disparity import RADIUS as CONTROL_STRENGTH
from src.ff_exposure_query import ExposureQuery
from src.ff_joint_motion import refine_clip
from src.ff_layer_repair import repair_layers
from src.ff_motion_ownership import give_back, neighbours
from src.ff_near import NearLayer
from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_query_flow import source_indices, stream_banks
from src.ff_query_inference import RADIUS as UNIT_RADIUS
from src.ff_query_inference import filtered, layers, predict, restore
from src.ff_query_observations import sensor_channels
from src.ff_query_surfaces import render as render_surfaces
from src.ff_rack_near import use_blocker
from src.ff_relief import MODEST, ReliefNet, Steady, apply as raise_front, predict as predict_relief
from src.ff_relief_shape import render as render_relief
from src.ff_shutter import ShutterPlate
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .assets import DEFAULT
from .sealed_prepare_inputs import CENTER, list_sealed_units

RELIEF_WEIGHTS = Path("models/ours/relief/soft17-20261224/relief.pt")


def load_gt_srgb(optical_dir: Path):
    gt = {}
    for shot, idx in (("near", 0), ("far", 1)):
        with np.load(optical_dir / f"f030-focus{idx}-N1.4-optics.npz") as z:
            im = srgb(z["rgb_linear"].astype(np.float32)).astype(np.float32) / 255.0
            gt[shot] = torch.as_tensor(im, device="cuda").permute(2, 0, 1)  # (3, H, W)
    return gt


def load_zones(inp_dir: Path):
    with np.load(inp_dir / "zones.npz") as z:
        full = torch.ones((512, 512), device="cuda", dtype=torch.float32)
        return {
            "near": {
                "full": full,
                "edge": torch.as_tensor(z["edge"].astype(np.float32), device="cuda"),
                "sharp": torch.as_tensor(z["sharp_near"].astype(np.float32), device="cuda"),
                "inside": torch.as_tensor(z["inside_fg"].astype(np.float32), device="cuda"),
                "recoverable": torch.as_tensor(z["rec_near"].astype(np.float32), device="cuda"),
            },
            "far": {
                "full": full,
                "edge": torch.as_tensor(z["edge"].astype(np.float32), device="cuda"),
                "sharp": torch.as_tensor(z["sharp_far"].astype(np.float32), device="cuda"),
                "inside": torch.as_tensor(z["inside_fg"].astype(np.float32), device="cuda"),
                "recoverable": torch.as_tensor(z["rec_far"].astype(np.float32), device="cuda"),
            },
        }


@torch.inference_mode()
def render_shot(scene, focus_gauge, radius_px, disk, use_prefilter=True):
    # Note: in filtered(), amount satisfies (1 - amount) == focus_gauge -> amount = 1 - focus_gauge
    amount = 1.0 - float(focus_gauge)
    active = filtered(scene, amount, disk, radius=float(radius_px)) if use_prefilter else scene
    cmd = scene.d.new_tensor([[float(focus_gauge), float(radius_px)]])
    if active.blocker is not None:
        im = display(render_surfaces(active, cmd, disk, base_mode="adaptive", chunk=8)[0])
    else:
        im = display(render_relief(active, cmd, disk, fill=True)[0])
    if not torch.isfinite(im).all():
        raise FloatingPointError("Non-finite rendered radiance")
    return im


def score_image(pred, target, zones):
    err = (pred - target).square().mean(dim=0)  # (H, W)
    out = {}
    for zname, w in zones.items():
        wsum = float(w.sum())
        esum = float((err * w).sum(dtype=torch.float64))
        out[zname] = [wsum, esum]
    return out


def to_u8(tensor_chw):
    return (tensor_chw.clamp(0, 1) * 255.0 + 0.5).byte().permute(1, 2, 0).cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sealed-root", type=Path, required=True)
    p.add_argument("--inputs-root", type=Path, required=True)
    p.add_argument("--optical-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=30)
    p.add_argument("--step", type=int, default=1)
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

    units = list_sealed_units(args.sealed_root)[args.start : args.stop : args.step]
    scores_dir = args.out_root / "scores"
    frames_dir = args.out_root / "frames"
    scores_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    for idx, unit in enumerate(units, 1):
        name = unit.name
        out_json = scores_dir / f"{name}.json"
        if out_json.is_file():
            print(f"[SKIP] {name}", flush=True)
            continue

        inp_dir = args.inputs_root / name
        opt_dir = args.optical_root / name
        meta = json.loads((inp_dir / "meta.json").read_text())
        rgb = np.load(inp_dir / "rgb_25.npy")
        q = np.load(inp_dir / "dpL_25.npy")
        masks = np.load(inp_dir / "masks_ctrl.npy")
        with np.load(inp_dir / "profile_ctrl.npz") as pz:
            profile = pz["profile"]
            near_curve = pz["near"]

        gt = load_gt_srgb(opt_dir)
        zones = load_zones(inp_dir)

        t_scene = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        occ, _ = use_blocker(profile, masks, near_curve)
        blocker = near_net if occ else None
        steady = Steady((raft, raft_trans))

        net70_scenes = []
        center_no_query = None
        center_flat = None

        with torch.inference_mode():
            for j, bank, flow in stream_banks(
                rgb, q.astype(np.float32) / 255.0, masks, raft, raft_trans, with_flow=True
            ):
                x = rgb[j]
                guide = profile[j].astype(np.float32) / 255.0
                ref = predict(
                    plate, x[:, :, ::-1].copy(), masks[j], guide, float(near_curve[j]),
                    0.8 * CONTROL_STRENGTH, blocker=blocker,
                )
                sensors = np.concatenate(sensor_channels(x, masks[j], q[j]), axis=2)
                signal = torch.as_tensor(sensors, device="cuda").permute(2, 0, 1)[None]
                base = layers(ref)

                field = torch.as_tensor(signed_distance(masks[j]).clip(-120, 120), device="cuda")[None, None].float()
                signed = 0.8 * CONTROL_STRENGTH * (
                    torch.as_tensor(guide, device="cuda")[None, None].float() - float(near_curve[j])
                )
                shown = torch.as_tensor(x.copy(), device="cuda").permute(2, 0, 1)[None].float() / 255.0

                # 1) Main net70 pipeline (exact frozen eeced1e motion_scenes)
                current = query(base, signal, bank)[0]
                near_obs = neighbours(rgb, masks, source_indices(j, len(rgb)), flow)
                current = give_back(current, field, bank, *near_obs, signed)[0]
                current = repair_layers(current, field, UNIT_RADIUS, bank)

                if j == CENTER:
                    center_flat = current

                height = predict_relief(relief, current, shown, signed, field, UNIT_RADIUS, UNIT_RADIUS)[0]
                height_steady = MODEST * steady(x, height, field)
                current_net70 = raise_front(current, height_steady)
                net70_scenes.append(current_net70)

                # 2) no_query ablation at CENTER (zero cross-frame observations)
                if j == CENTER:
                    nq = repair_layers(base, field, UNIT_RADIUS, None)
                    h_nq = predict_relief(relief, nq, shown, signed, field, UNIT_RADIUS, UNIT_RADIUS)[0]
                    center_no_query = raise_front(nq, MODEST * h_nq)

        t_build = time.monotonic() - t_scene
        peak_build_gib = torch.cuda.max_memory_reserved() / 2**30

        # 3) Official frozen --static-refine (refine_clip: depth-only, doubt<=0.2, stride=4, >=2 kfs, carry, 6.4px ref)
        t_sr0 = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        try:
            refined_scenes, sr_log = refine_clip(
                net70_scenes, rgb, masks, UNIT_RADIUS, (raft, raft_trans), use_held=False
            )
        except ValueError as err:
            if "Expected one plain two-layer scene" not in str(err):
                raise
            refined_scenes = net70_scenes
            sr_log = dict(
                used=False,
                stride=4,
                trust=0.2,
                use_held=False,
                accepted_keyframes=[],
                total_keyframes=7,
                keyframes=[],
                rejected_reason="blocker_3layer_unsupported_in_eeced1e",
            )
        t_sr = time.monotonic() - t_sr0
        peak_sr_gib = torch.cuda.max_memory_reserved() / 2**30

        center_arms = {
            "no_query": center_no_query,
            "flat": center_flat,
            "net70": net70_scenes[CENTER],
            "static_refine": refined_scenes[CENTER],
        }

        arm_scores = {}
        saved_frames = {
            "input": rgb[CENTER],
            "near-gt": to_u8(gt["near"]),
            "far-gt": to_u8(gt["far"]),
        }
        t_ren0 = time.monotonic()
        with torch.inference_mode():
            for arm_name, sc in center_arms.items():
                arm_scores[arm_name] = {}
                arm_scores[arm_name + "_unfilt"] = {}
                for shot in ("near", "far"):
                    focus_g, rad_px = meta["command"][shot]
                    im_filt = render_shot(sc, focus_g, rad_px, disk, use_prefilter=True)
                    arm_scores[arm_name][shot] = score_image(im_filt, gt[shot], zones[shot])
                    saved_frames[f"{shot}-{arm_name}"] = to_u8(im_filt)
                    im_unfilt = render_shot(sc, focus_g, rad_px, disk, use_prefilter=False)
                    arm_scores[arm_name + "_unfilt"][shot] = score_image(im_unfilt, gt[shot], zones[shot])
        t_ren = time.monotonic() - t_ren0

        np.savez_compressed(frames_dir / f"{name}.npz", **saved_frames)
        rec = dict(
            scene_id=name,
            partition=meta["partition"],
            category=meta["category"],
            span=meta["span"],
            sam_f030_iou=meta["sam_f030_iou"],
            occluder_used=bool(occ),
            static_refine_log=sr_log,
            scores=arm_scores,
            timing=dict(
                build_25f_s=round(t_build, 2),
                static_refine_25f_s=round(t_sr, 2),
                render_all_arms_s=round(t_ren, 2),
                peak_build_gib=round(peak_build_gib, 2),
                peak_sr_gib=round(peak_sr_gib, 2),
            ),
        )
        dump(out_json, rec)
        db = lambda pair: -10 * np.log10(max(pair[1], 1e-12) / max(pair[0], 1e-12))
        print(
            f"[{idx}/{len(units)}] {name} used={sr_log['used']}({len(sr_log['accepted_keyframes'])}/{sr_log['total_keyframes']}) "
            f"near: nq={db(arm_scores['no_query']['near']['full']):.2f} flat={db(arm_scores['flat']['near']['full']):.2f} "
            f"net70={db(arm_scores['net70']['near']['full']):.2f} sr={db(arm_scores['static_refine']['near']['full']):.2f} | "
            f"far_rec: nq={db(arm_scores['no_query']['far']['recoverable']):.2f} net70={db(arm_scores['net70']['far']['recoverable']):.2f} "
            f"sr={db(arm_scores['static_refine']['far']['recoverable']):.2f} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
