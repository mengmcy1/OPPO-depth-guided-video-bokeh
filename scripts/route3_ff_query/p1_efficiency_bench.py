"""Exclusive same-GPU RTX 4090 D optimization timing & peak VRAM benchmark for P1 arms
(B1_single_bw, B2_single_fwd, C_layered_2d_tent, D_ours_gs) under matched boundaries
(512x512, 90 steps, 3 credible DP2 L held-30 scenes, excluding front-end build & disk I/O).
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
from src.ff_disparity import RADIUS as CONTROL_STRENGTH
from src.ff_exposure_query import ExposureQuery
from src.ff_layer_repair import repair_layers
from src.ff_motion_ownership import give_back, neighbours
from src.ff_near import NearLayer
from src.ff_parallax import rectify
from src.ff_query_flow import source_indices, stream_banks
from src.ff_query_inference import RADIUS as UNIT_RADIUS
from src.ff_query_inference import layers, predict, restore
from src.ff_query_observations import sensor_channels
from src.ff_rack_near import use_blocker
from src.ff_relief import MODEST, ReliefNet, Steady, apply as raise_front, predict as predict_relief
from src.ff_shutter import ShutterPlate
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .assets import DEFAULT
from .joint_geom_dpL_held30 import held30_names
from .p1_geom_ablation import (
    clone_layers,
    fit_layered_op,
    fit_single_layer_bw,
    fit_single_layer_fwd,
    solve_f030_camera,
)
from .sealed_prepare_inputs import CENTER

RELIEF_WEIGHTS = Path("models/ours/relief/soft17-20261224/relief.pt")
BENCH_SCENES = ("041", "051", "162")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--inputs-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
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

    names = [n for n in held30_names(args.split) if any(k in n for k in BENCH_SCENES)]
    per_arm = {k: {"times_s": [], "peak_alloc_gib": [], "peak_resv_gib": []} for k in ("B1_single_bw", "B2_single_fwd", "C_layered_2d_tent", "D_ours_gs")}
    cam_times = []

    for idx, name in enumerate(names):
        inp_dir = args.inputs_root / name
        rgb = np.load(inp_dir / "rgb_25.npy")
        q = np.load(inp_dir / "dpL_25.npy")
        masks = np.load(inp_dir / "masks_ctrl.npy")
        with np.load(inp_dir / "profile_ctrl.npz") as pz:
            profile, near_curve = pz["profile"], pz["near"]
        occ, _ = use_blocker(profile, masks, near_curve)
        steady = Steady((raft, raft_trans))
        with torch.no_grad():
            for j, bank, *fields in stream_banks(
                rgb, q.astype(np.float32) / 255.0, masks, raft, raft_trans,
                reuse=True, compact=False, with_flow=True,
            ):
                x = rgb[j]
                guide = profile[j].astype(np.float32) / 255.0
                ref = predict(plate, x[:, :, ::-1].copy(), masks[j], guide, float(near_curve[j]), 0.8 * CONTROL_STRENGTH, blocker=near_net if occ else None)
                sensors = np.concatenate(sensor_channels(x, masks[j], q[j]), axis=2)
                signal = torch.as_tensor(sensors, device="cuda").permute(2, 0, 1)[None]
                base = layers(ref)
                current = query(base, signal, bank)[0]
                field = torch.as_tensor(signed_distance(masks[j]).clip(-120, 120), device="cuda")[None, None].float()
                near_nb = neighbours(rgb, masks, source_indices(j, len(rgb)), fields[0])
                signed = 0.8 * CONTROL_STRENGTH * (torch.as_tensor(guide, device="cuda")[None, None].float() - float(near_curve[j]))
                current = give_back(current, field, bank, *near_nb, signed)[0]
                current = repair_layers(current, field, UNIT_RADIUS, bank)
                shown = torch.as_tensor(x.copy(), device="cuda").permute(2, 0, 1)[None].float() / 255.0
                h_raw, _ = predict_relief(relief, current, shown, signed, field, UNIT_RADIUS, UNIT_RADIUS)
                h_smooth = MODEST * steady(x, h_raw, field)
                if j == CENTER:
                    net70_c = clone_layers(replace(raise_front(current, h_smooth), blocker=None))
                    break

        dist_hw = torch.as_tensor(signed_distance(masks[CENTER]), device="cuda").float()
        dist_4d = dist_hw[None, None]
        torch.cuda.synchronize()
        tc = time.perf_counter()
        used, _, pictures, _, w_map = solve_f030_camera(net70_c, dist_hw, rgb, (raft, raft_trans), UNIT_RADIUS)
        torch.cuda.synchronize()
        cam_times.append(time.perf_counter() - tc)
        views = [(*(v.clone() for v in rectify(pictures[j].clone(), pl)), torch.as_tensor(p, device="cuda", dtype=torch.float32)) for j, pl, _, p in used]

        # Warmup on first scene for CUDA kernels
        if idx == 0:
            fit_single_layer_bw(net70_c, used, pictures, w_map, dist_4d, steps=5, seed=0)
            fit_single_layer_fwd(net70_c, views, dist_4d, steps=5, seed=0)
            fit_layered_op(net70_c, views, dist_4d, op="tent", steps=5, seed=0)
            fit_layered_op(net70_c, views, dist_4d, op="gs", steps=5, seed=0)

        for ak, fn in (
            ("B1_single_bw", lambda: fit_single_layer_bw(net70_c, used, pictures, w_map, dist_4d, steps=90, lr=0.02, seed=0)),
            ("B2_single_fwd", lambda: fit_single_layer_fwd(net70_c, views, dist_4d, steps=90, seed=0)),
            ("C_layered_2d_tent", lambda: fit_layered_op(net70_c, views, dist_4d, op="tent", steps=90, seed=0)),
            ("D_ours_gs", lambda: fit_layered_op(net70_c, views, dist_4d, op="gs", steps=90, seed=0)),
        ):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            alloc = torch.cuda.max_memory_allocated() / (1024**3)
            resv = torch.cuda.max_memory_reserved() / (1024**3)
            per_arm[ak]["times_s"].append(round(dt, 4))
            per_arm[ak]["peak_alloc_gib"].append(round(alloc, 3))
            per_arm[ak]["peak_resv_gib"].append(round(resv, 3))

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "resolution": "512x512",
        "steps": 90,
        "scenes": names,
        "camera_solve_mean_s": round(float(np.mean(cam_times)), 3),
        "arms": {
            ak: {
                "opt_time_mean_s": round(float(np.mean(v["times_s"])), 3),
                "peak_alloc_mean_gib": round(float(np.mean(v["peak_alloc_gib"])), 3),
                "peak_resv_mean_gib": round(float(np.mean(v["peak_resv_gib"])), 3),
                **v,
            }
            for ak, v in per_arm.items()
        },
    }
    dump(args.out, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
