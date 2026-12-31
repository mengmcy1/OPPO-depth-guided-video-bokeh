"""P1: Mechanism comparison of multi-view geometric refinement on Real Stanford Light Field
(13 subjects / 9 scenes, official DP2 L depth, sampled every 3 frames = 117 frames).

Compares identical 5 arms as p1_geom_ablation.py under IDENTICAL net70 initial scene, camera solve,
reference frames & order, robust loss, prior/smoothness regularization, 90 steps, and seed=0:
  A_net70           : unrefined official net70
  B1_single_bw      : Standard single-layer photometric refinement (exact projective H_k x + d e_k)
  B2_single_fwd     : Single-layer forward splatting refinement (rectified views & p_k, no hidden layer)
  C_layered_2d_tent : Two-layer refinement with differentiable 2D bilinear forward splatting ('tent')
  D_ours_gs         : Exact frozen official aperture-observation 3DGS refinement

Evaluates every arm's geometry with BOTH GS and 2D-tent final renderers, plus held-out view prediction error
and exact projective vs paraxial pixel discrepancy. Saves visual comparison PNGs on middle frame (j=12).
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
from src.ff_joint_motion import disagreement, solve_path
from src.ff_optical_gs import display
from src.ff_parallax import left_out, offset, rectify
from src.ff_quadrature import pupil
from src.ff_relief_shape import render as render_relief
from src.ff_video_io import dump

from .current_video import built
from .p1_geom_ablation import (
    clone_layers,
    fit_layered_op,
    fit_single_layer_bw,
    fit_single_layer_fwd,
    paraxial_discrepancy,
)
from .real_aperture import FOCUS, MIDDLE, WALK, Clip, cuda, tally


def solve_lf_camera(net_scene, dist_hw, frame_idx, pictures, f_map, w_map, span):
    d = torch.where(net_scene.alpha > 0.5, net_scene.d[:, :1], net_scene.d[:, 1:])[0, 0]
    others = {j: v for j, v in pictures.items() if j != frame_idx}
    with torch.no_grad():
        path = solve_path(d, f_map, w_map, dist_hw, centre_frame=frame_idx, picture=pictures[frame_idx], pictures=others)
    if path is None:
        return [], None
    centre = (dist_hw.abs() < 4).nonzero().double().mean(0).cpu().numpy()[::-1]
    plane_np, dir_np = path.plane.cpu().numpy(), path.direction.cpu().numpy()
    found = []
    for i, j in enumerate(path.frames):
        p = offset(plane_np[i], dir_np[i], centre)
        nrm = float(np.linalg.norm(p))
        if 0.15 * span < nrm < 1.2 * span:
            found.append((int(j), plane_np[i], dir_np[i], p))
    found.sort(key=lambda v: float(np.linalg.norm(v[3])))
    if len(found) > 10:
        idx = np.linspace(0, len(found) - 1, 10).round().astype(int)
        found = [found[i] for i in idx]
    doubt = disagreement(path, [v[0] for v in found], lambda a, b: offset(a, b, centre)) if found else None
    doubt_val = float(doubt) if doubt is not None and np.isfinite(doubt) else None
    return found, doubt_val


@torch.inference_mode()
def score_lf_ops(scene, span, disk, truth, dist_hw):
    out = {}
    for op in ("gs", "tent"):
        out[op] = {}
        for shot, fval in FOCUS.items():
            cmd = torch.tensor([[fval, span]], device="cuda")
            if op == "gs":
                im = display(render_relief(scene, cmd, disk, fill=True)[0])
            else:
                im = display(render_relief(scene, cmd, disk, tent=True, back="tent", fill=True)[0])
            im = im.clamp(0, 1).reshape(truth[shot].shape)
            out[op][shot] = tally(im, truth[shot], dist_hw)
    return out


def run_subject(args, name, case):
    t0_sub = time.monotonic()
    out_json = args.out_root / "lf" / f"{name}.json"
    if out_json.is_file():
        print(f"[SKIP] {name}", flush=True)
        return
    clip = Clip(argparse.Namespace(out=args.before, data=args.data), name, case)
    q = np.load(args.depth / f"{name}-dpL.npy")
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")

    with torch.no_grad():
        net_map = {}
        flat_mid = None
        for j, fl_sc, nt_sc, _ in built(args, clip.rgb, q, clip.masks, False):
            net_map[j] = clone_layers(nt_sc)
            if j == MIDDLE:
                flat_mid = clone_layers(fl_sc)
        dists = {
            j: torch.as_tensor(
                signed_distance(cv2.resize(clip.masks[j].astype("u1"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0),
                device="cuda",
            ).float()
            for j in net_map
        }
        motion = clip.measure(flat_mid, dists[MIDDLE])

    pictures = {i: cuda(v) for i, v in enumerate(clip.rgb)}
    rows = []
    for j in range(0, len(WALK), args.every):
        sc_net = net_map[j]
        dist_hw = dists[j]
        dist_4d = dist_hw[None, None]
        centre_xy = (dist_hw.abs() < 4).nonzero().double().mean(0).cpu().numpy()[::-1]
        with torch.no_grad():
            pairs = {i: clip.flow(clip.rgb[j], clip.rgb[i]) for i in range(len(WALK)) if i != j}
            f_map = {i: v[0] for i, v in pairs.items()}
            w_map = {i: v[1] for i, v in pairs.items()}
            truth, _ = clip.lens(motion, j)

        used, doubt = solve_lf_camera(sc_net, dist_hw, j, pictures, f_map, w_map, clip.span)
        ok_geo = (doubt is not None) and (doubt <= 0.2) and (len(used) >= 4)
        d_vis = torch.where(sc_net.alpha > 0.5, sc_net.d[:, :1], sc_net.d[:, 1:])[0, 0]
        parax = paraxial_discrepancy(used, d_vis, centre_xy)

        arm_scenes = {"A_net70": sc_net}
        arm_times = {"A_net70": 0.0}
        views = None
        if len(used) >= 4:
            views = [
                (*(v.clone() for v in rectify(pictures[k].clone(), pl)), torch.as_tensor(p, device="cuda", dtype=torch.float32))
                for k, pl, _, p in used
            ]
            arm_scenes["B1_single_bw"], arm_times["B1_single_bw"] = fit_single_layer_bw(
                sc_net, used, pictures, w_map, dist_4d, steps=90, lr=0.02, seed=0
            )
            arm_scenes["B2_single_fwd"], arm_times["B2_single_fwd"] = fit_single_layer_fwd(
                sc_net, views, dist_4d, steps=90, seed=0
            )
            arm_scenes["C_layered_2d_tent"], arm_times["C_layered_2d_tent"] = fit_layered_op(
                sc_net, views, dist_4d, op="tent", steps=90, seed=0
            )
            arm_scenes["D_ours_gs"], arm_times["D_ours_gs"] = fit_layered_op(
                sc_net, views, dist_4d, op="gs", steps=90, seed=0
            )

        arm_eval = {}
        for ak, sc_v in arm_scenes.items():
            ho = left_out(sc_v, views, dist_4d, whole=True) if views is not None else None
            arm_eval[ak] = {
                "opt_time_s": round(float(arm_times[ak]), 3),
                "scores": score_lf_ops(sc_v, clip.span, disk, truth, dist_hw),
                "held_out_view_err": {"rim": round(ho[0], 5), "whole": round(ho[1], 5)} if ho else None,
            }

        if args.save_images and j == MIDDLE and ok_geo:
            img_dir = args.out_root / "lf_images" / name
            img_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(img_dir / "input.png"), clip.rgb[j][:, :, ::-1])
            for shot, fval in FOCUS.items():
                gt_u8 = (truth[shot].clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
                cv2.imwrite(str(img_dir / f"gt_{shot}.png"), gt_u8[:, :, ::-1])
                cmd = torch.tensor([[fval, clip.span]], device="cuda")
                for ak in ("A_net70", "B1_single_bw", "B2_single_fwd", "C_layered_2d_tent", "D_ours_gs"):
                    if ak in arm_scenes:
                        im = display(render_relief(arm_scenes[ak], cmd, disk, fill=True)[0]).clamp(0, 1).reshape(truth[shot].shape)
                        u8 = (im * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
                        cv2.imwrite(str(img_dir / f"{ak}_{shot}.png"), u8[:, :, ::-1])

        rows.append(dict(frame=j, k_ap=len(used), doubt=doubt, ok_geo=bool(ok_geo), paraxial_discrepancy=parax, arms=arm_eval))

    dump(out_json, dict(clip=name, scene=case["scene"], span=clip.span, disparity_source="official_DP2_L", rows=rows))
    db = lambda v: -10.0 * np.log10(max(v[1], 1e-12) / max(v[0], 1e-12))
    acc_r = [r for r in rows if r["ok_geo"]]
    if acc_r:
        nf = {a[:2]: round(float(np.mean([db(r["arms"][a]["scores"]["gs"]["near"]["full"]) for r in acc_r])), 2) for a in ("A_net70", "B1_single_bw", "B2_single_fwd", "C_layered_2d_tent", "D_ours_gs")}
        print(f"[P1-LF] {name:14s} acc={len(acc_r)}/{len(rows)} NF={nf} ({time.monotonic()-t0_sub:.1f}s)", flush=True)
    else:
        print(f"[P1-LF] {name:14s} acc=0/{len(rows)} ({time.monotonic()-t0_sub:.1f}s)", flush=True)


def main():
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("--cases", type=Path, default=Path("configs/route3-real-aperture.json"))
    c.add_argument("--data", type=Path, default=Path("data/raw/stanford-lightfield-20261225"))
    c.add_argument("--before", type=Path, required=True)
    c.add_argument("--depth", type=Path, required=True)
    c.add_argument("--out-root", type=Path, required=True)
    c.add_argument("--every", type=int, default=3)
    c.add_argument("--save-images", action="store_true")
    c.add_argument("--start", type=int, default=0)
    c.add_argument("--step", type=int, default=1)
    args = c.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    table = {k: v for k, v in json.loads(args.cases.read_text())["cases"].items() if "excluded" not in v}
    for name in list(table)[args.start :: args.step]:
        run_subject(args, name, table[name])


if __name__ == "__main__":
    main()
