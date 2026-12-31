"""P1 2x2 cross-ablation on real Stanford Light Field (13 subjects / 9 scenes, official DP2 L depth):
  A_flatCam_flatOpt   : flat depth for camera solve + flat depth as optimization init
  B_flatCam_net70Opt  : flat depth for camera solve + net70 depth as optimization init (NEW)
  C_net70Cam_flatOpt  : net70 depth for camera solve + flat depth as optimization init
  D_net70Cam_net70Opt : net70 depth for camera solve + net70 depth as optimization init

Strictly read-only with respect to frozen src/ code (eeced1e) and does not touch the sealed test set.
Under the same camera solve, both optimization initializations share the EXACT same reference frames,
order, homographies (plane), pupil positions (p), random seed, 90 steps (15/30/45/60/90), and renderer.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.ff_alpha import distance as signed_distance
from src.ff_joint_motion import lens_frames
from src.ff_optical_gs import display
from src.ff_parallax import RATE, SPREAD, STEEP, left_out, mismatch, rectify, verdict
from src.ff_quadrature import pupil
from src.ff_query_inference import motion_scenes
from src.ff_rack_near import use_blocker
from src.ff_relief_shape import render
from src.ff_video_io import dump
from src.ff_video_priors import lens_profile

from .assets import DEFAULT, MODELS
from .real_aperture import FOCUS, MIDDLE, WALK, Clip, cuda, tally

RELIEF = MODELS / "ours/relief/soft17-20261224/relief.pt"
PARTS_DEPTH = ("front", "back")
CHECKPOINTS = (15, 30, 45, 60, 90)


def clone_layers(sc):
    return replace(sc, blocker=None, **{k: getattr(sc, k).detach().clone().float() for k in ("fg", "bg", "alpha", "d", "gs")})


def build_clip_flat_and_net70(rgb, q, masks):
    from src import ff_relief

    profile, near, _ = lens_profile(q, masks)
    near_w = DEFAULT / "near.pt" if use_blocker(profile, masks, near)[0] else None
    raise_front, pre_list = ff_relief.apply, []

    def tap(scene, *rest):
        pre_list.append(scene)
        return raise_front(scene, *rest)

    ff_relief.apply = tap
    flat_map, net_map = {}, {}
    try:
        for j, sc in motion_scenes(
            rgb, q, masks, profile, near,
            motion_weights=DEFAULT / "motion.pt",
            plate_weights=DEFAULT / "plate.pt",
            near_weights=near_w,
            raft_checkpoint=None, reuse=True, refine=True,
            relief_weights=RELIEF, relief_source="net", relief_amount=0.7,
        ):
            flat_map[j] = clone_layers(pre_list[-1])
            net_map[j] = clone_layers(sc)
    finally:
        ff_relief.apply = raise_front
    return {j: (flat_map[j], net_map[j]) for j in sorted(net_map)}


def fit_depth_trace(scene, views, distance, *, steps=90, prior=0.01, noise=0.012, seed=0, checkpoints=CHECKPOINTS):
    torch.manual_seed(seed)
    h, w = scene.alpha.shape[-2:]
    near = torch.ones_like(distance)
    region = torch.ones((h, w), device=scene.alpha.device, dtype=torch.float32)
    deep = torch.ones_like(scene.alpha)
    area = (near > 0).float().mean()
    v = {
        k: torch.zeros(1, 1, h // STEEP[k][1], w // STEEP[k][1], device=scene.alpha.device, requires_grad=True)
        for k in PARTS_DEPTH
    }
    opt = torch.optim.Adam([dict(params=[v[k]], lr=RATE[k]) for k in PARTS_DEPTH], betas=(0.9, 0.99))

    def build():
        get = lambda k: F.interpolate(v[k], (h, w), mode="bilinear", align_corners=False)
        front = scene.d[:, :1] + near * get("front")
        back = torch.minimum(scene.d[:, 1:] + near * deep * get("back"), torch.maximum(front - 0.02, scene.d[:, 1:]))
        return replace(scene, d=torch.cat([front, back], 1))

    def cost():
        total = 0.0
        for k in PARTS_DEPTH:
            q, n = STEEP[k]
            total = total + v[k].square().mean() / SPREAD[k] ** 2 + (
                v[k].diff(dim=-1).square().mean() + v[k].diff(dim=-2).square().mean()
            ) / (q * n) ** 2
        return total / area

    train = [u for i, u in enumerate(views) if i % 4 != 1]
    before = left_out(scene, views, distance, whole=True)
    snaps, times = {}, {}
    t0 = time.monotonic()
    for st in range(1, steps + 1):
        layers = build()
        chosen = torch.randperm(len(train))[:3]
        loss = sum(mismatch(layers, train[i], region, noise) for i in chosen) / len(chosen) + prior * cost()
        opt.zero_grad()
        loss.backward()
        opt.step()
        for g in opt.param_groups:
            g["lr"] *= 0.985
        if st in checkpoints:
            with torch.no_grad():
                snaps[st] = clone_layers(build())
                times[st] = time.monotonic() - t0
    final = snaps[steps]
    b_v, a_v = verdict(before, left_out(final, views, distance, whole=True))
    return snaps, times, float(b_v), float(a_v)


@torch.no_grad()
def score_lf_frame(scene, span, disk, truth, dist_hw):
    out = {}
    for shot, f in FOCUS.items():
        cmd = torch.tensor([[f, span]], device="cuda")
        im = display(render(scene, cmd, disk, fill=True)[0]).clamp(0, 1).reshape(truth[shot].shape)
        out[shot] = tally(im, truth[shot], dist_hw)
    return out


def run_subject(args, name, case):
    t0_sub = time.monotonic()
    clip = Clip(argparse.Namespace(out=args.before, data=args.data), name, case)
    q = np.load(args.depth / f"{name}-dpL.npy")
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")

    with torch.no_grad():
        scenes = build_clip_flat_and_net70(clip.rgb, q, clip.masks)
        far = {
            j: torch.as_tensor(
                signed_distance(cv2.resize(clip.masks[j].astype("u1"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0),
                device="cuda",
            ).float()
            for j in scenes
        }
        motion = clip.measure(scenes[MIDDLE][0], far[MIDDLE])

    pictures = {i: cuda(v) for i, v in enumerate(clip.rgb)}
    rows = []
    for j in range(0, len(WALK), args.every):
        sc_flat, sc_net70 = scenes[j]
        dist_hw = far[j]
        dist_4d = dist_hw[None, None]
        with torch.no_grad():
            pairs = {i: clip.flow(clip.rgb[j], clip.rgb[i]) for i in range(len(WALK)) if i != j}
            f_map = {i: v[0] for i, v in pairs.items()}
            w_map = {i: v[1] for i, v in pairs.items()}
            truth, _ = clip.lens(motion, j)

        base_scores = {
            "flat": score_lf_frame(sc_flat, clip.span, disk, truth, dist_hw),
            "net70": score_lf_frame(sc_net70, clip.span, disk, truth, dist_hw),
        }

        def make_views(used):
            return [
                (*rectify(pictures[k], plane), torch.as_tensor(p, device="cuda", dtype=torch.float32))
                for k, plane, p in used
            ]

        cams, cam_views = {}, {}
        for cam_key, cam_sc in (("flat_cam", sc_flat), ("net70_cam", sc_net70)):
            tc = time.monotonic()
            used, doubt = lens_frames(cam_sc, dist_hw, j, pictures, f_map, w_map, clip.span)
            t_cam = time.monotonic() - tc
            d_val = float(doubt) if doubt is not None and np.isfinite(doubt) else None
            ok_geo = (d_val is not None) and (d_val <= 0.2) and (len(used) >= 4)
            cams[cam_key] = {
                "k_ap": len(used),
                "frames": [int(v[0]) for v in used],
                "doubt": d_val,
                "ok_geo": bool(ok_geo),
                "cam_time_s": round(t_cam, 3),
            }
            cam_views[cam_key] = make_views(used) if len(used) >= 4 else None

        f_fr, n_fr = cams["flat_cam"]["frames"], cams["net70_cam"]["frames"]
        cam_compare = {
            "same_frame_set": set(f_fr) == set(n_fr) and len(f_fr) > 0,
            "same_frame_order": f_fr == n_fr and len(f_fr) > 0,
            "n_common_selected": len(set(f_fr) & set(n_fr)),
        }

        arms = {}
        for arm_name, cam_key, opt_sc in (
            ("A_flatCam_flatOpt", "flat_cam", sc_flat),
            ("B_flatCam_net70Opt", "flat_cam", sc_net70),
            ("C_net70Cam_flatOpt", "net70_cam", sc_flat),
            ("D_net70Cam_net70Opt", "net70_cam", sc_net70),
        ):
            views = cam_views[cam_key]
            if views is None:
                arms[arm_name] = {"ran": False, "held": None, "opt_time_s": None, "scores_steps": {}, "scores_final": None}
                continue
            snaps, times, b_v, a_v = fit_depth_trace(
                opt_sc, views, dist_4d, steps=args.steps, seed=args.seed, checkpoints=CHECKPOINTS
            )
            st_scores = {str(st): score_lf_frame(sc_st, clip.span, disk, truth, dist_hw) for st, sc_st in snaps.items()}
            arms[arm_name] = {
                "ran": True,
                "held": [b_v, a_v],
                "opt_time_s": {str(st): round(times[st], 3) for st in CHECKPOINTS if st in times},
                "scores_steps": st_scores,
                "scores_final": st_scores[str(args.steps)],
            }

        rows.append(dict(frame=j, base=base_scores, cams=cams, cam_compare=cam_compare, arms=arms))

    out_path = args.out / "lf_2x2" / f"{name}.json"
    dump(out_path, dict(clip=name, scene=case["scene"], span=clip.span, disparity_source="DP2_L", unseen=case["unseen"], rows=rows))
    db = lambda v: -10.0 * np.log10(max(v[1], 1e-12) / max(v[0], 1e-12))
    def mean_u(arm_k, cam_k):
        return round(float(np.mean([
            db((r["arms"][arm_k]["scores_final"] if (r["cams"][cam_k]["ok_geo"] and r["arms"][arm_k]["ran"]) else r["base"]["net70"])["near"]["full"])
            for r in rows
        ])), 2)
    print(
        f"[LF-2x2] {name:14s} acc(F/N)={sum(r['cams']['flat_cam']['ok_geo'] for r in rows)}/{sum(r['cams']['net70_cam']['ok_geo'] for r in rows)} "
        f"A={mean_u('A_flatCam_flatOpt','flat_cam'):.2f} B={mean_u('B_flatCam_net70Opt','flat_cam'):.2f} "
        f"C={mean_u('C_net70Cam_flatOpt','net70_cam'):.2f} D={mean_u('D_net70Cam_net70Opt','net70_cam'):.2f} "
        f"t={time.monotonic()-t0_sub:.1f}s",
        flush=True,
    )


def main():
    c = argparse.ArgumentParser()
    c.add_argument("--cases", type=Path, default=Path("configs/route3-real-aperture.json"))
    c.add_argument("--data", type=Path, default=Path("data/raw/stanford-lightfield-20261225"))
    c.add_argument("--before", type=Path, required=True)
    c.add_argument("--depth", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--every", type=int, default=3)
    c.add_argument("--steps", type=int, default=90)
    c.add_argument("--seed", type=int, default=0)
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
