"""P2 Real Light Field 25-frame clip-level carry & temporal stability verification (13 subjects / 9 scenes, DP2 L):
Compares under the EXACT official frozen refine_clip protocol (stride=4, doubt<=0.2, >=2 credible keyframes,
bidirectional optical-flow carry, unified reference aperture UNIT_RADIUS=6.4px):
  - net70   : official frozen default (no static refine)
  - D_carry : net70 camera solve + net70 opt init + carry (exact frozen --static-refine)
  - B_carry : flat camera solve  + net70 opt init + carry (candidate from P1 2x2)

Measures 25-frame optical PSNR (near/far full & edge), flow-aligned temporal flicker (fg/rim/bg),
and official Focus() 85%-quantile smoothed focus stability across all 13 subjects.
Strictly read-only with respect to frozen src/ code (eeced1e).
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
from src.ff_joint_motion import _warp_depth_change, lens_frames
from src.ff_optical_gs import display
from src.ff_parallax import fit, rectify
from src.ff_quadrature import pupil
from src.ff_query_flow import raw_flow
from src.ff_query_inference import RADIUS as UNIT_RADIUS
from src.ff_relief_shape import render
from src.ff_video_io import dump

from .current_video import built
from .photo_lens_video import focus_readout, official_focus_track, warp_img
from .real_aperture import FOCUS, MIDDLE, WALK, Clip, cuda, tally


def clone_layers(sc):
    return replace(sc, blocker=None, **{k: getattr(sc, k).detach().clone().float() for k in ("fg", "bg", "alpha", "d", "gs")})


def refine_clip_decoupled(cam_scenes, opt_scenes, rgb, masks, span, raft, *, stride=4, trust=0.2, least=4, min_keyframes=2):
    """Exact mirror of src.ff_joint_motion.refine_clip allowing separate camera-init and opt-init scenes."""
    n = len(opt_scenes)
    h, w = opt_scenes[0].d.shape[-2:]
    rgb_work = (
        rgb
        if rgb.shape[1] == h and rgb.shape[2] == w
        else np.stack([cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) for im in rgb])
    )
    keyframes = sorted(set(range(0, n, stride)) | {n - 1})
    cuda_im = lambda v: torch.as_tensor(v.copy(), device="cuda").permute(2, 0, 1).float() / 255
    pictures = {j: cuda_im(rgb_work[j]) for j in range(n)}
    uv = pixels(h, w, "cuda")
    dists = {
        j: torch.as_tensor(
            signed_distance(cv2.resize(masks[j].astype("u1"), (w, h), interpolation=cv2.INTER_NEAREST_EXACT) > 0),
            device="cuda",
        ).float()
        for j in range(n)
    }

    kf_logs, kf_changes, kf_fixed = [], {}, {}
    torch.cuda.empty_cache()
    for k in keyframes:
        others = [i for i in range(n) if i != k]
        with torch.no_grad():
            flows_raw = raw_flow(*raft, rgb_work[k], rgb_work[others], pairs=2)
            f_map, w_map = {}, {}
            for i, (fwd, bwd) in zip(others, flows_raw):
                fd, bd = fwd.double(), bwd.double()
                f_map[i] = fd
                w_map[i] = agreement(pictures[k], pictures[i], fd, bd, uv)
            used, doubt = lens_frames(cam_scenes[k], dists[k], k, pictures, f_map, w_map, span)
            del flows_raw, f_map, w_map
        doubt_val = float(doubt) if doubt is not None and np.isfinite(doubt) else None
        ok_geo = doubt_val is not None and doubt_val <= trust and len(used) >= least
        held_pair = None
        if ok_geo:
            with torch.inference_mode(False), torch.enable_grad():
                views = [
                    (*(v.clone() for v in rectify(pictures[i].clone(), plane)), torch.as_tensor(p, device="cuda", dtype=torch.float32))
                    for i, plane, p in used
                ]
                sc_det = clone_layers(opt_scenes[k])
                d_k = dists[k].clone()[None, None]
                fixed, before, after = fit(sc_det, views, d_k, ("front", "back"), whole=True)
            held_pair = [round(float(before), 5), round(float(after), 5)]
            kf_fixed[k] = replace(opt_scenes[k], d=fixed.d.detach().to(opt_scenes[k].d))
            kf_changes[k] = (fixed.d - sc_det.d).detach().cpu()
            del views, sc_det, d_k, fixed
            torch.cuda.empty_cache()
        kf_logs.append(
            dict(
                frame=int(k),
                neighbours=len(used),
                doubt=round(doubt_val, 4) if doubt_val is not None else None,
                held_out=held_pair,
                accepted=bool(ok_geo),
            )
        )

    accepted_kfs = sorted(kf_changes)
    need = min(min_keyframes, len(keyframes))
    used_clip = len(accepted_kfs) >= need
    summary = dict(
        used=bool(used_clip),
        stride=int(stride),
        trust=float(trust),
        span=float(span),
        accepted_keyframes=accepted_kfs,
        total_keyframes=len(keyframes),
        keyframes=kf_logs,
    )
    if not used_clip:
        return opt_scenes, summary

    out = []
    with torch.no_grad():
        for j in range(n):
            if j in kf_fixed:
                out.append(kf_fixed[j])
                continue
            left = [k for k in accepted_kfs if k < j]
            right = [k for k in accepted_kfs if k > j]
            if left and right:
                kl, kr = left[-1], right[0]
                wl = (kr - j) / float(kr - kl)
                chosen = [(wl, kl), (1.0 - wl, kr)]
            elif left:
                chosen = [(1.0, left[-1])]
            else:
                chosen = [(1.0, right[0])]
            targets = [k for _, k in chosen]
            flows_to = raw_flow(*raft, rgb_work[j], rgb_work[targets], pairs=len(targets))
            moved = sum(
                wt * _warp_depth_change(kf_changes[k].cuda(), fl[0].float())
                for (wt, k), fl in zip(chosen, flows_to)
            )
            front = opt_scenes[j].d[:, :1] + moved[:, :1].to(opt_scenes[j].d)
            back = torch.minimum(
                opt_scenes[j].d[:, 1:] + moved[:, 1:].to(opt_scenes[j].d),
                torch.maximum(front - 0.02, opt_scenes[j].d[:, 1:]),
            )
            out.append(replace(opt_scenes[j], d=torch.cat([front, back], 1)))
    return out, summary


def run_subject(args, name, case):
    t0 = time.perf_counter()
    clip = Clip(argparse.Namespace(out=args.before, data=args.data), name, case)
    q = np.load(args.depth / f"{name}-dpL.npy")
    disk32 = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")

    with torch.no_grad():
        flat_list, net_list = [], []
        for _, fl_sc, nt_sc, _ in built(args, clip.rgb, q, clip.masks, False):
            flat_list.append(clone_layers(fl_sc))
            net_list.append(clone_layers(nt_sc))
        dists = {
            j: torch.as_tensor(
                signed_distance(cv2.resize(clip.masks[j].astype("u1"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0),
                device="cuda",
            ).float()
            for j in range(len(WALK))
        }
        motion = clip.measure(flat_list[MIDDLE], dists[MIDDLE])
        adj_flow = {}
        for j in range(1, len(WALK)):
            fwd, bwd = raw_flow(*clip.raft, clip.rgb[j], clip.rgb[j - 1 : j], pairs=1)[0]
            adj_flow[j] = (fwd.float(), agreement(cuda(clip.rgb[j]), cuda(clip.rgb[j - 1]), fwd.double(), bwd.double(), clip.uv).float())

    d_list, d_log = refine_clip_decoupled(net_list, net_list, clip.rgb, clip.masks, float(UNIT_RADIUS), clip.raft)
    b_list, b_log = refine_clip_decoupled(flat_list, net_list, clip.rgb, clip.masks, float(UNIT_RADIUS), clip.raft)

    arms = {
        "net70": {j: net_list[j] for j in range(len(WALK))},
        "D_carry": {j: d_list[j] for j in range(len(WALK))},
        "B_carry": {j: b_list[j] for j in range(len(WALK))},
    }
    focus_stats = {}
    for a, sc_map in arms.items():
        proxy90 = np.array([focus_readout(sc_map[j], dists[j]) for j in range(len(WALK))]) * clip.span
        off_raw, off_sm = official_focus_track(sc_map, dists, clip, None)
        off_raw_px = np.array(off_raw) * clip.span
        off_sm_px = np.array(off_sm) * clip.span
        focus_stats[a] = {
            "proxy90_std_px": round(float(proxy90.std()), 4),
            "proxy90_max_jump_px": round(float(np.abs(np.diff(proxy90)).max()), 4),
            "official85_raw_max_jump_px": round(float(np.abs(np.diff(off_raw_px)).max()), 4),
            "official85_smooth_std_px": round(float(off_sm_px.std()), 4),
            "official85_smooth_max_jump_px": round(float(np.abs(np.diff(off_sm_px)).max()), 4),
        }

    rows = []
    prev = {a: {} for a in arms}
    flk = {a: {s: {"fg": [], "rim": [], "bg": []} for s in FOCUS} for a in arms}
    with torch.no_grad():
        for j in range(len(WALK)):
            truth, _ = clip.lens(motion, j)
            row = {"frame": j, "scores": {}}
            fg_m, rim_m, bg_m = (dists[j] > 2).float(), (dists[j].abs() <= 6).float(), (dists[j] < -2).float()
            for a, sc_map in arms.items():
                row["scores"][a] = {}
                for shot, fval in FOCUS.items():
                    im = display(render(sc_map[j], torch.tensor([[fval, clip.span]], device="cuda"), disk32, fill=True)[0]).reshape(truth[shot].shape).clamp(0, 1)
                    row["scores"][a][shot] = tally(im, truth[shot], dists[j])
                    if j > 0:
                        fl, wt = adj_flow[j]
                        diff = (im - warp_img(prev[a][shot], fl)).abs().mean(0) * 255.0
                        for zn, zm in (("fg", fg_m), ("rim", rim_m), ("bg", bg_m)):
                            m = zm * wt
                            flk[a][shot][zn].append(float((diff * m).sum() / m.sum().clamp_min(1.0)))
                    prev[a][shot] = im
            rows.append(row)

    db = lambda v: -10.0 * np.log10(max(v[1], 1e-12) / max(v[0], 1e-12))
    out = dict(
        clip=name, scene=case["scene"], span=clip.span, disparity_source="DP2_L",
        elapsed_s=round(time.perf_counter() - t0, 1),
        D_log=d_log, B_log=b_log, focus_stats=focus_stats,
        flicker={a: {s: {k: round(float(np.mean(v)), 3) for k, v in sd.items()} | {"rim_max": round(float(np.max(sd["rim"])), 3)} for s, sd in ad.items()} for a, ad in flk.items()},
        summary_near_pooled={a: round(db(np.sum([r["scores"][a]["near"]["full"] for r in rows], 0)), 3) for a in arms},
        summary_far_pooled={a: round(db(np.sum([r["scores"][a]["far"]["full"] for r in rows], 0)), 3) for a in arms},
        rows=rows,
    )
    dump(args.out / "lf_carry25" / f"{name}.json", out)
    print(
        f"[LF-25f] {name:14s} kfs(B/D)={len(b_log['accepted_keyframes'])}/{len(d_log['accepted_keyframes'])} "
        f"near={out['summary_near_pooled']} rim_flk(N/D/B)={out['flicker']['net70']['near']['rim']:.2f}/{out['flicker']['D_carry']['near']['rim']:.2f}/{out['flicker']['B_carry']['near']['rim']:.2f} "
        f"f_jmp(N/D/B)={focus_stats['net70']['official85_smooth_max_jump_px']:.2f}/{focus_stats['D_carry']['official85_smooth_max_jump_px']:.2f}/{focus_stats['B_carry']['official85_smooth_max_jump_px']:.2f} "
        f"({out['elapsed_s']}s)",
        flush=True,
    )


def main():
    c = argparse.ArgumentParser()
    c.add_argument("--cases", type=Path, default=Path("configs/route3-real-aperture.json"))
    c.add_argument("--data", type=Path, default=Path("data/raw/stanford-lightfield-20261225"))
    c.add_argument("--before", type=Path, required=True)
    c.add_argument("--depth", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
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
