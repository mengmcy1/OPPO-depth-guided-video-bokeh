"""P1 + P2 continuous 25-frame verification on real light-field clips (Stanford Light Field).

Evaluates every continuous frame j=0..24 (not every 3rd frame) on all 13 subjects (9 scenes):
  - Optical quality against real large-aperture photographs (both per-frame mean PSNR and per-subject pooled-SSE PSNR)
  - P1 variable choice on real photos: depth-only ("front","back") vs 4-variable joint ("front","back","alpha","colour")
  - P2 gate switching & temporal stability:
      * net70          : official default baseline
      * pf_d_both      : per-frame depth-only, doubt<=0.2 & held<=0.95 (reproduces switching)
      * pf_d_doubt     : per-frame depth-only, doubt<=0.2 only
      * carry_d_doubt  : clip-level keyframe (stride=4) + bidirectional flow carry (depth-only, doubt<=0.2)
      * carry_d_both   : clip-level keyframe (stride=4) + bidirectional flow carry (depth-only, doubt<=0.2 & held<=0.95)
      * pf_4_both      : per-frame 4-var joint, doubt<=0.2 & held<=0.95
      * carry_4_doubt  : clip-level keyframe (stride=4) + bidirectional flow carry (4-var joint, doubt<=0.2)
  - Inter-frame warped temporal flicker (fg / rim / bg, plus switch-transition vs steady-transition jump)
  - Focus-depth stability (std & max adjacent-frame jump in blur pixels)
  - Optional --auto-masks mode: uses fully automatic SAM2 linked masks (zero clicks / zero annotation assistance)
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
from src.ff_background_store import agreement, pixels
from src.ff_focus import Focus
from src.ff_joint_motion import lens_frames, refine_clip
from src.ff_optical_gs import display
from src.ff_parallax import carry as carry_depth
from src.ff_parallax import fit, rectify
from src.ff_quadrature import pupil
from src.ff_query_flow import raw_flow
from src.ff_query_inference import RADIUS as UNIT_RADIUS
from src.ff_relief_shape import render
from src.ff_shutter import feasible
from src.ff_video_io import dump

from .current_video import built
from .real_aperture import FOCUS, MIDDLE, WALK, Clip, cuda, tally

PARTS_D = ("front", "back")
PARTS_4 = ("front", "back", "alpha", "colour")
KEYFRAMES = (0, 4, 8, 12, 16, 20, 24)


def batch_pairs(clip, j):
    """Batched RAFT flows from frame j to all other frames (mathematically identical to per-pair calls, ~4x faster)."""
    others = [i for i in range(len(WALK)) if i != j]
    flows = raw_flow(*clip.raft, clip.rgb[j], clip.rgb[others], pairs=8)
    here = cuda(clip.rgb[j])
    out_f, out_w = {}, {}
    for i, (fwd, bwd) in zip(others, flows):
        fd, bd = fwd.double(), bwd.double()
        out_f[i] = fd
        out_w[i] = agreement(here, cuda(clip.rgb[i]), fd, bd, clip.uv)
    return out_f, out_w


def warp_field(field, flow):
    h, w = field.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=flow.device), torch.arange(w, device=flow.device), indexing="ij")
    grid = (torch.stack([x, y], -1) + flow + 0.5) * flow.new_tensor([2 / w, 2 / h]) - 1
    return F.grid_sample(field, grid[None].to(field), align_corners=False, padding_mode="border")


def carry_depth_blend(scene, changes_and_flows):
    """Blend 1 or 2 warped depth changes from accepted keyframes cleanly without switching jumps."""
    moved = sum(w * warp_field(ch, fl) for w, ch, fl in changes_and_flows)
    front = scene.d[:, :1] + moved[:, :1]
    back = torch.minimum(scene.d[:, 1:] + moved[:, 1:], torch.maximum(front - 0.02, scene.d[:, 1:]))
    return replace(scene, d=torch.cat([front, back], 1))


def carry_joint4_blend(scene, deltas_and_flows):
    """Blend 1 or 2 warped 4-variable deltas (d, alpha_delta, bg_delta) keeping closed aperture exact via feasible()."""
    raw = (scene.fg + (1 - scene.alpha) * scene.bg).detach()
    d_mv = sum(w * warp_field(delta["d"], fl) for w, delta, fl in deltas_and_flows)
    a_mv = sum(w * warp_field(delta["a"], fl) for w, delta, fl in deltas_and_flows)
    c_mv = sum(w * warp_field(delta["c"], fl) for w, delta, fl in deltas_and_flows)
    alpha = (scene.alpha + a_mv).clamp(0, 1)
    bg, fg = feasible(raw, (scene.bg + c_mv).clamp(0, 1), alpha)
    front = scene.d[:, :1] + d_mv[:, :1]
    back = torch.minimum(scene.d[:, 1:] + d_mv[:, 1:], torch.maximum(front - 0.02, scene.d[:, 1:]))
    return replace(scene, fg=fg, bg=bg, alpha=alpha, d=torch.cat([front, back], 1))


def focus_readout(scene, distance):
    """Legacy 90%-quantile unsmoothed proxy (kept only for apples-to-apples comparison with official Focus)."""
    inside = distance > 4
    vals = scene.d[0, 0][inside] if inside.sum() > 20 else scene.d[0, 0][distance > 0]
    return float(torch.quantile(vals.float(), 0.9)) if vals.numel() > 0 else 1.0


def official_focus_track(scenes_map, dists, clip, point=None):
    """Exact official Focus() track: 85% quantile (or tracked click) + Gaussian temporal smoothing (spread=2.0)."""
    f = Focus(point)
    n = len(scenes_map)
    for j in range(n):
        fl = raw_flow(*clip.raft, clip.rgb[j], clip.rgb[j - 1 : j], pairs=1)[0] if (point is not None and j > 0) else None
        f.observe(scenes_map[j], dists[j][None, None], fl)
    raw = [float(x) for x in f.found]
    smoothed = [float(f.at(j)) for j in range(n)]
    return raw, smoothed


def run_official_protocol(args, name, case):
    """Unified P2 evaluation: directly calls official `refine_clip()` and official `Focus()` on 25 continuous frames,
    comparing reference-aperture selection (`span=UNIT_RADIUS=6.4`) vs scene-aperture selection (`span=clip.span`)
    across both 1x (6.4 px) and clip.span (or 2x=12.8 px) rendered apertures."""
    t0 = time.perf_counter()
    clip = Clip(argparse.Namespace(out=args.before, data=args.data), name, case)
    q = np.load(args.depth / f"{name}-dpL.npy")
    disk32 = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    with torch.no_grad():
        copy = lambda s: replace(s, blocker=None, **{k: getattr(s, k).detach().clone().float() for k in ("fg", "bg", "alpha", "d", "gs")})
        scenes_list = [copy(scene) for _, _, scene, _ in built(args, clip.rgb, q, clip.masks, False)]
        dists = {j: torch.as_tensor(signed_distance(cv2.resize(clip.masks[j].astype("u1"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0), device="cuda").float() for j in range(len(WALK))}
        motion = clip.measure(scenes_list[MIDDLE], dists[MIDDLE])
        adj_flow = {}
        for j in range(1, len(WALK)):
            fwd, bwd = raw_flow(*clip.raft, clip.rgb[j], clip.rgb[j - 1 : j], pairs=1)[0]
            adj_flow[j] = (fwd.float(), agreement(cuda(clip.rgb[j]), cuda(clip.rgb[j - 1]), fwd.double(), bwd.double(), clip.uv).float())

    # Run official refine_clip with fixed reference aperture (UNIT_RADIUS=6.4) AND with clip.span
    ref_list, ref_log = refine_clip(scenes_list, clip.rgb, clip.masks, float(UNIT_RADIUS), clip.raft)
    if abs(clip.span - float(UNIT_RADIUS)) > 0.1:
        span_list, span_log = refine_clip(scenes_list, clip.rgb, clip.masks, float(clip.span), clip.raft)
    else:
        span_list, span_log = ref_list, ref_log

    arms = {
        "net70": {j: scenes_list[j] for j in range(len(WALK))},
        "official_ref64": {j: ref_list[j] for j in range(len(WALK))},
        "official_clipspan": {j: span_list[j] for j in range(len(WALK))},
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
            "proxy90_max_jump_frame": int(np.argmax(np.abs(np.diff(proxy90))) + 1),
            "official85_raw_max_jump_px": round(float(np.abs(np.diff(off_raw_px)).max()), 4),
            "official85_smooth_std_px": round(float(off_sm_px.std()), 4),
            "official85_smooth_max_jump_px": round(float(np.abs(np.diff(off_sm_px)).max()), 4),
            "official85_smooth_series": [round(float(x), 4) for x in off_sm],
            "proxy90_series": [round(float(x / clip.span), 4) for x in proxy90],
        }

    # Evaluate optical PSNR at real clip.span (near & far) + warped rim flicker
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
    db = lambda v: -10.0 * np.log10(v[1] / v[0])
    out = dict(
        clip=name, scene=case["scene"], span=clip.span, elapsed_s=round(time.perf_counter() - t0, 1),
        ref64_log=ref_log, clipspan_log=span_log, focus_stats=focus_stats,
        flicker={a: {s: {k: round(float(np.mean(v)), 3) for k, v in sd.items()} | {"rim_max": round(float(np.max(sd["rim"])), 3)} for s, sd in ad.items()} for a, ad in flk.items()},
        summary_near_pooled={a: round(db(np.sum([r["scores"][a]["near"]["full"] for r in rows], 0)), 3) for a in arms},
        summary_far_pooled={a: round(db(np.sum([r["scores"][a]["far"]["full"] for r in rows], 0)), 3) for a in arms},
        rows=rows,
    )
    dump(args.out / "official" / f"{name}.json", out)
    print(f"OFFICIAL {name:14s} (span={clip.span:4.1f}): near={out['summary_near_pooled']} far={out['summary_far_pooled']} | fMax(90/off85)={focus_stats['official_ref64']['proxy90_max_jump_px']:.3f}/{focus_stats['official_ref64']['official85_smooth_max_jump_px']:.3f} px", flush=True)


def warp_img(prev_img, flow):
    """Warp prev_img (3 x H x W) into current frame using flow (H x W x 2, current -> prev)."""
    h, w = prev_img.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=flow.device), torch.arange(w, device=flow.device), indexing="ij")
    grid = (torch.stack([x, y], -1) + flow.float() + 0.5) * flow.new_tensor([2 / w, 2 / h]) - 1
    return F.grid_sample(prev_img[None], grid[None], align_corners=False, padding_mode="border")[0]


def run_subject(args, name, case):
    t0 = time.perf_counter()
    clip = Clip(argparse.Namespace(out=args.before, data=args.data), name, case)
    if args.auto_masks is not None:
        with np.load(args.auto_masks / name / "controls.npz") as z:
            masks_use = z["masks"]
    else:
        masks_use = clip.masks
    q = np.load(args.depth / f"{name}-dpL.npy")
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")

    with torch.no_grad():
        copy = lambda s: replace(s, blocker=None, **{k: getattr(s, k).detach().clone().float() for k in ("fg", "bg", "alpha", "d", "gs")})
        scenes = {j: copy(scene) for j, _, scene, _ in built(args, clip.rgb, q, masks_use, False)}
        dists = {j: torch.as_tensor(signed_distance(cv2.resize(masks_use[j].astype("u1"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0), device="cuda").float() for j in scenes}
        motion = clip.measure(scenes[MIDDLE], dists[MIDDLE])
    pictures = {i: cuda(v) for i, v in enumerate(clip.rgb)}

    # Step 1: Per-frame solve_path + depth_only & joint4 fits across all 25 continuous frames
    per_frame = {}
    adj_flow = {}  # flow from j -> j-1 and validity weight for flicker measurement
    for j in range(len(WALK)):
        with torch.no_grad():
            f_map, w_map = batch_pairs(clip, j)
            if j > 0:
                adj_flow[j] = (f_map[j - 1].float(), w_map[j - 1].float())
            used, doubt = lens_frames(scenes[j], dists[j], j, pictures, f_map, w_map, clip.span)
        doubt_clean = float(doubt) if doubt is not None and np.isfinite(doubt) else None
        entry = {
            "doubt": doubt_clean,
            "k": len(used),
            "frames": [int(v[0]) for v in used],
            "fixed_d": None,
            "change_d": None,
            "held_d": None,
            "fixed_4": None,
            "delta_4": None,
            "held_4": None,
        }
        if doubt_clean is not None and len(used) >= 4:
            views = [(*rectify(pictures[k], plane), torch.as_tensor(p, device="cuda", dtype=torch.float32)) for k, plane, p in used]
            fd, bd, ad = fit(scenes[j], views, dists[j][None, None], PARTS_D, whole=True)
            entry["fixed_d"] = fd
            entry["change_d"] = (fd.d - scenes[j].d).detach().cpu()
            entry["held_d"] = [float(bd), float(ad)]
            if not args.depth_only_run:
                f4, b4, a4 = fit(scenes[j], views, dists[j][None, None], PARTS_4, whole=True)
                entry["fixed_4"] = f4
                entry["delta_4"] = {
                    "d": (f4.d - scenes[j].d).detach().cpu(),
                    "a": (f4.alpha - scenes[j].alpha).detach().cpu(),
                    "c": (f4.bg - scenes[j].bg).detach().cpu(),
                }
                entry["held_4"] = [float(b4), float(a4)]
        per_frame[j] = entry

    # Helper to build clip-level keyframe carry scenes (0 internal gate switches!)
    def build_carry(use_held, joint4):
        kf_acc = []
        for k in KEYFRAMES:
            e = per_frame[k]
            h = e["held_4"] if joint4 else e["held_d"]
            ok_d = e["doubt"] is not None and e["doubt"] <= 0.2 and h is not None
            ok_h = (not use_held) or (h is not None and h[1] <= 0.95 * h[0])
            if ok_d and ok_h:
                kf_acc.append(k)
        # Clip-level credibility: require >= 2 accepted keyframes (out of 7) to adopt clip-wide carry
        clip_ok = len(kf_acc) >= 2
        if not clip_ok:
            return {j: scenes[j] for j in range(len(WALK))}, {"clip_accepted": False, "accepted_keyframes": kf_acc}
        # Precompute flows from frame j to needed adjacent keyframes
        out_sc = {}
        for j in range(len(WALK)):
            if j in kf_acc:
                out_sc[j] = per_frame[j]["fixed_4"] if joint4 else per_frame[j]["fixed_d"]
                continue
            left = [k for k in kf_acc if k < j]
            right = [k for k in kf_acc if k > j]
            chosen = []
            if left and right:
                kl, kr = left[-1], right[0]
                wl = (kr - j) / float(kr - kl)
                wr = 1.0 - wl
                chosen = [(wl, kl), (wr, kr)]
            elif left:
                chosen = [(1.0, left[-1])]
            else:
                chosen = [(1.0, right[0])]
            with torch.no_grad():
                items = []
                for wt, k in chosen:
                    fl = clip.flow(clip.rgb[j], clip.rgb[k])[0].float()
                    if joint4:
                        dl = {kk: vv.cuda() for kk, vv in per_frame[k]["delta_4"].items()}
                        items.append((wt, dl, fl))
                    else:
                        items.append((wt, per_frame[k]["change_d"].cuda(), fl))
                out_sc[j] = carry_joint4_blend(scenes[j], items) if joint4 else carry_depth_blend(scenes[j], items)
        return out_sc, {"clip_accepted": True, "accepted_keyframes": kf_acc}

    # Assemble all continuous-25-frame arms
    def ok_pf(j, use_held, joint4):
        e = per_frame[j]
        h = e["held_4"] if joint4 else e["held_d"]
        if e["doubt"] is None or e["doubt"] > 0.2 or h is None:
            return False
        return (not use_held) or (h[1] <= 0.95 * h[0])

    arms_scenes = {
        "net70": {j: scenes[j] for j in range(len(WALK))},
        "pf_d_both": {j: (per_frame[j]["fixed_d"] if ok_pf(j, True, False) else scenes[j]) for j in range(len(WALK))},
        "pf_d_doubt": {j: (per_frame[j]["fixed_d"] if ok_pf(j, False, False) else scenes[j]) for j in range(len(WALK))},
    }
    carry_meta = {}
    arms_scenes["carry_d_doubt"], carry_meta["carry_d_doubt"] = build_carry(False, False)
    arms_scenes["carry_d_both"], carry_meta["carry_d_both"] = build_carry(True, False)
    if not args.depth_only_run:
        arms_scenes["pf_4_both"] = {j: (per_frame[j]["fixed_4"] if ok_pf(j, True, True) else scenes[j]) for j in range(len(WALK))}
        arms_scenes["carry_4_doubt"], carry_meta["carry_4_doubt"] = build_carry(False, True)

    # Gate switch bitmasks per arm
    switches = {
        "net70": [0] * len(WALK),
        "pf_d_both": [int(ok_pf(j, True, False)) for j in range(len(WALK))],
        "pf_d_doubt": [int(ok_pf(j, False, False)) for j in range(len(WALK))],
        "carry_d_doubt": [int(carry_meta["carry_d_doubt"]["clip_accepted"])] * len(WALK),
        "carry_d_both": [int(carry_meta["carry_d_both"]["clip_accepted"])] * len(WALK),
    }
    if not args.depth_only_run:
        switches["pf_4_both"] = [int(ok_pf(j, True, True)) for j in range(len(WALK))]
        switches["carry_4_doubt"] = [int(carry_meta["carry_4_doubt"]["clip_accepted"])] * len(WALK)

    # Step 2: Render all 25 frames for every arm, score optical PSNR + warped flicker + focus depth stability
    rows = []
    prev_renders = {a: {} for a in arms_scenes}
    flicker_acc = {a: {s: {"fg": [], "rim": [], "bg": [], "rim_on_switch": [], "rim_no_switch": []} for s in FOCUS} for a in arms_scenes}
    focus_tracks = {a: [] for a in arms_scenes}

    with torch.no_grad():
        for j in range(len(WALK)):
            truth, _ = clip.lens(motion, j)
            row = {
                "frame": j,
                "doubt": per_frame[j]["doubt"],
                "k": per_frame[j]["k"],
                "held_d": per_frame[j]["held_d"],
                "held_4": per_frame[j]["held_4"],
                "scores": {},
            }
            fg_m = (dists[j] > 2).float()
            rim_m = (dists[j].abs() <= 6).float()
            bg_m = (dists[j] < -2).float()
            for a, sc_map in arms_scenes.items():
                sc = sc_map[j]
                focus_tracks[a].append(focus_readout(sc, dists[j]))
                row["scores"][a] = {}
                for shot, fval in FOCUS.items():
                    cmd = torch.tensor([[fval, clip.span]], device="cuda")
                    im = display(render(sc, cmd, disk, fill=True)[0]).reshape(truth[shot].shape).clamp(0, 1)
                    row["scores"][a][shot] = tally(im, truth[shot], dists[j])
                    if j > 0:
                        fl, wt = adj_flow[j]
                        warped = warp_img(prev_renders[a][shot], fl)
                        diff = (im - warped).abs().mean(0) * 255.0
                        for zname, zm in (("fg", fg_m), ("rim", rim_m), ("bg", bg_m)):
                            m = zm * wt
                            val = float((diff * m).sum() / m.sum().clamp_min(1.0))
                            flicker_acc[a][shot][zname].append(val)
                        # Record rim flicker specifically split by whether pf_d_both switched here
                        sw = switches[a][j] != switches[a][j - 1]
                        key = "rim_on_switch" if sw else "rim_no_switch"
                        flicker_acc[a][shot][key].append(flicker_acc[a][shot]["rim"][-1])
                    prev_renders[a][shot] = im
            rows.append(row)

    # Summarize temporal stability & focus stability for this subject
    stability = {}
    for a in arms_scenes:
        ft = np.array(focus_tracks[a], float) * clip.span  # in blur pixels
        sw_bits = switches[a]
        sw_cnt = sum(sw_bits[i] != sw_bits[i - 1] for i in range(1, len(sw_bits)))
        stability[a] = {
            "accepted_frames": sum(sw_bits),
            "switches": sw_cnt,
            "bits": sw_bits,
            "focus_std_px": round(float(ft.std()), 4),
            "focus_max_jump_px": round(float(np.abs(np.diff(ft)).max()), 4),
            "flicker": {
                shot: {
                    "fg_mean": round(float(np.mean(v["fg"])), 4),
                    "rim_mean": round(float(np.mean(v["rim"])), 4),
                    "rim_max": round(float(np.max(v["rim"])), 4),
                    "bg_mean": round(float(np.mean(v["bg"])), 4),
                    "rim_on_switch_mean": round(float(np.mean(v["rim_on_switch"])), 4) if v["rim_on_switch"] else None,
                    "rim_no_switch_mean": round(float(np.mean(v["rim_no_switch"])), 4) if v["rim_no_switch"] else None,
                }
                for shot, v in flicker_acc[a].items()
            },
        }

    elapsed = round(time.perf_counter() - t0, 1)
    dump(
        args.out / "scores" / f"{name}.json",
        dict(
            clip=name,
            scene=case["scene"],
            unseen=case["unseen"],
            span=clip.span,
            auto_masks=args.auto_masks is not None,
            elapsed_s=elapsed,
            carry_meta=carry_meta,
            stability=stability,
            rows=rows,
        ),
    )
    db = lambda v: -10.0 * np.log10(v[1] / v[0])
    msg = {a: round(db(np.sum([r["scores"][a]["near"]["full"] for r in rows], 0)), 2) for a in arms_scenes}
    print(f"{name:14s} ({elapsed:5.1f}s) sw(pf_b/pf_d/carry)={stability['pf_d_both']['switches']}/{stability['pf_d_doubt']['switches']}/{stability['carry_d_doubt']['switches']} near_pooled={msg}", flush=True)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c.add_argument("--cases", type=Path, default=Path("configs/route3-real-aperture.json"))
    c.add_argument("--data", type=Path, default=Path("data/raw/stanford-lightfield-20261225"))
    for k in ("before", "depth", "out"):
        c.add_argument("--" + k, type=Path, required=True)
    c.add_argument("--auto-masks", type=Path, default=None, help="Directory with automatic linked controls.npz per subject")
    c.add_argument("--depth-only-run", action="store_true", help="Skip 4-var arms for faster auto-mask verification")
    c.add_argument("--official-protocol", action="store_true", help="Run unified official refine_clip() + official Focus() + ref64 vs clipspan check")
    c.add_argument("--only", nargs="*", default=None)
    c.add_argument("--start", type=int, default=0)
    c.add_argument("--step", type=int, default=1)
    a = c.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    table = {k: v for k, v in json.loads(a.cases.read_text())["cases"].items() if "excluded" not in v}
    keys = [k for k in table if not a.only or k in a.only][a.start :: a.step]
    for key in keys:
        if a.official_protocol:
            if not (a.out / "official" / f"{key}.json").exists():
                run_official_protocol(a, key, table[key])
        elif not (a.out / "scores" / f"{key}.json").exists():
            run_subject(a, key, table[key])
