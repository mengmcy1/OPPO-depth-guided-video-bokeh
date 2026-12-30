"""Track A controlled optical evaluation of Any-to-Bokeh (ATB) on the 30 sealed scenes.

Runs TWO strictly separated ATB input protocols on the same dpL depth, mask, focus & blur gauge:
  1. single : repeated f030 frame (8-frame still, matching archived atb_static.py)
  2. video  : fair continuous-video comparison using the actual 8 surrounding frames f026..f033
              (0-based indices 8..15 of our 25-frame clip: CENTER_OFFSET=4 places f030 at
              0-based index 4, which is 1-based output index KEEP=5 in run_clip) and their real
              dpL depth calibrated in one shared clip gauge.

For both protocols, evaluates fixed nominal strength (gain=1.0) and strength grid
[0.7, 1.0, 1.185, 1.3] so both ATB-fixed and ATB-Oracle (per-scene best strength upper bound)
can be reported cleanly.
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_disparity import RADIUS as CONTROL_STRENGTH
from src.ff_disparity import SLOPE
from src.ff_query_inference import RADIUS as UNIT_RADIUS
from src.ff_video_io import dump

from .sealed_eval_ours import load_gt_srgb, load_zones, score_image
from .sealed_prepare_inputs import CENTER, list_sealed_units

LENGTH = 8
CENTER_OFFSET = 4  # 0-based position of f030 inside the 8-frame window f026..f033
KEEP = CENTER_OFFSET + 1  # 5: 1-based output key returned by route3_v2data_baseline_dev3_video.run_clip
VIDEO_SLICE = slice(CENTER - CENTER_OFFSET, CENTER - CENTER_OFFSET + LENGTH)  # indices 8..15 == f026..f033


def load_atb(args):
    import route3_v2data_baseline_dev3_video as video
    from route3_v2data_bokeh_dev15 import configure_gpu

    from .edge_atb import model, verify

    verify(args.repo, args.tree, video.FROZEN["author_commit"])
    sys.path.insert(0, str(args.repo.resolve()))
    configure_gpu(24)
    return model(args, False), video.run_clip


@torch.inference_mode()
def main():
    from route3_v2data_baseline_dev3 import central_square, model_canvas

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sealed-root", type=Path, required=True)
    p.add_argument("--inputs-root", type=Path, required=True)
    p.add_argument("--optical-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--mode", choices=("single", "video", "both"), default="both")
    p.add_argument("--gains", type=float, nargs="+", default=[0.7, 1.0, 1.185, 1.3])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--tree", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--svd", type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=30)
    p.add_argument("--step", type=int, default=1)
    args = p.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args.work.mkdir(parents=True, exist_ok=True)
    scores_dir = args.out_root / "scores"
    frames_dir = args.out_root / "frames"
    scores_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    pipe, run_clip = load_atb(args)
    units = list_sealed_units(args.sealed_root)[args.start : args.stop : args.step]
    modes = ("single", "video") if args.mode == "both" else (args.mode,)
    gain_arms = [(f"x{g:g}" if g != 1.0 else "fixed", g) for g in args.gains]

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
        rgb_25 = np.load(inp_dir / "rgb_25.npy")
        with np.load(inp_dir / "profile_ctrl.npz") as pz:
            profile = pz["profile"]
            near_curve = pz["near"]

        gt = load_gt_srgb(opt_dir)
        zones = load_zones(inp_dir)

        # Signed gauge field: subject=1, backing median=0 (exact match to atb_static.py)
        # g_t = 1 + 0.8 * CONTROL_STRENGTH * (profile[t]/255 - near[t]) / UNIT_RADIUS
        g_all = 1.0 + (0.8 * CONTROL_STRENGTH / UNIT_RADIUS) * (
            profile.astype(np.float32) / 255.0 - near_curve[:, None, None].astype(np.float32)
        )

        scores = {}
        frames = {}
        controls = {}
        t_sc = time.monotonic()

        with tempfile.TemporaryDirectory(dir=args.work) as tmp:
            tmp_path = Path(tmp)
            for mode in modes:
                if mode == "single":
                    g_sub = g_all[CENTER : CENTER + 1]
                    lo, hi = float(g_sub.min()), float(g_sub.max())
                    hi = max(hi, lo + 1e-4)
                    src = tmp_path / "single.png"
                    canvas = model_canvas(rgb_25[CENTER])
                    cv2.imwrite(str(src), canvas[:, :, ::-1])
                    d_u8 = np.rint(255.0 * model_canvas(((g_sub[0] - lo) / (hi - lo)).astype("f"))).clip(0, 255).astype("u1")
                    srcs = [src] * LENGTH
                    depths = [d_u8] * LENGTH
                else:
                    g_sub = g_all[VIDEO_SLICE]
                    lo, hi = float(g_sub.min()), float(g_sub.max())
                    hi = max(hi, lo + 1e-4)
                    srcs, depths = [], []
                    for k_i, im_k in enumerate(rgb_25[VIDEO_SLICE]):
                        src_k = tmp_path / f"vid_{k_i:02d}.png"
                        cv2.imwrite(str(src_k), model_canvas(im_k)[:, :, ::-1])
                        srcs.append(src_k)
                        d_k = np.rint(255.0 * model_canvas(((g_sub[k_i] - lo) / (hi - lo)).astype("f"))).clip(0, 255).astype("u1")
                        depths.append(d_k)

                for shot in ("near", "far"):
                    focus_g, rad_px = meta["command"][shot]
                    focus_atb = float(np.clip((focus_g - lo) / (hi - lo), 0.0, 1.0))
                    strength_atb = float(rad_px * 576.0 / 512.0 * (hi - lo) / SLOPE)
                    controls[f"{mode}_{shot}"] = dict(k=strength_atb, focus=focus_atb, lo=lo, hi=hi)
                    for tag, boost in gain_arms:
                        arm_key = f"atb_{mode}_{tag}"
                        torch.manual_seed(0)
                        out, _ = run_clip(
                            pipe,
                            tmp_path / f"{mode}-{shot}-{tag}",
                            srcs,
                            depths,
                            [focus_atb] * LENGTH,
                            [strength_atb * boost] * LENGTH,
                            4,
                            2,
                            (KEEP,),
                        )
                        im_np = central_square(out[KEEP].astype("f") / 255.0)
                        im_t = torch.as_tensor(im_np, device="cuda").permute(2, 0, 1)
                        scores.setdefault(arm_key, {})[shot] = score_image(im_t, gt[shot], zones[shot])
                        if tag == "fixed":
                            frames[f"{shot}-{arm_key}"] = np.rint(im_np.clip(0, 1) * 255.0).astype("u1")

        dt = time.monotonic() - t_sc
        np.savez_compressed(frames_dir / f"{name}.npz", **frames)
        dump(
            out_json,
            dict(
                scene_id=name,
                partition=meta["partition"],
                category=meta["category"],
                scores=scores,
                controls=controls,
                seconds=round(dt, 2),
            ),
        )
        db = lambda pair: -10 * np.log10(max(pair[1], 1e-12) / max(pair[0], 1e-12))
        msg = []
        for m in modes:
            k = f"atb_{m}_fixed"
            if k in scores:
                msg.append(f"{m}:N={db(scores[k]['near']['full']):.2f}/F={db(scores[k]['far']['full']):.2f}")
        print(f"[{idx}/{len(units)}] {name} {' | '.join(msg)} ({dt:.1f}s, total {time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
