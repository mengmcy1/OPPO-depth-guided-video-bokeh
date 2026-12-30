"""Same-GPU exclusive efficiency & peak-VRAM benchmark across all methods on 512x512 sealed scenes.

Runs each method in an isolated subprocess on a single exclusive GPU (CUDA_VISIBLE_DEVICES)
on 3 representative sealed scenes (test_unseen_assets-000, 006, 011), measuring strictly
separated and explicitly defined boundaries:
  - build_or_infer_s : time to build scene / run one full bokeh pass (excluding model loading & disk I/O)
  - refocus_s        : time to render a SECOND focus setting (far focus after near focus),
                       capturing scene reuse vs full re-inference
  - peak_alloc_gib   : PyTorch peak allocated VRAM during inference
  - peak_resv_gib    : PyTorch peak reserved VRAM during inference
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image

from src.ff_video_io import dump

SCENES = (
    "test_unseen_assets-000-a798a119053bc991",
    "test_unseen_assets-006-a6f32d33010f57ba",
    "test_unseen_assets-011-8efb9c29177b1590",
)


def bench_ours(inputs_root: Path, with_sr: bool):
    from src.ff_alpha import distance as signed_distance
    from src.ff_disparity import RADIUS as CONTROL_STRENGTH
    from src.ff_exposure_query import ExposureQuery
    from src.ff_joint_motion import refine_clip
    from src.ff_layer_repair import repair_layers
    from src.ff_motion_ownership import give_back, neighbours
    from src.ff_quadrature import pupil
    from src.ff_query_flow import source_indices, stream_banks
    from src.ff_query_inference import RADIUS as UNIT_RADIUS
    from src.ff_query_inference import layers, predict, restore
    from src.ff_query_observations import sensor_channels
    from src.ff_relief import MODEST, ReliefNet, Steady, apply as raise_front, predict as predict_relief
    from src.ff_shutter import ShutterPlate
    from src.ff_video_models import load_raft
    from route3_ff_query.assets import DEFAULT
    from route3_ff_query.sealed_eval_ours import RELIEF_WEIGHTS, render_shot
    from route3_ff_query.sealed_prepare_inputs import CENTER

    plate = restore(ShutterPlate(), DEFAULT / "plate.pt")
    query = restore(ExposureQuery(), DEFAULT / "motion.pt")
    query.match_exposure = True
    relief = restore(ReliefNet(), RELIEF_WEIGHTS)
    raft, raft_trans = load_raft()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")

    rows = []
    for name in SCENES:
        inp = inputs_root / name
        meta = json.loads((inp / "meta.json").read_text())
        rgb = np.load(inp / "rgb_25.npy")
        q = np.load(inp / "dpL_25.npy")
        masks = np.load(inp / "masks_ctrl.npy")
        with np.load(inp / "profile_ctrl.npz") as pz:
            profile, near_c = pz["profile"], pz["near"]

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        steady = Steady((raft, raft_trans))
        scenes = []
        with torch.inference_mode():
            for j, bank, flow in stream_banks(rgb, q.astype(np.float32) / 255.0, masks, raft, raft_trans, with_flow=True):
                x = rgb[j]
                guide = profile[j].astype(np.float32) / 255.0
                ref = predict(plate, x[:, :, ::-1].copy(), masks[j], guide, float(near_c[j]), 0.8 * CONTROL_STRENGTH)
                sig = torch.as_tensor(np.concatenate(sensor_channels(x, masks[j], q[j]), axis=2), device="cuda").permute(2, 0, 1)[None]
                base = layers(ref)
                field = torch.as_tensor(signed_distance(masks[j]).clip(-120, 120), device="cuda")[None, None].float()
                signed = 0.8 * CONTROL_STRENGTH * (torch.as_tensor(guide, device="cuda")[None, None].float() - float(near_c[j]))
                shown = torch.as_tensor(x.copy(), device="cuda").permute(2, 0, 1)[None].float() / 255.0
                cur = query(base, sig, bank)[0]
                near_obs = neighbours(rgb, masks, source_indices(j, len(rgb)), flow)
                cur = give_back(cur, field, bank, *near_obs, signed)[0]
                cur = repair_layers(cur, field, UNIT_RADIUS, bank)
                h = predict_relief(relief, cur, shown, signed, field, UNIT_RADIUS, UNIT_RADIUS)[0]
                cur = raise_front(cur, MODEST * steady(x, h, field))
                scenes.append(cur)
        torch.cuda.synchronize()
        t_build = time.monotonic() - t0
        t_sr = 0.0
        sr_used = False
        if with_sr:
            ts0 = time.monotonic()
            scenes, sr_log = refine_clip(scenes, rgb, masks, UNIT_RADIUS, (raft, raft_trans), use_held=False)
            torch.cuda.synchronize()
            t_sr = time.monotonic() - ts0
            sr_used = bool(sr_log["used"])

        # First focus render (near) and refocus (far) on center frame + 25f clip estimate
        tr0 = time.monotonic()
        with torch.inference_mode():
            _ = render_shot(scenes[CENTER], *meta["command"]["near"], disk, use_prefilter=True)
        torch.cuda.synchronize()
        t_first_f = time.monotonic() - tr0

        tr1 = time.monotonic()
        with torch.inference_mode():
            _ = render_shot(scenes[CENTER], *meta["command"]["far"], disk, use_prefilter=True)
        torch.cuda.synchronize()
        t_refocus_f = time.monotonic() - tr1

        rows.append(
            dict(
                scene=name,
                build_25f_s=round(t_build, 3),
                sr_25f_s=round(t_sr, 3),
                sr_used=sr_used,
                first_pass_1f_s=round(t_build / 25.0 + t_sr / 25.0 + t_first_f, 4),
                refocus_1f_s=round(t_refocus_f, 4),
                refocus_25f_est_s=round(t_refocus_f * 25.0, 3),
                peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                peak_resv_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
            )
        )
    return rows


def bench_sharp(inputs_root: Path):
    from src.ff_optical_gs import display
    from src.ff_quadrature import pupil
    from route3_ff_query import sharp_baseline
    from route3_ff_query.sealed_prepare_inputs import CENTER

    net = sharp_baseline.predictor(Path(__file__).resolve().parents[3] / "third_party/ext-sharp-20261224")
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    rows = []
    with torch.inference_mode():
        for name in SCENES:
            inp = inputs_root / name
            meta = json.loads((inp / "meta.json").read_text())
            rgb = np.load(inp / "rgb_25.npy")[CENTER]
            mask = np.load(inp / "masks_ctrl.npy")[CENTER]
            focal = float(meta["focal_px"])

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.monotonic()
            g = sharp_baseline.scene(net, rgb, focal)
            rho = sharp_baseline.inverse_depth(g, (512, 512), focal)
            top, floor = sharp_baseline.align(rho, mask)
            _ = display(sharp_baseline.refocus(g, (512, 512), focal, top, floor, torch.tensor(meta["command"]["near"], device="cuda"), disk))
            torch.cuda.synchronize()
            t_first = time.monotonic() - t0

            t1 = time.monotonic()
            _ = display(sharp_baseline.refocus(g, (512, 512), focal, top, floor, torch.tensor(meta["command"]["far"], device="cuda"), disk))
            torch.cuda.synchronize()
            t_refocus = time.monotonic() - t1
            rows.append(
                dict(
                    scene=name,
                    first_pass_1f_s=round(t_first, 4),
                    refocus_1f_s=round(t_refocus, 4),
                    peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                    peak_resv_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
                )
            )
    return rows


def bench_drbokeh(inputs_root: Path):
    import types, kornia
    import src.baselines.drbokeh_cuda as _drb_cuda
    from src.baselines.drbokeh import OfficialDrBokeh, map_geometry
    from src.ff_disparity import RADIUS as CONTROL_STRENGTH
    from src.ff_query_inference import RADIUS as UNIT_RADIUS
    from route3_ff_query.sealed_eval_drbokeh import _load_grid2d_from
    from route3_ff_query.sealed_prepare_inputs import CENTER

    repo_root = Path.cwd().resolve()
    drb_repo = Path(os.environ.get("DRBOKEH_REPO", repo_root.parent / "third_party/baselines/drbokeh/repo"))
    protocol = json.loads((repo_root / "configs/drbokeh-track-a-frozen.json").read_text())
    protocol["cuda_launch"] = "grid2d_16x16"
    protocol["lens"] = 71
    _mod = _load_grid2d_from(drb_repo, repo_root)
    _drb_cuda.load_grid2d = lambda: _mod
    sys.modules["scatter_cuda"] = _mod
    if not hasattr(kornia, "SamplePadding"):
        kornia.SamplePadding = kornia.constants.SamplePadding
    for m_name, cls_name in (("depth_predict", "Depth_Inference"), ("salient", "Salient_Inference")):
        st = types.ModuleType(m_name)
        setattr(st, cls_name, type(cls_name, (), {}))
        sys.modules[m_name] = st
    adapter = OfficialDrBokeh(drb_repo, protocol, instrument=False)
    rows = []
    for name in SCENES:
        inp = inputs_root / name
        meta = json.loads((inp / "meta.json").read_text())
        rgb_f = np.load(inp / "rgb_25.npy")[CENTER].astype(np.float32) / 255.0
        mask = np.load(inp / "masks_ctrl.npy")[CENTER].astype(np.float32)[..., None]
        with np.load(inp / "profile_ctrl.npz") as pz:
            g = 1.0 + (0.8 * CONTROL_STRENGTH / UNIT_RADIUS) * (pz["profile"][CENTER].astype(np.float32) / 255.0 - float(pz["near"][CENTER]))
        dn_n, fn_n, kn_n, _ = map_geometry(g.astype(np.float64), float(meta["command"]["near"][0]), float(meta["command"]["near"][1]))
        dn_f, fn_f, kn_f, _ = map_geometry(g.astype(np.float64), float(meta["command"]["far"][0]), float(meta["command"]["far"][1]))
        p_n = dict(protocol["preprocessing"], focal=float(fn_n), lens_effect=float(kn_n), gamma=protocol["gamma"], offset=protocol["offset"])
        p_f = dict(protocol["preprocessing"], focal=float(fn_f), lens_effect=float(kn_f), gamma=protocol["gamma"], offset=protocol["offset"])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        with torch.no_grad():
            ret = adapter.model.inference(rgb_f, dn_n.astype(np.float32)[..., None], mask, p_n)
        torch.cuda.synchronize()
        t_first = time.monotonic() - t0
        # Refocusing reuses precomputed RGBAD layers via render_model.inference
        layers_list = [ret["layers"]["fg_rgbad"], ret["layers"]["bg_rgbad"]]
        t1 = time.monotonic()
        with torch.no_grad():
            _ = adapter.model.render_model.inference(layers_list, float(kn_f), float(fn_f))
        torch.cuda.synchronize()
        t_refocus = time.monotonic() - t1
        rows.append(
            dict(
                scene=name,
                first_pass_1f_s=round(t_first, 4),
                refocus_1f_s=round(t_refocus, 4),
                peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                peak_resv_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
            )
        )
    return rows


def bench_magicbokeh(inputs_root: Path):
    from diffusers.models.attention_processor import AttnProcessor2_0
    from src.baselines.magicbokeh import OfficialMagicBokeh
    from src.ff_disparity import RADIUS as CONTROL_STRENGTH
    from src.ff_query_inference import RADIUS as UNIT_RADIUS
    from route3_ff_query.sealed_prepare_inputs import CENTER

    base_root = Path(__file__).resolve().parents[3]
    adapter = OfficialMagicBokeh(
        Path(os.environ.get("MAGICBOKEH_REPO", base_root / "archive/autodl-tmp/MagicBokeh")),
        Path(os.environ.get("MAGICBOKEH_WEIGHTS", base_root / "third_party/baselines/magicbokeh")),
        Path(os.environ.get("SD21_BASE", base_root / "third_party/baselines/magicbokeh/sd21-base")),
    )
    for mod in adapter.model.modules():
        if hasattr(mod, "processor") and "XFormers" in type(mod.processor).__name__:
            mod.processor = AttnProcessor2_0()
    rows = []
    for name in SCENES:
        inp = inputs_root / name
        meta = json.loads((inp / "meta.json").read_text())
        rgb_u8 = np.load(inp / "rgb_25.npy")[CENTER]
        img_pil = Image.fromarray(rgb_u8, mode="RGB")
        with np.load(inp / "profile_ctrl.npz") as pz:
            g = 1.0 + (0.8 * CONTROL_STRENGTH / UNIT_RADIUS) * (pz["profile"][CENTER].astype(np.float32) / 255.0 - float(pz["near"][CENTER]))
        lo, hi = float(g.min()), float(g.max())
        span = max(hi - lo, 1e-6)
        d_pil = Image.fromarray(np.rint(np.clip((g - lo) / span, 0, 1) * 255).astype(np.uint8), mode="L")
        fn = float(np.clip((meta["command"]["near"][0] - lo) / span, 0, 1))
        K = float(meta["command"]["near"][1]) * span
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        prep = adapter.prepare(img_pil, d_pil, fn, K)
        with torch.no_grad():
            out_cuda = adapter.forward_cuda(prep, prompt="high quality,")
        _ = adapter.to_pil(out_cuda, img_pil)
        torch.cuda.synchronize()
        t_first = time.monotonic() - t0
        rows.append(
            dict(
                scene=name,
                first_pass_1f_s=round(t_first, 4),
                refocus_1f_s=round(t_first, 4),  # full re-diffusion required per refocus
                peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                peak_resv_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
            )
        )
    return rows


def bench_vbr(inputs_root: Path):
    from src.ff_disparity import RADIUS as CONTROL_STRENGTH
    from src.ff_query_inference import RADIUS as UNIT_RADIUS
    from route3_ff_query.sealed_eval_vbr import MAX_COC, WIN_END, WIN_START

    rav_repo = Path(os.environ.get("RAV_REPO", Path(__file__).resolve().parents[3] / "third_party/baselines/rav/repo"))
    sys.path.insert(0, str(rav_repo))
    from inference.refocus_depth import load_model, run_inference_chunk

    vbr_args = SimpleNamespace(
        pretrained_model=str(rav_repo / "checkpoints/svdh"),
        checkpoint=str(rav_repo / "checkpoints/vbr_weights/checkpoint-100000"),
        checkpoint2=None, device="cuda", fp16=True, decode_chunk_size=8,
        motion_bucket_id=0, guidance_scale=1.5, reconstruction_guidance=0.0,
        noise_aug_strength=0.02, num_inference_steps=25, zero_clip_emb=False,
    )
    pipe, dev, _ = load_model(vbr_args)
    rows = []
    for name in SCENES:
        inp = inputs_root / name
        meta = json.loads((inp / "meta.json").read_text())
        rgb_14 = np.load(inp / "rgb_25.npy")[WIN_START:WIN_END]
        with np.load(inp / "profile_ctrl.npz") as pz:
            g_14 = 1.0 + (0.8 * CONTROL_STRENGTH / UNIT_RADIUS) * (
                pz["profile"][WIN_START:WIN_END].astype(np.float32) / 255.0
                - pz["near"][WIN_START:WIN_END].astype(np.float32)[:, None, None]
            )
        vid_t = torch.from_numpy((rgb_14.astype(np.float32) / 255.0) * 2.0 - 1.0).permute(0, 3, 1, 2).unsqueeze(0).float()
        fg, rad = meta["command"]["near"]
        def_t = torch.from_numpy(np.clip((g_14 - fg) * (2.0 * rad) / MAX_COC, -1, 1).astype(np.float32)).unsqueeze(1).repeat(1, 3, 1, 1).unsqueeze(0).float()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        _ = run_inference_chunk(pipe, vid_t, def_t, vbr_args, dev)
        torch.cuda.synchronize()
        t_chunk = time.monotonic() - t0
        rows.append(
            dict(
                scene=name,
                chunk_14f_s=round(t_chunk, 3),
                first_pass_1f_s=round(t_chunk / 14.0, 4),
                refocus_1f_s=round(t_chunk / 14.0, 4),  # full re-diffusion required per refocus
                peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                peak_resv_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
            )
        )
    return rows


def bench_atb(inputs_root: Path):
    import route3_v2data_baseline_dev3_video as video
    from route3_v2data_baseline_dev3 import model_canvas
    from route3_v2data_bokeh_dev15 import configure_gpu
    from route3_ff_query.edge_atb import model, verify
    from route3_ff_query.sealed_eval_atb import KEEP, LENGTH, VIDEO_SLICE
    from src.ff_disparity import RADIUS as CONTROL_STRENGTH
    from src.ff_disparity import SLOPE
    from src.ff_query_inference import RADIUS as UNIT_RADIUS

    repo = Path(os.environ.get("ATB_REPO", Path(__file__).resolve().parents[3] / "archive/autodl-tmp/any-to-bokeh"))
    tree = Path("outputs/route3-ff-edge-repair-2026-12-21/dual-real/tree.json")
    a = SimpleNamespace(
        repo=repo, tree=tree,
        checkpoint=Path("models/any-to-bokeh/checkpoints"),
        svd=Path("models/svd-xt-atb"),
    )
    verify(repo, tree, video.FROZEN["author_commit"])
    sys.path.insert(0, str(repo.resolve()))
    configure_gpu(24)
    pipe = model(a, False)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        for name in SCENES:
            inp = inputs_root / name
            meta = json.loads((inp / "meta.json").read_text())
            rgb_8 = np.load(inp / "rgb_25.npy")[VIDEO_SLICE]
            with np.load(inp / "profile_ctrl.npz") as pz:
                g_8 = 1.0 + (0.8 * CONTROL_STRENGTH / UNIT_RADIUS) * (
                    pz["profile"][VIDEO_SLICE].astype(np.float32) / 255.0
                    - pz["near"][VIDEO_SLICE].astype(np.float32)[:, None, None]
                )
            lo, hi = float(g_8.min()), max(float(g_8.max()), float(g_8.min()) + 1e-4)
            srcs, depths = [], []
            for i, im in enumerate(rgb_8):
                sp = tp / f"{name}_{i}.png"
                cv2.imwrite(str(sp), model_canvas(im)[:, :, ::-1])
                srcs.append(sp)
                depths.append(np.rint(255.0 * model_canvas(((g_8[i] - lo) / (hi - lo)).astype("f"))).clip(0, 255).astype("u1"))
            fg, rad = meta["command"]["near"]
            f_atb = float(np.clip((fg - lo) / (hi - lo), 0, 1))
            k_atb = float(rad * 576.0 / 512.0 * (hi - lo) / SLOPE)
            torch.cuda.synchronize()
            t0 = time.monotonic()
            _, info = video.run_clip(pipe, tp / name, srcs, depths, [f_atb] * LENGTH, [k_atb] * LENGTH, 4, 2, (KEEP,))
            torch.cuda.synchronize()
            t_wall = time.monotonic() - t0
            rows.append(
                dict(
                    scene=name,
                    chunk_8f_model_s=round(info["clip_render_s"], 3),
                    chunk_8f_wall_s=round(t_wall, 3),
                    first_pass_1f_s=round(info["render_s"], 4),
                    refocus_1f_s=round(info["render_s"], 4),  # full re-diffusion required per refocus
                    peak_alloc_gib=round(info["peak_allocated_gib"], 3),
                    peak_resv_gib=round(info["peak_reserved_gib"], 3),
                )
            )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--worker", choices=("ours_net70", "ours_sr", "sharp", "drbokeh", "magicbokeh", "vbr", "atb"))
    args = p.parse_args()
    args.inputs_root = args.inputs_root.resolve()
    args.out = args.out.resolve()

    if args.worker:
        fns = dict(
            ours_net70=lambda: bench_ours(args.inputs_root, False),
            ours_sr=lambda: bench_ours(args.inputs_root, True),
            sharp=lambda: bench_sharp(args.inputs_root),
            drbokeh=lambda: bench_drbokeh(args.inputs_root),
            magicbokeh=lambda: bench_magicbokeh(args.inputs_root),
            vbr=lambda: bench_vbr(args.inputs_root),
            atb=lambda: bench_atb(args.inputs_root),
        )
        res = fns[args.worker]()
        dump(args.out, dict(method=args.worker, gpu=torch.cuda.get_device_name(0), rows=res))
        print(args.worker, json.dumps(res, indent=2), flush=True)
        return

    # Orchestrator: launch each worker in an isolated subprocess on the same exclusive GPU
    root = Path.cwd().resolve()
    atb_pkg = os.environ.get("ATBPKG", str(root.parent / "envs/route3-atb-20261221"))
    drb_site = os.environ.get("DRBOKEH_SITE", "/tmp/drbokeh_site")
    mb_site = os.environ.get("MAGICBOKEH_SITE", "/tmp/magicbokeh_site")
    vbr_site = os.environ.get("VBR_SITE", "/tmp/vbr_site")
    env_map = {
        "ours_net70": f"{root}:{root}/scripts",
        "ours_sr": f"{root}:{root}/scripts",
        "sharp": f"{root}:{root}/scripts",
        "drbokeh": f"{drb_site}:{root}:{root}/scripts",
        "magicbokeh": f"{mb_site}:{atb_pkg}:{root}:{root}/scripts",
        "vbr": f"{vbr_site}:{drb_site}:{atb_pkg}:{root}:{root}/scripts",
        "atb": f"{atb_pkg}:{root}:{root}/scripts",
    }
    tmp_dir = args.out.parent / "eff_parts"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(
        gpu=torch.cuda.get_device_name(0),
        resolution="512x512 (ATB internal 1024x576 canvas)",
        scenes=list(SCENES),
        boundary="Isolated per-method subprocesses on exclusive RTX 4090 D; excludes model loading & disk I/O; separates first-pass vs refocusing (changing focus on same scene) & reports PyTorch peak allocated/reserved VRAM",
        methods={},
    )
    for m, pypath in env_map.items():
        part = tmp_dir / f"{m}.json"
        if not part.is_file():
            env = dict(os.environ, PYTHONPATH=pypath, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            subprocess.run(
                [sys.executable, "-B", "-u", "-m", "route3_ff_query.sealed_efficiency_bench",
                 "--inputs-root", str(args.inputs_root), "--out", str(part), "--worker", m],
                env=env, check=True,
            )
        d = json.loads(part.read_text())
        rows = d["rows"]
        agg = {
            k: round(float(np.mean([r[k] for r in rows])), 4)
            for k in rows[0]
            if isinstance(rows[0][k], (int, float)) and not isinstance(rows[0][k], bool)
        }
        summary["methods"][m] = dict(mean=agg, per_scene=rows)
    dump(args.out, summary)
    print("\n=== SAME-GPU EXCLUSIVE RTX 4090 D EFFICIENCY SUMMARY ===")
    for m, v in summary["methods"].items():
        print(f"{m:12s} :", v["mean"])


if __name__ == "__main__":
    main()
