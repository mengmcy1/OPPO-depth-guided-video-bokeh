"""Offline experimental inference from an MP4 or an ordered folder of images.

Run from the project root, with . and scripts on PYTHONPATH and one explicitly
selected CUDA device. Omit --point for automatic selection, or supply
normalized coordinates on the first frame. --focus picks the part of the subject that
the lens focuses on, by default the one clicked with --point, or the near part. For example:

  python -m route3_ff_query.infer input.mp4 outputs/new-clip --point .5 .45 --scales 1 1.5

Learned weights default to models/ours/query/evidence-20261224. Use --weights
to reproduce a particular export, such as models/ours/query/portable. The third-party bundles default to the
project's sibling third_party directory. See --help for individual overrides.

The motion path uses relative depth. The output aperture is specified relative
to an 8 px separation in a 1280 x 720 control image. The same reconstructed
scene is used for all scales. To try the experimental moving occluder, add
--cover-weights pointing to the motion_gs EMA. Use --repair-edges to return
unsupported sharp detail to defocused backgrounds before lens integration.
The two options work independently. Precomputed q + masks can replace the RGB
front end. The separate 'given' path expects a stack of discrete disparities
and a focus command, matching the controlled benchmark.

Wide videos are built at 1024 x 576 and videos held upright at 576 x 1024, as the same
camera turned: the blur is set against the longer side.

Each finished scene has its borders cleaned: subject colour leaves the backing,
in-between depths join a surface, and gaps at depth steps show the far side. The closed-aperture picture is unchanged. Use --raw-borders
for the earlier output.

Without --point the subject is chosen by --subject linked, which weighs appearance
and motion over several points. On unseen clips the earlier default, motion, often
followed the road or a shadow. A click is still the safest choice.

--open-gaps (on by default) tracks the subject a second time from the frame whose openings are
clearest, and opens the same gaps in the other frames when the depth agrees. A
wheel tracked as a solid disc otherwise keeps the scenery behind it sharp.
--refine (on by default) corrects two mistakes about ownership at the silhouette. Depth spilled
over the subject's outline is not read as a near occluder. Background inside the
mask is given back when it moves with the scenery and not with the subject.
Backgrounds from other frames take on the light of this one, so that a shadow
moving with its car does not leave a bright line at the wheel. --raw-borders turns
it off as well, unless it is asked for.

The defaults of 2026-12-24 are --weights models/ours/query/misalign-20261224
--no-refine --no-open-gaps --subject motion --lens sharp. Those of 2026-12-25 are
--lens sharp alone: since 2026-12-26 the subject is not a flat plate any more, and the
focus lies on its near part or at --point.

Optional --step-weights points to the depth-step training output containing
oriented/head.pt and verify/head.pt. The motion engine then reserves hidden
points at supported background discontinuities. An active --snapshot also
stores a companion step file for src.ff_step_inference.load_patch.

--separate-occluder with --cover-weights tries local linear color separation
on the detected front layer. It leaves fallback frames and depth unchanged.

--surface-mode local inserts ordered Gaussians at independently supported
surfaces. --surface-mode full renders the learned four-layer model throughout.
Both accept --surface-weights DIR produced by route3_ff_query.signed_export.
--separate-exterior with --cover-weights uses only the safer occluder color
decomposition away from tracked subject support. No new surface is required.
--cross-step shared is an experimental correction for two defocused surfaces
on opposite sides of the subject. It requires --step-weights.
--subject linked experimentally resolves disagreement between automatic
tracks and retains qualifying co-moving parts. A supplied click bypasses it.
--steady-near is an opt-in geometry pass for intermittently detected near
surfaces. It loads motion_gs, checks registered clip evidence and constrains
the center and axial width on supported detections before optical rendering.
Use --snapshot J to keep an editable LocalGS scene for frame J (zero based).
In local mode the default guard requires two supporting depth edges and
leaves already occupied areas alone. With this guard --separate-occluder
only adjusts colors in a neighborhood clear of the tracked subject.
"""

import argparse
import json
import os
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import cv2
import numpy as np
import torch

from src.ff_disparity import RADIUS
from src.ff_quadrature import pupil
from src.ff_query_inference import RADIUS as UNIT_RADIUS
from src.ff_query_inference import decode, motion_scenes, resize, restore
from src.ff_rack_near import use_blocker
from src.ff_video_io import dump, frames, read_clip, read_controls, write_frame, writer
from src.ff_video_models import dp2_disparity, load_dp2, require_file
from src.ff_video_priors import choose_prior, dp_lens_candidate, focus_pull, lens_profile, quantize
from src.ff_video_subjects import placed, track_subject

from .assets import DEFAULT, PORTABLE, ROOT, add_paths


class VideoControls(NamedTuple):
    """Controls in the original tuple order used by the optional engines.

    disparity is the quantized input. profile is calibrated to the near/far
    endpoints. amount tracks pull progress. Each --scales value sets a pupil radius.
    """

    disparity: np.ndarray
    masks: np.ndarray
    profile: np.ndarray
    near: np.ndarray
    end: float
    focus: np.ndarray
    amount: np.ndarray
    metadata: dict


def file(args, key):
    directory = args.weights if args.weights is not None else DEFAULT
    return require_file(directory / f"{key}.pt")


def run_vda(args, rgb):
    """The isolated VDA worker returns already quantized clip disparities."""
    with TemporaryDirectory(dir=args.dest) as item:
        path = Path(item)
        np.save(path / "frames.npy", rgb)
        repo = args.vda_repo or args.third_party / "Video-Depth-Anything"
        cmd = [
            str(args.vda_python), "-m", "route3_ff_query.sizes", "vda",
            "--video", str(path), "--vda-repo", str(repo),
        ]
        if args.vda_checkpoint is not None:
            cmd.extend(["--vda-checkpoint", str(args.vda_checkpoint)])
        subprocess.run(cmd, check=True)
        return np.load(path / "depth.npy")


def inverse_depth(args, rgb, prior):
    """Depth Pro 2 before quantization: zero is infinitely far, so shares of a distance can be read from it."""
    torch.cuda.empty_cache()
    return dp2_disparity(*load_dp2(
        prior, dp_root=args.dp2_root or args.third_party / "ext-depthpro2", dp_weights=args.dp2_weights,
    )[:2], rgb)


def disparity(args, rgb):
    if args.prior == "vda":
        return run_vda(args, rgb)

    net, transform, _ = load_dp2(
        args.prior, dp_root=args.dp2_root or args.third_party / "ext-depthpro2",
        dp_weights=args.dp2_weights,
    )
    if args.align_windows:
        from .depth_stitch import two_windows

        _, corrected, report = two_windows(net, transform, rgb)
        dump(args.dest / "window.json", report)
        return corrected
    return quantize(dp2_disparity(net, transform, rgb))


def controls(args, rgb, roi):
    """Prepare one track and one focus pull, shared by every rendered aperture."""
    diagnostic = {}
    part = None if getattr(args, "focus", None) is None else placed(args.focus, roi)
    if args.prepared is not None:
        q, masks = read_controls(args.prepared, rgb.shape[:3])
        point, lost = None, []
        selected = "prepared"
    else:
        selected = args.prior
        inverse = None
        if getattr(args, "own_motion", False) and args.prior != "vda" and not args.align_windows:
            inverse = inverse_depth(args, rgb, args.prior)
            q = quantize(inverse)
        else:
            q = disparity(args, rgb)
        point, masks, lost, gate = track_subject(
            rgb, q, roi, args.dest,
            point=args.point,
            subject=args.subject,
            dino_repo=args.dinov2_repo or args.third_party / "dinov2-depthsplat-r13",
            dino_checkpoint=args.dinov2_checkpoint,
            sam_bundle=args.sam2_root or args.third_party / "ext-sam2-20261216",
            sam_checkpoint=args.sam2_checkpoint,
            open_gaps=args.open_gaps,
            focus=part,
            separate_focus=getattr(args, "separate_focus", False),
        )
        if gate is not None:
            diagnostic["track_gate"] = gate

    if args.fallback_vda:
        # Decide once per clip. Changing the depth prior keeps the original SAM2 track.
        lens, cost = dp_lens_candidate(q, masks)
        selected = choose_prior({"dpL": cost, "vda": None})["primary"]
        diagnostic.update(requested_prior="dpL", foreground_mae_px=cost, limit_px=1.0)
        if selected == "vda":
            q = run_vda(args, rgb)
            lens = lens_profile(q, masks)
    else:
        lens = lens_profile(q, masks)
    profile, near, end = lens
    if getattr(args, "own_motion", False):
        from src.ff_own_motion import ratios

        if args.prepared is not None or inverse is None:
            inverse = inverse_depth(args, rgb, "dpL")
        diagnostic["scenery_ratio"] = ratios(inverse, masks)
        del inverse
        torch.cuda.empty_cache()
    if args.prepared is None:
        np.savez_compressed(args.dest / "controls.npz", q=q, masks=masks)

    focus, amount = focus_pull(near, end, sweep=args.sweep, hold=args.hold)
    metadata = {
        "click": point,
        "focus_click": part,
        "prompt_source": "cached" if args.prepared else "automatic" if args.point is None else "user",
        "misses": lost,
        "auto_strategy": args.subject if args.prepared is None and args.point is None else None,
        "prior": selected,
        **diagnostic,
        "focus": focus.tolist(),
        "amount": amount.tolist(),
    }
    return VideoControls(q, masks, profile, near, end, focus, amount, metadata)


def chosen_part(ctrl, args):
    """The part of the subject a real lens focuses on: --focus, else the click on the subject, else the near part."""
    from src.ff_focus import Focus, Follow
    from src.ff_query_inference import working_size

    point = ctrl.metadata["focus_click"]
    if point is None:
        if args.point is None:
            return Focus()
        point = np.asarray(ctrl.metadata["click"]).reshape(-1, 2)[0]
    h, w = ctrl.masks.shape[1:]
    size = working_size((h, w))
    point = np.asarray(point, dtype="f") * (size[0] / w, size[1] / h)
    y, x = np.nonzero(cv2.resize(ctrl.masks[0].astype("uint8"), size, interpolation=cv2.INTER_NEAREST_EXACT))
    if not len(x) or np.hypot(x - point[0], y - point[1]).min() > Follow.search:
        raise ValueError("The focus point is not on the subject in the first frame")
    return Focus(point)


def rays(samples, scale):
    """Points on the pupil for one aperture. Unless a number is asked for, they grow with its area, from 32 at the
    nominal strength to 128 at twice that. With too few, a wide aperture leaves grain in the blur."""
    return samples or int(np.clip(2 * round(16 * scale**2), 32, 128))


def snapshot(path, scene, amount):
    """Export the predicted layers before rendering any aperture."""
    from src.ff_gs_scene import LocalGS

    LocalGS.encode(scene, filtered=True).store(path)
    return {
        "file": path.name,
        "focus": 1.0 - amount,
        "unit_radius": UNIT_RADIUS,
        "layers": 3 if scene.blocker is not None else 2,
    }


def surface_shots(args, disk, j, materialized, amount, log, step=None):
    from src.ff_surface_video import render_byte
    from src.ff_step_inference import store_patch

    if j in args.snapshot:
        file = args.dest / f"scene-{j:05}.npz"
        materialized.store(file)
        entry = dict(file=file.name, focus=1.0 - amount, unit_radius=UNIT_RADIUS, layers=4)
        if step is not None and step.current is not None:
            extra = args.dest / f"step-{j:05}.npz"
            store_patch(extra, step.current)
            entry["step_file"] = extra.name
        log.setdefault("scenes", []).append(entry)
    return [render_byte(materialized, disk, 1.0 - amount, UNIT_RADIUS * s,
                        cull=getattr(args, "cull_transparent", False)) for s in args.scales]


def motion(args, rgb, ctrl, disk, log, *, surface_video=None):
    if surface_video is not None and not surface_video.local:
        for j, local in surface_video.full_scenes(rgb, ctrl, args.cover_weights, args.raft_checkpoint,
                                                  args.reuse_flow or args.compact_flow):
            yield surface_shots(args, disk, j, local, float(ctrl.amount[j]), log)
        return
    step = None
    if getattr(args, "step_weights", None) is not None:
        from src.ff_step_inference import StepRenderer, store_patch

        maximum = UNIT_RADIUS * max(1.5, max(args.scales))
        if getattr(args,"cross_step",None):
            from src.ff_cross_step import CrossingRenderer
            step=CrossingRenderer(args.step_weights,disk,0.8*RADIUS,UNIT_RADIUS,maximum,args.cross_step)
            log["cross_step"]={"mode":args.cross_step,"active_zero_based":[]}
        else:
            step = StepRenderer(args.step_weights, disk, 0.8 * RADIUS, UNIT_RADIUS, maximum)
        log["depth_steps"] = {
            "weights": args.step_weights.name,
            "maximum_radius": maximum,
            "active_zero_based": [],
        }
    occ, areas = use_blocker(ctrl.profile, ctrl.masks, ctrl.near)
    log["occluder"] = bool(occ)
    log["support"] = areas
    if args.cover_weights is not None:
        log["motion_cover"] = {"weights": args.cover_weights.name, "active_zero_based": []}
        if getattr(args, "separate_occluder", False):
            log["motion_cover"]["color_separation"] = (
                "clear_back" if getattr(args,"separate_exterior",False) or
                (surface_video is not None and surface_video.guard in ("vacant", "ordered", "front"))
                else "local"
            )
    if args.repair_edges:
        from src.ff_edge_repair import SELECTED

        log["edge_repair"] = SELECTED
    real = getattr(args, "lens", "sharp") == "real"
    focus = chosen_part(ctrl, args) if real else None
    log["lens"] = "real" if real else "sharp"
    own = None
    if getattr(args, "own_motion", False) and ctrl.metadata.get("scenery_ratio"):
        own = {"ratio": ctrl.metadata["scenery_ratio"], "options": {"parts": getattr(args, "rigid_parts", False)}}
    scenes = motion_scenes(
        rgb, ctrl.disparity, ctrl.masks, ctrl.profile, ctrl.near,
        motion_weights=file(args, "motion"),
        plate_weights=file(args, "plate"),
        near_weights=file(args, "near") if occ else None,
        raft_checkpoint=args.raft_checkpoint,
        reuse=args.reuse_flow,
        compact=args.compact_flow,
        cover_weights=args.cover_weights,
        repair_edges=args.repair_edges,
        step_renderer=step,
        separate_occluder=getattr(args, "separate_occluder", False),
        exterior_only=getattr(args,"separate_exterior",False),
        surface_video=surface_video,
        steady_near=log.setdefault("steady_near", {"brief": True} if getattr(args,"brief_near",False) else {})
        if getattr(args,"steady_near",False) else None,
        repair_borders=not getattr(args, "raw_borders", False),
        refine=getattr(args, "refine", False),
        contour_weights=getattr(args, "contour_weights", None),
        update_weights=getattr(args, "update_weights", None),
        relief_weights=args.relief_weights if real else None,
        relief_source=getattr(args, "relief", "net"),
        relief_amount=getattr(args, "relief_amount", None),
        focus=focus,
        amounts=ctrl.amount,
        keep_background=getattr(args, "keep_background", False),
        own_motion=own,
    )
    if getattr(args, "contour_weights", None) is not None:
        log["contour"] = args.contour_weights.parent.name
    if getattr(args, "update_weights", None) is not None:
        log["update"] = args.update_weights.parent.name
    log["border_repair"] = not getattr(args, "raw_borders", False)
    log["refine"] = bool(getattr(args, "refine", False))
    log["keep_background"] = bool(getattr(args, "keep_background", False))
    if getattr(args, "static_refine", False):
        from src.ff_alpha import distance as signed_distance
        from src.ff_joint_motion import refine_clip
        from src.ff_video_models import load_raft

        built_list = list(scenes)
        raw_scenes = [sc for _, sc in built_list]
        raft = load_raft(args.raft_checkpoint)
        refined_scenes, sr_log = refine_clip(
            raw_scenes, rgb, ctrl.masks, UNIT_RADIUS, raft,
            use_held=getattr(args, "static_refine_held", False),
        )
        log["static_refine"] = sr_log
        print("static cross-frame refine:", "used" if sr_log["used"] else "not used",
              f"({len(sr_log['accepted_keyframes'])}/{sr_log['total_keyframes']} keyframes)", flush=True)
        if real and sr_log["used"] and focus is not None:
            from src.ff_focus import Focus
            from src.ff_query_flow import raw_flow

            focus_new = Focus(focus.click)
            h_sc, w_sc = refined_scenes[0].d.shape[-2:]
            rgb_sc = (
                rgb
                if rgb.shape[1] == h_sc and rgb.shape[2] == w_sc
                else np.stack([cv2.resize(im, (w_sc, h_sc), interpolation=cv2.INTER_AREA) for im in rgb])
            )
            for j_idx, sc_ref in enumerate(refined_scenes):
                m_sc = cv2.resize(ctrl.masks[j_idx].astype("u1"), (w_sc, h_sc), interpolation=cv2.INTER_NEAREST_EXACT) > 0
                d_field = torch.as_tensor(signed_distance(m_sc).clip(-120, 120), device="cuda")[None, None].float()
                fl_step = raw_flow(*raft, rgb_sc[j_idx], rgb_sc[j_idx - 1 : j_idx], pairs=1)[0] if j_idx > 0 else None
                focus_new.observe(sc_ref, d_field, fl_step)
            focus = focus_new
        scenes = ((j_idx, sc_ref) for (j_idx, _), sc_ref in zip(built_list, refined_scenes))
    if real:
        from src.ff_focus import in_focus

        # depth of the chosen part in the subject's gauge (mean 1, scenery 0), and what is left of its blur in pixels
        log["focus_depth"], log["focus_blur"] = [], []
        scenes = in_focus(scenes, focus, lambda: None if step is None else step.current)
    else:
        scenes = ((j, scene, None if step is None else step.current, 1.0) for j, scene in scenes)
    # Optional repairs were built for one set of rays shared by all apertures.
    lenses = [disk if step is not None else pupil(rays(args.samples, v), 1.0, device="cuda", dtype=torch.float32, scheme="split") for v in args.scales]
    log["samples"] = [len(v) for v in lenses]
    for j, scene, patch, depth in scenes:
        if own is not None and "own_motion" not in log:
            log["own_motion"] = own["log"]
            print("relief from own motion:", "used" if own["log"]["used"] else "not used", flush=True)
        if step is not None:
            step.current = patch  # a scene may have waited for the frames after it
        if scene.blocker_axes is not None:
            log["motion_cover"]["active_zero_based"].append(j)
        amount = float(ctrl.amount[j])
        if real:
            amount = 1 - (1 - amount) * depth
            log["focus_depth"].append(round(depth, 4))
            log["focus_blur"].append(round(UNIT_RADIUS * abs(focus.found[j] - depth), 3))
        if step is not None and step.current is not None:
            log["depth_steps"]["active_zero_based"].append(j)
        replacement = None if surface_video is None else surface_video.scene
        if getattr(args,"cross_step",None):
            step.complete(scene,replacement)
            if step.other is not None:log["cross_step"]["active_zero_based"].append(j)
        if j in args.snapshot and replacement is None:
            path = args.dest / f"scene-{j:05}.npz"
            row = snapshot(path, scene, amount)
            if step is not None and step.current is not None:
                companion = args.dest / f"step-{j:05}.npz"
                store_patch(companion, step.current)
                row["step_file"] = companion.name
            log.setdefault("scenes", []).append(row)
        if replacement is not None:
            frames_out = surface_shots(args, disk, j, replacement, amount, log, step)
        else:
            frames_out = [
                decode(scene, amount, lens, "adaptive", True, radius=UNIT_RADIUS * scale)
                for scale, lens in zip(args.scales, lenses, strict=True)
            ]
        if getattr(args,"cross_step",None) and step.other is not None and j in args.snapshot:
            extra=args.dest/f"cross-{j:05}.npz"
            store_patch(extra,step.other)
            log["scenes"][-1]["cross_file"]=extra.name
        if step is not None:
            frames_out = [
                step.render(value, UNIT_RADIUS * scale, 1.0 - amount)
                for value, scale in zip(frames_out, args.scales, strict=True)
            ]
        yield frames_out


def compare_atb(args, rgb, ctrl, disk, log):
    """Run the official single-step ATB worker with this exact predicted control."""
    split = ctrl[2]
    focus = ctrl[5]
    with TemporaryDirectory(dir=args.dest) as folder:
        root = Path(folder)
        # Preserve decoded RGB and the ordering for folders and movies alike.
        inp = root / "input"
        inp.mkdir()
        for j, image in enumerate(rgb, 1):
            if not cv2.imwrite(
                str(inp / f"{j:05}.png"), image[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
            ):
                raise OSError(inp)
        np.savez(root / "camera.npz", q=split, focus=focus)
        torch.cuda.empty_cache()
        subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv"], check=True
        )
        subprocess.run(
            [str(args.atb_python), "-m", "route3_ff_query.atb", "--camera", str(root)], check=True
        )
        log["worker"] = json.loads((root / "method.json").read_text())
        results = np.load(root / "prediction.npy", allow_pickle=False)
        if len(results) != len(rgb):
            raise ValueError("Incomplete ATB output")
        for frame in results:
            yield [frame]


def ordered(args, rgb, ctrl, disk, log):
    from src.ff_optical_gs import display
    from src.ff_ordered_query import LayerQuery, render_stack, witnesses
    from src.ff_ordered_video import stratify

    from .planes import estimate, ranks
    from .project import register

    given = args.engine == "given"
    if given:
        with np.load(args.prepared, allow_pickle=False) as z:
            q, focus, k = z["q"], z["focus"], float(z["K"].item())
        if (
            q.shape != rgb.shape[:3]
            or q.dtype != np.uint8
            or focus.shape != (len(rgb),)
            or not np.isfinite(focus).all()
        ):
            raise ValueError("The given stack expects q [T,576,1024] uint8 and focus [T]")
        if not np.isfinite(k) or k < 0:
            raise ValueError(k)
        idx, d = ranks(q)
        log.update({"focus": focus.tolist(), "K": k})
    else:
        _, tracklets, profile, near, end, focus, _, _ = ctrl
        q = np.stack([resize(v) for v in profile])
        masks = np.stack(
            [
                cv2.resize(v.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
                for v in tracklets
            ]
        )
        idx, levels, subject = stratify(q, masks, end, near[0])
        d = np.tile(levels, (len(q), 1))
        k = RADIUS * 0.8
        log.update({"levels": levels.tolist(), "subject": subject})
    net = restore(LayerQuery(), file(args, "ordered" if given else "light"))
    motion = estimate(rgb, idx, d)
    for j, x in enumerate(rgb):
        ids, reg = register(j, len(rgb), motion)
        colors = torch.as_tensor(rgb[ids], device="cuda").permute(0, 3, 1, 2).float() / 255
        bank = witnesses(colors, torch.as_tensor(idx[ids], device="cuda"), colors.new_tensor(reg))
        src = torch.as_tensor(x, device="cuda").permute(2, 0, 1).float() / 255
        planes = src.new_tensor(d[j])
        pred = net(
            src,
            torch.as_tensor(idx[j], device="cuda", dtype=torch.long),
            planes,
            bank,
            linear=not given,
            preserve=args.preserve,
        )
        out = []
        for scale in args.scales:
            image = render_stack(
                pred,
                planes,
                planes.new_tensor(float(focus[j])),
                planes.new_tensor(k * scale),
                disk,
                method="adaptive",
                chunk=8,
                truncate=given,
            )
            if not torch.isfinite(image).all():
                raise FloatingPointError(j)
            if not given:
                image = display(image)
            out.append((image.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())
        yield out


@torch.inference_mode()
def run(args):
    tic = time.monotonic()
    surfaces = getattr(args, "surface_mode", None)
    if getattr(args, "steady_near", False):
        if args.engine != "motion" or surfaces == "full":
            raise ValueError("--steady-near uses the motion engine and the detected near sheet")
        if args.cover_weights is None:
            args.cover_weights = args.surface_weights / "motion_gs.pt"
    if surfaces is not None:
        if args.engine != "motion":
            raise ValueError("Ordered surfaces require the motion engine")
        if surfaces == "full" and (args.repair_edges or args.step_weights or args.separate_occluder):
            raise ValueError("Use local mode with existing edge repairs")
        for name in ("order.pt", "signed.pt"):
            require_file(args.surface_weights / name)
        if args.cover_weights is None:
            args.cover_weights = args.surface_weights / "motion_gs.pt"
    if args.dest.exists():
        raise FileExistsError("Choose a new output directory")
    if args.engine == "given" and args.prepared is None:
        raise ValueError("Discrete comparison needs --prepared")
    if args.engine == "motion" and args.preserve:
        raise ValueError("--preserve is for ordered layers")
    if not all(0 <= v <= 4 for v in args.scales) or len(set(args.scales)) != len(args.scales):
        raise ValueError("Provide unique finite aperture multipliers in [0,4]")
    if args.engine == "given":
        raw = []
        for bgr, fps in frames(args.source):
            if bgr.shape[:2] != (576, 1024):
                raise ValueError("Given-disparity RGB inputs must use the original 1024x576 sensor")
            raw.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if args.limit and len(raw) == args.limit:
                break
        if len(raw) < 5:
            raise ValueError("At least five frames required")
        original = raw[0].shape
        image = np.stack(raw)
        roi = (0, 0, 1280, 720)
    else:
        # The other engines were built for wide pictures only.
        image, fps, original, roi = read_clip(args.source, args.limit, upright=args.engine == "motion" and surfaces is None)
    if args.snapshot and (
        args.engine != "motion" or min(args.snapshot) < 0 or max(args.snapshot) >= len(image)
    ):
        raise ValueError("Supply existing zero-based motion frame indices")
    if args.align_windows and not 17 <= len(image) <= 28:
        raise ValueError("Alignment is a two-window diagnostic for 17 to 28 frames")
    # Fail before running the depth/segmentation front end. The near layer is conditional.
    if args.engine == "motion":
        if surfaces != "full":
            file(args, "motion")
            file(args, "plate")
        if args.cover_weights is not None:
            require_file(args.cover_weights)
        if getattr(args, "step_weights", None) is not None:
            for folder in ("oriented", "verify"):
                require_file(args.step_weights / folder / "head.pt")
    elif args.engine in ("given", "adaptive"):
        file(args, "ordered" if args.engine == "given" else "light")
    args.dest.mkdir(parents=True)
    log = {
        "engine": args.engine,
        "samples": None if args.engine == "atb" else args.samples or 32,
        "original_hwc": original,
        "frames": len(image),
        "fps": args.fps or fps,
        "scales": args.scales,
        "preserve": args.preserve,
        "window_alignment": args.align_windows,
        "reuse_flow": args.reuse_flow or args.compact_flow,
        "compact_flow": args.compact_flow,
        "roi_720": roi,
    }
    surface_video = None
    if args.engine == "given":
        ctrl = None
    else:
        ctrl = controls(args, image, roi)
        log.update(ctrl.metadata)
        if surfaces is not None:
            from src.ff_surface_video import SurfaceVideo

            surface_video = SurfaceVideo(args.surface_weights, image, ctrl.disparity, ctrl.masks,
                                         local=surfaces == "local", guard=args.surface_guard or "vacant")
            log["surfaces"] = dict(mode=surfaces, weights=args.surface_weights.name,
                                   cull=bool(getattr(args, "cull_transparent", False)),
                                   guard=surface_video.guard if surface_video.local else None,
                                   active_zero_based=surface_video.active)
        if args.engine != "atb":
            image = np.stack([resize(x) for x in image])
    disk = (
        None
        if args.engine == "atb"
        else pupil(args.samples or 32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    )
    source = {"motion": motion, "atb": compare_atb, "given": ordered, "adaptive": ordered}[args.engine]
    x, y, w, h = [round(z * 0.8) for z in roi]
    log["frame_wh"] = [w, h]
    log["input_seconds"] = time.monotonic() - tic
    log["closed_max"] = 0 if 0 in args.scales else None
    print("prepared", len(image), w, h, round(log["input_seconds"], 2), flush=True)
    with ExitStack() as stack:
        writers = []
        for index in range(len(args.scales)):
            name = f"take-{index:02}"
            (args.dest / name).mkdir()
            video = writer(args.dest / (name + ".mp4"), float(log["fps"]))
            stack.callback(video.close)
            writers.append(video)
        options = {"surface_video": surface_video} if surface_video is not None else {}
        for i, outputs in enumerate(source(args, image, ctrl, disk, log, **options)):
            for index, frame in enumerate(outputs):
                if args.scales[index] == 0:
                    delta = int(cv2.absdiff(frame, image[i]).max())
                    if delta:
                        raise ValueError(("Closed pupil mismatch", i, delta))
                write_frame(args.dest, index, i, frame, (x, y, w, h), writers[index])
            if (i + 1) % 10 == 0:
                print(i + 1, round(time.monotonic() - tic, 2), flush=True)
    log["elapsed"] = time.monotonic() - tic
    log["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    log["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    dump(args.dest / "run.json", log)
    print("completed", len(image), round(log["elapsed"], 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, nargs="?")
    p.add_argument("dest", type=Path, nargs="?")
    p.add_argument("--engine", choices=["motion", "adaptive", "given", "atb"], default="motion")
    add_paths(p)
    p.add_argument("--prior", choices=["dp", "dpS", "dpB", "dpL", "vda"], default="dpL",
                   help="Depth network: Depth Pro 2 L (default), H (dp), B or S, or Video Depth Anything. Weights of H and B are separate downloads")
    p.add_argument(
        "--point",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        help="Normalized subject position, automatic by default",
    )
    p.add_argument(
        "--subject",
        choices=["motion", "semantic", "multiple", "conservative", "linked"],
        default="linked",
        help="Automatic point strategy, linked by default. Semantic uses frozen DINOv2-S/14 and motion. Multiple covers its leading connected component",
    )
    p.add_argument("--prepared", type=Path, help="q + masks on 1280x720, or q + focus + K for given")
    p.add_argument("--cover-weights", type=Path, help="Optional motion_gs EMA for a moving foreground occluder")
    p.add_argument("--steady-near", action="store_true",
                   help="Offline temporal calibration of interrupted foreground occluders (experimental)")
    p.add_argument("--brief-near", action="store_true",
                   help="Also test one- or two-frame detections verified on both sides (implies --steady-near)")
    p.add_argument("--surface-mode", choices=("local", "full"),
                   help="Opt-in four-layer Gaussians, as local corrections or a standalone reconstruction")
    p.add_argument("--cull-transparent", action="store_true",
                   help="Skip inactive Gaussian neighborhoods when projecting a four-layer scene")
    p.add_argument("--surface-guard", choices=("none","depth","vacant","ordered","front"),
                   help="none, depth, vacant (default), ordered (also fix depth inversion), front (also require agreement on a nearer surface)")
    p.add_argument("--surface-weights", type=Path, default=PORTABLE.parent / "surfaces-20261223",
                   help="Directory containing order.pt, signed.pt and motion_gs.pt")
    sep=p.add_mutually_exclusive_group()
    sep.add_argument("--separate-occluder", action="store_true",
                   help="Estimate local foreground coverage and the color behind an accepted motion occluder")
    sep.add_argument("--separate-exterior",action="store_true",
                     help="Apply the two-material color correction away from subject support only")
    p.add_argument("--open-gaps", action=argparse.BooleanOptionalAction, default=True,
                   help="Keep openings in the tracked subject, such as a wheel, consistent over the clip")
    p.add_argument("--refine", action=argparse.BooleanOptionalAction,
                   help="Keep the subject's rim out of the occluder layer, and return background swallowed by the mask")
    p.add_argument("--update-weights", type=Path,
                   help="Research: correct opacity and the scenery behind the rim from neighbouring frames, for example models/ours/update/neighbours-20261226/update.pt. Needs --refine")
    p.add_argument("--contour-weights", type=Path,
                   help="Research: revise both surfaces at the silhouette together, for example models/ours/contour/*/contour.pt. Needs --refine")
    p.add_argument("--keep-background", action="store_true",
                   help="Research: also offer background kept as Gaussians over the whole clip, for scenery hidden longer than twelve frames")
    p.add_argument("--raw-borders", action="store_true",
                   help="Skip the default clean-up of backing colours and depth steps")
    p.add_argument("--repair-edges", action="store_true",
                   help="Suppress unsupported foreground detail using depth and distinct donor times")
    p.add_argument("--step-weights", type=Path,
                   help="Enable motion-confirmed background depth steps using this experiment directory")
    p.add_argument("--cross-step",choices=("net","review","shared","motion"),
                   help="Experiment with depth jumps straddling the subject. Requires --step-weights.")
    p.add_argument(
        "--align-windows",
        action="store_true",
        help="Experimental DP2 scale alignment of two windows (17 to 28 frames)",
    )
    p.add_argument(
        "--fallback-vda",
        action="store_true",
        help="Experimental DP2-L clip-level fallback when the selected subject defocus exceeds one input pixel",
    )
    p.add_argument(
        "--reuse-flow",
        action="store_true",
        help="Reuse reciprocal motion fields when two frames query one another",
    )
    p.add_argument(
        "--compact-flow",
        action="store_true",
        help="Reuse reciprocal fields and assemble only the two requested slots per source",
    )
    p.add_argument("--scales", nargs="+", type=float, default=[1.0])
    p.add_argument("--lens", choices=["real", "sharp"], default="real",
                   help="real: the subject has depth of its own, with the focus on its near part or on --point, which is followed through the clip. sharp: all of it stays in focus, as before 2026-12-26")
    p.add_argument("--focus", type=float, nargs=2, metavar=("X", "Y"),
                   help="Part of the subject to focus on, normalized position on the first frame. Default: --point, else the near part. The subject stays the same, but what is clicked right beside it joins it, a rider for example")
    p.add_argument("--separate-focus", action="store_true",
                   help="Track an out-of-mask --focus click as a separate SAM 2 object and gate joining across frames, preventing single-object memory collapse")
    p.add_argument("--relief", choices=["net", "prior"], default="net",
                   help="Depth of the subject itself. net: a network's version of what the depth prior shows. prior: the prior as it is, closer to true apertures with Depth Pro 2 L")
    p.add_argument("--relief-amount", type=float, help="Share of that relief to use, by default 0.7 for net and 1 for prior")
    p.add_argument("--relief-weights", type=Path, default=ROOT / "models/ours/relief/soft17-20261224/relief.pt")
    p.add_argument("--own-motion", action="store_true",
                   help="Research: a subject that moves as one piece, such as a car, takes its relief from that motion. Checked on frames kept aside, otherwise nothing changes. Adds about 6 seconds for every fourth frame")
    p.add_argument("--static-refine", action="store_true",
                   help="Research: opt-in aperture-aware cross-frame depth refinement for static subjects under a moving camera (keyframes + geometric credibility doubt<=0.2 + bidirectional carry; rejected clips fall back to net70 unchanged)")
    p.add_argument("--static-refine-held", action="store_true",
                   help="With --static-refine, additionally require held-out view mismatch drop <= 0.95 per keyframe")
    p.add_argument("--rigid-parts", action="store_true",
                   help="Research: with --own-motion, try the largest part that moves as one piece where the subject as a whole does not, the body of a walking animal")
    p.add_argument("--hold", choices=["near", "far"])
    p.add_argument("--sweep", type=int, nargs=2, metavar=("FIRST", "LAST"))
    p.add_argument("--limit", type=int)
    p.add_argument("--fps", type=float)
    p.add_argument("--preserve", action="store_true", help="Protect colours behind the measured layer")
    p.add_argument(
        "--snapshot",
        type=int,
        nargs="+",
        default=[],
        help="Export local Gaussian scenes at zero-based frame indices before refocusing",
    )
    p.add_argument("--samples", type=int, help="Rays through the aperture. Default: 32 at the nominal strength, more for wider apertures")
    args = p.parse_args()
    if args.brief_near:
        args.steady_near = True
    if args.refine is None:
        args.refine = not args.raw_borders
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        p.error("Select one CUDA device explicitly")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if not args.source or not args.dest:
        p.error("Select source and destination")
    if args.engine == "atb" and (args.scales != [1.0] or args.samples not in (None, 32) or args.preserve):
        p.error("The matched ATB comparison uses only the original strength, without per-ray options")
    if args.engine == "given" and (args.sweep or args.hold or args.point):
        p.error("Given input provides its own controls")
    if args.align_windows and (args.prepared or args.engine == "given" or args.prior == "vda"):
        p.error("Window alignment requires an RGB Depth Pro 2 prior")
    if args.fallback_vda and (
        args.prepared or args.engine != "motion" or args.prior != "dpL" or args.align_windows
    ):
        p.error("The fallback trial uses the original DP2-L windows, unprepared RGB and motion Query")
    if (args.reuse_flow or args.compact_flow) and args.engine != "motion":
        p.error("Reciprocal flow reuse requires the motion engine")
    if args.cover_weights is not None and args.engine != "motion":
        p.error("The optional occluding surface applies only to the motion engine")
    if args.surface_mode and args.engine != "motion":
        p.error("--surface-mode requires the motion engine")
    if args.cull_transparent and args.surface_mode is None:
        p.error("--cull-transparent requires --surface-mode")
    if args.surface_guard and args.surface_mode != "local":
        p.error("--surface-guard applies only to --surface-mode local")
    if args.separate_exterior:
        args.separate_occluder=True
    if args.surface_mode == "full" and (args.step_weights or args.repair_edges or args.separate_occluder):
        p.error("Existing edge corrections require --surface-mode local")
    if args.steady_near and (args.engine != "motion" or args.surface_mode == "full"):
        p.error("--steady-near requires the motion engine without full-frame replacement")
    if args.separate_occluder and args.cover_weights is None and args.surface_mode is None and not args.steady_near:
        p.error("Occluder color separation requires --cover-weights")
    if args.repair_edges and args.engine != "motion":
        p.error("--repair-edges requires the motion engine")
    if args.step_weights is not None and args.engine != "motion":
        p.error("--step-weights requires the motion engine")
    if args.cross_step and args.step_weights is None:
        p.error("--cross-step requires --step-weights")
    if args.keep_background and args.engine != "motion":
        p.error("--keep-background requires the motion engine")
    if args.hold and args.sweep:
        p.error("Use one focus trajectory")
    if args.contour_weights is not None and (not args.refine or args.raw_borders):
        p.error("--contour-weights works on the scene of --refine with clean borders")
    if args.update_weights is not None and (not args.refine or args.raw_borders):
        p.error("--update-weights works on the scene of --refine with clean borders")
    if args.engine != "motion" or args.surface_mode or args.cross_step:
        args.lens = "sharp"  # these were built for a flat subject
    if args.focus and args.lens == "sharp":
        p.error("--focus needs --lens real, all of a flat subject is in focus")
    if args.relief_amount is not None and not 0 <= args.relief_amount <= 2:
        p.error("Provide a share of the relief between 0 and 2")
    if args.rigid_parts and not args.own_motion:
        p.error("--rigid-parts belongs to --own-motion")
    if args.own_motion and args.lens == "sharp":
        p.error("--own-motion needs --lens real, a flat subject has no relief")
    if args.static_refine and args.engine != "motion":
        p.error("--static-refine applies only to the motion engine")
    if args.static_refine_held and not args.static_refine:
        p.error("--static-refine-held belongs to --static-refine")
    if args.prepared and args.point:
        p.error("Choose cached controls or a point")
    if args.limit is not None and args.limit < 5:
        p.error("At least five frames are required")
    if args.samples is not None and (not 1 <= args.samples <= 256 or (args.samples > 1 and args.samples % 2)):
        p.error("Use one sample or an even number of samples up to 256")
    if args.fps is not None and not 0 < args.fps <= 240:
        p.error("Provide a positive output frame rate, up to 240")
    run(args)
