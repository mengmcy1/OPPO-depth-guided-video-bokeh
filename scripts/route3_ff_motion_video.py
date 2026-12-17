"""Run the research 3DGS + VDA variants on a video or RGB directory.

Example from the project root, using the route3 environment:
  CUDA_VISIBLE_DEVICES=0 python scripts/route3_ff_motion_video.py outputs/clip-a \
    --source clip.mp4 --point .4 .66 --version R1 --limit 25
  CUDA_VISIBLE_DEVICES=0 python scripts/route3_ff_motion_video.py outputs/clip-b \
    --reuse outputs/clip-a --version A

Consecutive input files are sorted by name. A positive normalized (x,y)
click in the first frame defines the subject. Repeat --also-point X Y to
track another object in the same focal group. All selected objects share
a single focus estimated from their mask union. With --focus-first only
the first object sets the focus, the others still receive contour protection.
Use objects at a similar distance, such as a rider and their bicycle.
A is the original rendering,
R1 learns local defocus changes, R2 separates shutter layers, R2J uses
R1 for occluders and R3 permits supported local defocus in motion. Use
--neighbor-background with R3 to test additional background observations.
--geometry local uses a virtual camera and normalized VDA disparity,
without estimating poses, DA3 or the low-resolution multi-view network.
The reusable input cache contains RGB, tracks and disparity. The da3
path also saves its geometry. Use --no-cache for a video-only run.
For local video files without neighbor transfer, --no-cache decodes
the source again for tracking, depth and rendering, without staging
full-resolution PNG files. Keep the source unchanged until completion.
--pupil disk --samples 32 uses the same fixed disk quadrature on both layers.
--pupil split also shares the antialias filter between the source and sensor.
--preset local32 selects R3, the retrained local rim, split disk, deferred
VDA, GPU controls and pruning. Use local96 for the quality comparison.
For local fixed focus, --guard-steps checks disconnected colour-based
depth changes and integrates untracked edge pixels. --filter-plate
prefilters the shutter background before the pupil sum. Both are opt-in.
For a video-only run, add --no-cache explicitly:
  python scripts/route3_ff_motion_video.py NEW_DIR --source VIDEO --point .4 .66 --preset local32 --no-cache

The equivalent full 2026-12-17 invocation is
  python scripts/route3_ff_motion_video.py NEW_DIR --source VIDEO --point .4 .66 \\
    --version R3 --geometry local --defer-vda --pupil split --samples 32 \\
    --r1 outputs/route3-ff-camera-2026-12-17/matched/net.pt --gpu-controls --prune --compact-splat --active-windows --no-cache
--defer-vda delays high-resolution skip features until after temporal attention.
--active-windows reuses preprocessed keyframes and omits only windows whose
outputs have zero weight. Kept windows always contain all 32 inputs.
--background-radius specifies a typical far-side radius in output pixels at
f/1.4. The clip-wide multiplier is capped at 2x. The f-number still applies.
For a fixed-focus shot with a nearby obstruction, optionally try
--preset local32 --near-response angular. This measures light at the
inner and outer pupil on the existing rays. The spatial control uses only
the conventional images. Both use the same shot-level test for an occluder.
Neither mode changes the focus or copies colour from adjacent frames.

To aim for a total blur instead of adding the full requested blur again,
optionally pass --input-aperture-ratio 0.5 if the source has half the
desired blur radius. 0 keeps normal rendering. 1 returns the source.
Use auto to estimate one ratio per fixed-focus shot. This approximation
cannot recover lost detail. Motion and existing soft texture can bias it.
For optional two-render blending at depth transitions use --aperture-edges.
Use --aperture-edges single to vary the local control in one pass. Both edge
options imply auto if a ratio is omitted. Each exposure uses --samples
points. The default does not compensate. Do not combine with --rack-focus.

Optional focus pull (uses a separate two-surface lens, not the single-focus rim model):
  python scripts/route3_ff_motion_video.py NEW_DIR --reuse CACHE --rack-focus 8 32 --rack-radius 8
--rack-focus takes the 1-based subject and background frame numbers.
Reverse their order for a pull toward the subject. Use --rack-target
to choose the farther normalized disparity (default: median behind the track).
--rack-radius specifies the distance between the focal planes in output
pixels at f/1.4. Without it the estimated disparity sets the strength.
--rack-flat with a radius treats everything outside the subject as one
background plane. Use only on suitable portrait clips. With --no-cache
this also skips video depth inference. The rack path uses the preset's
sampling pattern and count, with source prefiltering on both surfaces.
Use --rack-occluder auto for a clip-wide check for intervening objects.
Use learned to force a third layer or depth to test thresholding alone.
The experimental tracked option also applies a clip-wide support decision.
It can refine persistent thin occluders selected by the auto gate, using a
second, independent pass over the same unmodified RGB input. Fast-moving
or interrupted components can fail to associate. Use moving for the
additional centroid-based translation check between unmatched components.
This only affects association. It uses the same weights as tracked.
These options require a depth profile. The default remains two surfaces.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

# The command-line invocation and its VDA worker may run outside an
# editable install, with only the scripts directory on sys.path.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from route3_ff_atb import put
from route3_ff_video import (
    DEFAULT,
    ROOT,
    estimate,
    extract,
    frames,
    from_cache,
    letters,
)

VERSIONS = {"A": "base", "R1": "low", "R2": "shutter", "R2J": "joint", "R3": "adaptive"}
RUN = ROOT / "outputs/route3-ff-motion-2026-12-17"


def load(path):
    return json.loads((path / "clip.json").read_text())


def controls(args):
    # VDA is isolated so that its weights and allocations leave with the process.
    import torch
    from route3_ff_motion.movie_inputs import estimate_depth
    from route3_v2data_bokeh_dev15_video import load_video_depth_model

    if (args.output / "input/controls.npz").exists():
        raise FileExistsError("VDA controls already exist")
    net, revision = load_video_depth_model()
    if args.defer_vda:
        from src.ff_video_memory import defer_high_resolution

        defer_high_resolution(net)
    clip = load(args.output)
    with torch.inference_mode():
        estimate_depth(
            args.output,
            net,
            revision,
            clip["count"],
            compressed=clip.get("geometry") == "local",
            rgb_stream=sys.stdin.buffer if clip.get("reopen_video") else None,
            active_windows=args.active_windows,
        )


@contextmanager
def transient_input(output):
    """Release only the current run's scratch area on an ordinary SIGTERM."""
    import signal

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.getsignal(signal.SIGTERM)
    if previous == signal.SIG_DFL:
        signal.signal(signal.SIGTERM, terminate)
    try:
        with tempfile.TemporaryDirectory(dir=output, prefix="work-") as name:
            yield Path(name)
    finally:
        if previous == signal.SIG_DFL:
            signal.signal(signal.SIGTERM, previous)


def video_images(path, count, shape):
    """Decode sequentially in the parent, keeping color order and resize consistent."""
    stream = frames(path)
    try:
        for i in range(count):
            pair = next(stream, None)
            if pair is None:
                raise ValueError(f"Video ended before frame {i + 1}")
            yield cv2.resize(pair[0], shape, interpolation=cv2.INTER_AREA)
    finally:
        stream.close()


def prepare_local(args):
    """Retain RGB only for reusable caches, image folders or random access."""
    from route3_ff_video import image_paths

    from src.ff_detail import output_shape

    originals = image_paths(args.video) if args.no_cache and args.video.is_dir() else None
    reopen = args.no_cache and args.video.is_file() and not args.neighbor_background
    folder = args.output / "input"
    folder.mkdir()
    roi = None
    n = 0
    for i, (img, fps) in enumerate(frames(args.video)):
        if args.limit is not None and n >= args.limit:
            break
        _, current = letters(img)
        if roi is None:
            roi = current
            shape = output_shape(roi, args.long_side)
            rate = args.fps or fps
        if current != roi or max(img.shape[:2]) < max(shape):
            raise ValueError("Check the aspect ratio and requested render size")
        if reopen:
            n += 1
            continue
        target = folder / f"{i + 1:05}.png"
        if originals is not None and img.shape[:2] == shape[::-1] and originals[i].suffix.lower() == ".png":
            # Only temporary inputs may point to the source. A reusable cache is self-contained.
            target.symlink_to(originals[i].resolve(strict=True))
        else:
            x = cv2.resize(img, shape, interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(target), x, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
                raise OSError("Cannot write RGB frame")
        n += 1
    if n < 3:
        raise ValueError("Supply at least three frames")
    put(
        args.output / "clip.json",
        {"count": n, "roi": roi, "fps": rate, "geometry": "local", "reopen_video": reopen},
    )


def geometry(args):
    import torch
    from route3_ff_track import subject_track

    from src.ff_detail import output_shape

    root = args.output
    clip = load(root)
    n = clip["count"]
    w, h = output_shape(clip["roi"], args.long_side)
    if args.rack_focus:
        from route3_ff_motion.rack_video import validate_clip

        validate_clip(args, n, w, h)
    frames_out = root / "input"
    local = args.geometry == "local"
    if not local:
        frames_out.mkdir()

    def sequence():
        if clip.get("reopen_video"):
            for img in video_images(args.video, n, (w, h)):
                yield img, clip["fps"]
            return
        if local:
            for i in range(n):
                img = cv2.imread(str(frames_out / f"{i + 1:05}.png"))
                if img is None or img.shape[:2] != (h, w):
                    raise ValueError("Invalid working RGB")
                yield img, clip["fps"]
            return
        for i, (image, fps) in enumerate(frames(args.video)):
            if i >= n:
                break
            if max(image.shape[:2]) < max(w, h):
                raise ValueError("Choose a render long side no larger than the input")
            bgr = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(frames_out / f"{i + 1:05}.png"), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
                raise OSError("Cannot write frames")
            yield bgr, fps

    from src.ff_subject import SubjectSelection

    choice = SubjectSelection(args.point, whole=True) if args.whole_subject else None
    extra = [(p, SubjectSelection(p, whole=True) if args.whole_subject else None) for p in args.also_point]
    primary = {} if args.focus_first else None
    with ExitStack() as resources:
        track_dir = root / "sam-source"
        if local:
            track_dir = (
                Path(resources.enter_context(tempfile.TemporaryDirectory(dir=root, prefix="sam-"))) / "frames"
            )
        mask = subject_track(
            root,
            clip,
            args.point,
            args.sam,
            track_dir,
            sequence(),
            (w, h),
            selection=choice,
            additional=extra,
            primary=primary,
        )
    if choice is not None:
        info = dict(choice.info)
        if extra:
            info["additional"] = [policy.info for _, policy in extra]
        put(root / "selection.json", info)
    masks = np.stack([mask[i] for i in range(n)])
    if not masks.any():
        raise ValueError("No subject was located at the selected point")
    tracks = {"masks": masks}
    if primary is not None:
        tracks["focus_masks"] = np.stack([primary[i] for i in range(n)])
        if not tracks["focus_masks"].any():
            raise ValueError("No subject was located at the primary point")
    np.savez_compressed(root / "track.npz", **tracks)
    del masks, mask, tracks, primary
    torch.cuda.empty_cache()
    if args.no_cache and args.rack_flat:
        return
    vda_cmd = [str(args.vda_python), str(Path(__file__).resolve()), str(root), "--vda-worker"]
    if args.defer_vda:
        vda_cmd.append("--defer-vda")
    if args.active_windows:
        vda_cmd.append("--active-windows")
    if clip.get("reopen_video"):
        # The external VDA environment need not use the same OpenCV build.
        # Feed it the exact RGB pixels used by tracking and the renderer.
        with subprocess.Popen(vda_cmd, stdin=subprocess.PIPE) as worker:
            with worker.stdin:
                for bgr in video_images(args.video, n, (w, h)):
                    worker.stdin.write(np.ascontiguousarray(bgr[..., ::-1]))
            if worker.wait():
                raise subprocess.CalledProcessError(worker.returncode, vda_cmd)
    else:
        subprocess.run(vda_cmd, check=True)
    if local:
        return
    for i, _, _ in estimate(root, args.layers):
        if (i + 1) % 10 == 0:
            print("Geometry", i + 1, "/", n, flush=True)
    if i + 1 != n:
        raise RuntimeError("Incomplete geometry")


def neighbors(root, masks, pool):
    """Prepare at most three observations ahead on CPU while CUDA renders."""
    from src.ff_alpha import distance
    from src.ff_reveal import best_view

    n = len(masks)

    @lru_cache(11)
    def rgb(i):
        im = cv2.imread(str(root / f"input/{i + 1:05d}.png"))
        if im is None or im.shape[:2] != masks.shape[1:]:
            raise ValueError("Invalid source during background transfer")
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    @lru_cache(11)
    def dist(i):
        return distance(masks[i]).clip(-120, 120)

    jobs = {}
    for i in range(n):
        for j in range(i, min(n, i + 3)):
            if j not in jobs:
                jobs[j] = pool.submit(best_view, j, n, rgb, dist)
        yield jobs.pop(i).result()


def render(args):
    import torch
    from route3_ff_controlled import RADIUS
    from route3_ff_motion.render import Render
    from route3_ff_visuals import writer

    root = args.reuse or getattr(args, "input_root", args.output)
    clip = load(root)
    if args.rack_focus:
        from route3_ff_motion.rack_video import render as render_rack

        return render_rack(args, root, clip, video_images)
    n = clip["count"]
    with np.load(root / "track.npz") as z:
        masks = z["masks"]
    with np.load(root / "input/controls.npz") as z:
        q = z["q"]
        focus = z["focus"]
    if (
        masks.dtype != bool
        or masks.shape != q.shape
        or q.dtype != np.uint8
        or len(masks) != n
        or focus.shape != (n,)
    ):
        raise ValueError("Incompatible cache")
    h, w = masks.shape[1:]
    from src.ff_subject import distance_at, pair

    distances = distance_at(masks)
    fps = args.fps or clip.get("fps", 24.0)
    arm = VERSIONS[args.version]
    stop = args.f_number
    strength = RADIUS * max(w, h) / 1280
    lens_setting = None
    if args.background_radius is not None:
        from src.ff_disparity import background_gain

        lens_setting = background_gain(q, focus, masks, strength, args.background_radius)
        strength *= lens_setting["gain"]
    compensation = {}
    edge_blend = None
    if args.input_aperture_ratio is not None:
        from route3_ff_motion.input_aperture import calibrate

        stop, compensation["input_aperture"] = calibrate(
            args, root, clip, q, focus, masks, strength, video_images
        )
        if args.aperture_edges:
            from route3_ff_motion.input_aperture import edge_radius, fuse_edges

            state = compensation["input_aperture"]
            radius = edge_radius(state, q, focus, masks, strength, lens_setting, args.f_number)
            edge_blend = args.aperture_edges if radius is not None else None
            state.update(edge_blend=edge_blend, edge_radius_px=radius, passes=2 if edge_blend == "dual" else 1)
            if edge_blend == "single":
                from src.ff_input_aperture import adjusted, discontinuity, single

                state["uniform_equivalent_f_number"] = state["applied_f_number"]
                state["applied_f_number"] = args.f_number
    weights = {"weights": args.r1, "shutter": args.r2, "alpha": args.alpha}
    transfer = args.neighbor_background and np.isfinite(stop)
    if transfer:
        weights["reveal"] = args.neighbor_weights
    response = None
    response_info = {}
    if args.near_response:
        from route3_ff_motion.render import restore

        from src.ff_aperture_response import Response
        from src.ff_rack_near import use_blocker

        supported, counts = use_blocker(q, masks, focus)
        if supported and np.isfinite(stop):
            response = restore(Response(args.near_response == "angular", normalize=True), args.response_weights)
        response_info["near_response"] = {
            "request": args.near_response,
            "active": response is not None,
            "crossing_cells": counts,
            "weights": str(args.response_weights) if response is not None else None,
        }
    net = Render(
        (root if args.no_cache else args.output) / "kernel",
        weights,
        (arm,),
        not args.no_fast,
        device_controls=args.gpu_controls,
        prune=args.prune,
        compact=args.compact_splat,
    )
    torch.cuda.reset_peak_memory_stats()
    if args.png:
        (args.output / "frames").mkdir()
    start = time.monotonic()
    with writer(args.output / "bokeh.mp4", fps) as film, ExitStack() as resources:
        video = None
        if clip.get("reopen_video"):
            video = video_images(args.video, n, (w, h))
            resources.callback(video.close)
        if transfer:
            sequence = neighbors(root, masks, resources.enter_context(ThreadPoolExecutor(max_workers=3)))
        inputs = from_cache(root, n) if args.geometry == "da3" else ((i, None, None) for i in range(n))
        for i, small, f in inputs:
            bgr = next(video) if video is not None else cv2.imread(str(root / f"input/{i + 1:05d}.png"))
            if bgr is None or bgr.shape[:2] != (h, w):
                raise ValueError("Invalid cached source")
            d = q[i].astype("f") / 255.0
            anchor = float(focus[i])
            frame_stop = stop
            if edge_blend == "single":
                frame_stop = args.f_number
                scale = 1.4 / frame_stop
                gate = discontinuity(
                    (d - anchor) * strength * scale, masks[i], radius, subject_limit=0.5 * scale
                )
                d = adjusted(d, anchor, state["used"], gate)
            frame = bgr, small, f, masks[i], d, anchor
            lens = dict(
                roi=clip["roi"],
                strength=strength,
                adjacent=pair(masks, i, distances) if arm == "adaptive" else None,
                observation=next(sequence) if transfer else None,
                samples=args.samples,
                scheme=args.pupil,
                response=response,
                guard_steps=args.guard_steps,
                filter_plate=args.filter_plate,
            )
            y = net(*frame, stop=frame_stop, **lens)[arm]
            if edge_blend == "single":
                y = single(bgr[:, :, ::-1], y, state["used"], gate)
            elif edge_blend == "dual":
                full = net(*frame, stop=args.f_number, **lens)[arm]
                y = fuse_edges(bgr[:, :, ::-1], full, y, d, anchor, masks[i], strength, args.f_number, state)
            if np.isinf(stop):
                np.testing.assert_array_equal(y, bgr[:, :, ::-1])
            if args.png and not cv2.imwrite(str(args.output / "frames" / f"{i + 1:05d}.png"), y[:, :, ::-1]):
                raise OSError("Cannot save output PNG")
            film.append_data(y)
            if (i + 1) % 10 == 0 or i + 1 == n:
                print("Rendered", i + 1, "/", n, flush=True)
    return {
        "render_and_encode_s": time.monotonic() - start,
        "peak_render_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "cuda_fallbacks": net.fast.fallbacks if net.fast else None,
        "compact_splat": net.fast.compact if net.fast else None,
        "dense_retries": net.fast.dense_retries if net.fast else None,
        "fps": fps,
        "count": n,
        "shape": [w, h],
        "f_number": "closed" if np.isinf(args.f_number) else args.f_number,
        "version": args.version,
        "preset": args.preset,
        "geometry": args.geometry,
        "reopened_video": bool(clip.get("reopen_video")),
        "samples": args.samples,
        "pupil": args.pupil,
        "deferred_vda": None if args.reuse else args.defer_vda,
        "active_windows": None if args.reuse else args.active_windows,
        "r1_weights": str(args.r1) if arm not in {"base", "plain"} else None,
        "background_radius": lens_setting,
        "camera_coordinates": "virtual"
        if args.geometry == "local"
        else clip.get("camera_coordinates", "as_cached"),
        "cached": bool(args.reuse),
        "gpu_controls": args.gpu_controls,
        "prune": args.prune,
        "neighbor_background": bool(transfer),
        "guard_steps": args.guard_steps,
        "filter_plate": args.filter_plate,
        **response_info,
        **compensation,
    }


def set_render_defaults(args):
    """A preset selects defaults. Explicit renderer or checkpoint arguments win."""
    local = args.preset is not None
    fast = args.preset == "local32"
    args.version = args.version or ("R3" if local else "A")
    args.samples = args.samples or (32 if fast else 96)
    args.pupil = args.pupil or ("split" if fast else "legacy")
    if getattr(args, "compact_splat", None) is None:
        args.compact_splat = local
    if getattr(args, "active_windows", None) is None:
        args.active_windows = local and not args.reuse
    if local:
        args.geometry = args.geometry or "local"
        args.r1 = args.r1 or RUN.parent / "route3-ff-camera-2026-12-17/matched/net.pt"
        args.gpu_controls = True
        args.prune = True
        if not args.reuse:
            args.defer_vda = True
    args.r1 = args.r1 or RUN / "shutter/weights/net.pt"


def set_response(args):
    """A requested response operates on local fixed-focus R3 only."""
    if not args.near_response:
        if args.response_weights:
            raise ValueError("--response-weights requires --near-response")
        return
    if args.rack_focus or args.geometry != "local" or args.version != "R3":
        raise ValueError("--near-response requires fixed-focus local R3. Use --preset local32.")
    args.response_weights = args.response_weights or (
        RUN.parent / "route3-ff-post-2026-12-17" / "supervised" / args.near_response / "net.pt"
    )
    if np.isfinite(args.f_number) and not args.response_weights.is_file():
        raise ValueError("Missing fixed-focus response weights. Supply --response-weights.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output", type=Path, help="New output directory")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--source", dest="video", type=Path, help="Video file or directory of frames")
    g.add_argument("--reuse", type=Path, help="Cache from a previous run of this script")
    p.add_argument("--point", nargs=2, type=float, metavar=("X", "Y"))
    p.add_argument(
        "--also-point",
        nargs=2,
        type=float,
        metavar=("X", "Y"),
        action="append",
        default=[],
        help="Track a separate object at a normalized first-frame point. Repeat for one shared focus.",
    )
    p.add_argument(
        "--focus-first",
        action="store_true",
        help="Use only --point to set the shared focus for a group with --also-point.",
    )
    p.add_argument(
        "--whole-subject",
        action="store_true",
        help="Prefer the largest enclosing SAM2 proposal if the first click picked less than 1%% of the image",
    )
    p.add_argument(
        "--seed", dest="prior_seed", type=int, default=171226, help="Seed DA3 confidence sampling per window"
    )
    p.add_argument("--limit", type=int)
    p.add_argument("--fps", type=float)
    p.add_argument(
        "--preset",
        choices=("local32", "local96"),
        help="Local R3 with matched R1. Defaults stay unchanged when omitted.",
    )
    p.add_argument(
        "--version", choices=VERSIONS, help="Explicit network version (default A unless using a preset)"
    )
    p.add_argument(
        "--geometry",
        choices=["da3", "local"],
        help="Camera path (default: da3 for new input, stored geometry for reuse)",
    )
    p.add_argument("--samples", type=int, choices=[16, 32, 48, 64, 96], help="Pupil samples per frame")
    p.add_argument("--pupil", choices=["legacy", "disk", "split"], help="Aperture point distribution")
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="Keep only the rendered files and run.json. Temporary working files stay on the output volume",
    )
    p.add_argument(
        "--long-side", type=int, default=1280, help="Even input long side, 512 to 1280, before caching"
    )
    p.add_argument("--f-number", type=float, default=1.4, help="Reference f-number. inf closes the aperture")
    p.add_argument(
        "--rack-focus",
        nargs=2,
        type=int,
        metavar=("SUBJECT", "BACKGROUND"),
        help="Pull focus between two 1-based frame numbers. Reverse order for the opposite direction.",
    )
    p.add_argument("--rack-target", type=float, help="A farther normalized disparity in the input depth clip")
    p.add_argument("--rack-radius", type=float, help="Desired endpoint separation in px at f/1.4")
    p.add_argument(
        "--rack-flat",
        action="store_true",
        help="Use one tracked plane and one background plane with --rack-radius",
    )
    p.add_argument(
        "--rack-occluder",
        choices=("depth", "learned", "auto", "tracked", "moving"),
        help="Separate a nearer surface before the lens integral",
    )
    p.add_argument(
        "--rack-weights",
        type=Path,
        help="Optional primary near checkpoint for learned, auto, tracked and moving modes",
    )
    p.add_argument(
        "--rack-thin-weights", type=Path, help="Weak-evidence checkpoint for tracked and moving modes"
    )
    p.add_argument(
        "--background-radius", type=float, help="Median requested far-side radius in px at f/1.4 (optional)"
    )
    p.add_argument(
        "--near-response",
        choices=("spatial", "angular"),
        help="Experimental fixed-focus mixture at nearer occluding surfaces",
    )
    p.add_argument(
        "--input-aperture-ratio",
        metavar="auto|FRACTION",
        help="Optional fixed-focus input radius as a fraction of the requested target",
    )
    p.add_argument(
        "--aperture-edges",
        choices=("single", "dual"),
        nargs="?",
        const="dual",
        help="Single local pass or two aperture renders (default for this flag) at depth transitions. Implies --input-aperture-ratio auto if omitted.",
    )
    p.add_argument(
        "--guard-steps",
        action="store_true",
        help="Check connected components of untracked foreground edits and antialias their edges",
    )
    p.add_argument(
        "--filter-plate",
        action="store_true",
        help="Filter the shutter background for finite pupil sampling before exposing it",
    )
    p.add_argument("--aperture-weights", type=Path, help="Optional auto input aperture checkpoint")
    p.add_argument("--response-weights", type=Path, help="Matching supervised spatial or angular checkpoint")
    p.add_argument("--png", action="store_true", help="Also save uncompressed outputs as lossless PNGs")
    p.add_argument(
        "--prune",
        action="store_true",
        help="Cull background splats outside the active correction area (R2, R2J or R3)",
    )
    p.add_argument("--defer-vda", action="store_true", help="Lower VDA memory with the full temporal window")
    p.add_argument(
        "--active-windows",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Only run VDA windows contributing to the result. Enabled by local presets.",
    )
    p.add_argument("--gpu-controls", action="store_true", help="Move dense image statistics to the GPU")
    p.add_argument("--no-fast", action="store_true", help="Use gsplat for both surfaces")
    p.add_argument(
        "--compact-splat",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Store 32 foreground hits per pixel plus overflow pages. Enabled by local presets.",
    )
    p.add_argument("--vda-python", type=Path, default=ROOT.parent / "envs/conda-magicbokeh/bin/python")
    p.add_argument("--da3-python", type=Path, default=ROOT.parent / "envs/infinisplat-v2/bin/python")
    p.add_argument("--da3", type=Path, default=ROOT / "models/DA3NESTED-GIANT-LARGE-1.1")
    p.add_argument("--sam", type=Path, default=ROOT.parent / "ext-sam2-20261216/sam2.1_hiera_large.pt")
    p.add_argument("--layers", type=Path, default=DEFAULT / "layers-v3/step-2400.pt")
    p.add_argument("--alpha", type=Path, default=ROOT / "outputs/route3-ff-alpha-2026-12-16/fit/alpha.pt")
    p.add_argument("--r1", type=Path, help="Override the contour network checkpoint")
    p.add_argument("--r2", type=Path, default=RUN / "shutter/plates/fit/net.pt")
    p.add_argument(
        "--neighbor-background",
        action="store_true",
        help="Optional R3 experiment: estimate exposed background from up to six neighboring frames, protected by motion and detail",
    )
    p.add_argument(
        "--neighbor-weights", type=Path, default=RUN.parent / "route3-ff-reveal-2026-12-17/fit/net.pt"
    )
    p.add_argument("--vda-worker", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(bridge=False, window=11, resolution=392)
    args = p.parse_args()
    if (
        args.rack_focus is not None
        or args.rack_target is not None
        or args.rack_radius is not None
        or args.rack_flat
        or args.rack_occluder
        or args.rack_weights
        or args.rack_thin_weights
    ):
        from route3_ff_motion.rack_video import check_focus_request

        try:
            check_focus_request(args)
        except ValueError as exc:
            p.error(str(exc))
    if args.aperture_edges and args.input_aperture_ratio is None:
        args.input_aperture_ratio = "auto"
    clean_edges = args.guard_steps or args.filter_plate
    if (args.near_response or args.input_aperture_ratio == "auto" or clean_edges) and not args.preset:
        args.preset = "local32"
    set_render_defaults(args)
    if clean_edges and (args.rack_focus or args.geometry != "local" or args.version != "R3"):
        p.error("--guard-steps and --filter-plate require fixed-focus local R3. Use --preset local32.")
    try:
        set_response(args)
        if args.input_aperture_ratio is not None or args.aperture_weights:
            from route3_ff_motion.input_aperture import check

            check(args)
    except ValueError as exc:
        p.error(str(exc))
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        p.error("Set CUDA_VISIBLE_DEVICES to your allocated GPU")
    cv2.setNumThreads(1)
    if args.vda_worker:
        return controls(args)
    if not args.reuse and (args.video is None or not args.point or not all(0 <= v <= 1 for v in args.point)):
        p.error("Pass --source with a normalized --point, or --reuse")
    if args.reuse and (args.defer_vda or args.active_windows):
        p.error("--reuse reads existing disparity. No VDA pass is made.")
    if args.reuse and args.no_cache:
        p.error("--reuse creates no new input cache. The original cache is always read-only.")
    if any(not 0 <= t <= 1 for point in args.also_point for t in point):
        p.error("--also-point requires normalized coordinates in [0, 1]")
    if args.focus_first and not args.also_point:
        p.error("--focus-first requires at least one --also-point")
    if args.reuse and (args.point or args.also_point or args.limit is not None or args.whole_subject):
        p.error("Reused clips keep the full original track")
    if args.geometry is None:
        args.geometry = load(args.reuse).get("geometry", "da3") if args.reuse else "da3"
    if args.reuse and args.geometry == "da3" and not (args.reuse / "gaussians").is_dir():
        p.error("A local cache contains no DA3 geometry. Use --geometry local.")
    if args.neighbor_background and args.version != "R3":
        p.error("--neighbor-background requires --version R3")
    if not 512 <= args.long_side <= 1280 or args.long_side % 2:
        p.error("Unsupported output size")
    if not args.f_number >= 1 or (args.fps is not None and (not np.isfinite(args.fps) or args.fps <= 0)):
        p.error("Expected f-number >= 1 and positive FPS")
    if args.background_radius is not None and not 0 < args.background_radius < float("inf"):
        p.error("--background-radius expects a finite positive radius")
    if args.limit is not None and args.limit < 3:
        p.error("At least three frames are required")
    import torch

    torch.set_num_threads(2)
    start = time.monotonic()
    args.output.mkdir(exist_ok=False, parents=True)
    with ExitStack() as resources:
        if not args.reuse:
            inputs = argparse.Namespace(**vars(args))
            if args.no_cache:
                inputs.output = resources.enter_context(transient_input(args.output))
            if inputs.geometry == "local":
                prepare_local(inputs)
            else:
                extract(inputs)
            geometry(inputs)
            args.input_root = inputs.output
            torch.cuda.empty_cache()
        report = render(args)
    report.update(
        total_s=time.monotonic() - start,
        point=args.point,
        also_point=args.also_point,
        focus_first=args.focus_first if not args.reuse else None,
        whole_subject=args.whole_subject,
        cache_saved=not args.no_cache and not args.reuse,
        prior_seed=None if args.reuse or args.geometry == "local" else args.prior_seed,
    )
    put(args.output / "run.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
