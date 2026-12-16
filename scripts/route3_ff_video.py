"""Offline feed-forward bokeh for a video file or a directory of RGB frames.

Run from the project root with the route3 environment and CUDA_VISIBLE_DEVICES set.
Example:
  python scripts/route3_ff_video.py clip.mp4 outputs/my-render --focus .5 .5 --f-number 1.4
A clip can be refocused with --reuse pointing to a previous output folder.
Tracked autofocus defaults to C (current-frame focus and partial edge coverage).
Use --no-soft-silhouette for B or --natural-subject for A. Manual focus,
untracked clips and alternative compositing experiments retain their defaults.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT = ROOT / "outputs/route3-feedforward-2026-12-16"
NATIVE = 512


def frames(path):
    if path.is_dir():
        for p in sorted(path.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError(f"Cannot read {p.name}")
                yield img, 24.0
    else:
        stream = cv2.VideoCapture(str(path))
        try:
            fps = stream.get(cv2.CAP_PROP_FPS)
            if not stream.isOpened():
                raise ValueError(f"Cannot read {path}")
            while True:
                ok, img = stream.read()
                if not ok:
                    break
                yield img, fps if np.isfinite(fps) and fps > 0 else 24.0
        finally:
            stream.release()


def letters(img):
    h, w = img.shape[:2]
    factor = NATIVE / max(h, w)
    tw, th = (max(2, round(s * factor / 2) * 2) for s in (w, h))
    a, b = (NATIVE - tw) // 2, (NATIVE - th) // 2
    reduced = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(reduced, b, b, a, a, cv2.BORDER_REPLICATE)[:, :, ::-1], (a, b, tw, th)


def clip_ranges(n, length):
    if length < 3 or n < 3:
        raise ValueError("At least three frames required")
    # Append the final two frames to the last window, avoiding duplicates.
    j = 0
    while j < n:
        end = min(n, j + length)
        if n - end in (1, 2):
            end = n
        yield j, end
        j = end


def prior(args):
    """This stage runs separately so DA3 can release its allocations in full."""
    import torch
    from depth_anything_3.api import DepthAnything3
    from route3_v2data_prior_da3 import run_mode

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(22 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    model = DepthAnything3.from_pretrained(str(args.da3)).eval().cuda()
    meta = json.loads((args.output / "clip.json").read_text())
    chunks = []
    from src.ff_windows import bridge_ranges

    ranges = list(clip_ranges(meta["count"], args.window))
    windows = [(a, b, None) for a, b in ranges]
    if args.bridge:
        windows.extend(bridge_ranges(ranges, args.window))
    for start, end, seam in sorted(windows):
        rgb = [np.load(args.output / "inputs" / f"{i:06}.npy") for i in range(start, end)]
        if getattr(args, "prior_seed", None) is not None:
            # DA3 samples confidence values before metric alignment.
            # A window-local seed also allows independent resumption.
            torch.manual_seed((args.prior_seed + start) % (2**32))
        data, audit = run_mode(model, "estimated", list(range(end - start)), rgb, None, None, args.resolution)
        np.savez(args.output / "inputs" / f"prior-{start:06}.npz", **data)
        row = dict(start=start, end=end, **audit)
        if seam is not None:
            row["seam"] = seam
        chunks.append(row)
    (args.output / "prior.json").write_text(json.dumps(chunks, indent=2) + "\n")


def extract(args):
    folder = args.output / "inputs"
    folder.mkdir()
    box = None
    n = 0
    for i, (img, fps) in enumerate(frames(args.video)):
        if args.limit is not None and n >= args.limit:
            break
        rgb, new_box = letters(img)
        if box and box != new_box:
            raise ValueError("Frame aspect ratio changed")
        box = new_box
        np.save(folder / f"{i:06}.npy", rgb)
        n += 1
    if n < 3:
        raise ValueError("Supply a clip or folder with at least 3 readable frames")
    meta = {
        "count": n,
        "roi": box,
        "fps": args.fps or fps,
        "window": args.window,
        "bridge": args.bridge,
        "process_res": args.resolution,
        "model": args.da3.name,
    }
    (args.output / "clip.json").write_text(json.dumps(meta, indent=2) + "\n")
    subprocess.run(
        [
            str(args.da3_python),
            str(Path(__file__).resolve()),
            str(args.video),
            str(args.output),
            "--prior-worker",
            *(["--prior-seed", str(args.prior_seed)] if getattr(args, "prior_seed", None) is not None else []),
            *(["--bridge"] if args.bridge else []),
            "--window",
            str(args.window),
            "--da3",
            str(args.da3),
            "--resolution",
            str(args.resolution),
        ],
        check=True,
    )


def window_predictions(root, weights, fx=None, surface_weights=None):
    import torch
    from route3_ff_model import encode, load_frozen, load_layers, window
    from route3_ovg_data import srgb_to_linear

    torch.set_num_threads(2)
    net, tear = load_frozen()
    model = load_layers(weights)
    if surface_weights is not None:
        from src.ff_surface import load_surface

        correction = load_surface(surface_weights)

    def cpu(x):
        return x.detach().cpu().numpy()

    with torch.inference_mode():
        for row in json.loads((root / "prior.json").read_text()):
            s, e = row["start"], row["end"]
            images = [
                srgb_to_linear(np.load(root / "inputs" / f"{i:06}.npy").astype("f") / 255.0)
                for i in range(s, e)
            ]
            with np.load(root / "inputs" / f"prior-{s:06}.npz") as f:
                da = dict(f)
            intrinsics = np.repeat(np.median(da["predicted_K"], axis=0)[None], len(images), axis=0)
            if fx is not None:
                intrinsics[:] = np.array([[fx, 0, 256], [0, fx, 256], [0, 0, 1]], np.float32)
            if not np.isfinite(intrinsics).all() or intrinsics[0, 0, 0] <= 0 or intrinsics[0, 1, 1] <= 0:
                raise ValueError("Invalid camera prediction")
            for i, rgb in enumerate(images):
                x = window(images, da, i, intrinsics)
                feat, z, t = encode(net, tear, x)
                pred = model(feat)
                if surface_weights is not None:
                    pred = correction.refine(feat, pred)
                packed = {
                    "K": intrinsics[i],
                    "z": cpu(pred["front"][0]),
                    "z2": cpu(pred["rear"][0]),
                    "rear": cpu(pred["color"][0].permute(1, 2, 0)),
                    "tears": cpu(t[0] > 0.5),
                    "base": cpu(z[0]),
                    "prob": cpu(pred["prob"][0]),
                }
                yield row, s + i, rgb, packed


def estimate(root, weights, fx=None, save=True, surface_weights=None):
    from src.ff_windows import merge_windows

    dest = root / "gaussians"
    if save:
        dest.mkdir()
    for i, rgb, packed in merge_windows(window_predictions(root, weights, fx, surface_weights)):
        if save:
            np.savez(dest / f"{i:06}.npz", **packed)
        yield i, rgb, packed


def from_cache(root, n):
    from route3_ovg_data import srgb_to_linear

    for i in range(n):
        rgb = srgb_to_linear(np.load(root / "inputs" / f"{i:06}.npy").astype("f") / 255.0)
        with np.load(root / "gaussians" / f"{i:06}.npz") as f:
            yield i, rgb, dict(f)


def get_focus(args, roi):
    if args.focus_m:
        return lambda z: args.focus_m
    a, b, w, h = roi
    x = a + round(args.focus[0] * (w - 1))
    y = b + round(args.focus[1] * (h - 1))
    return lambda z: float(np.median(z[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]))


def render_video(args):
    import imageio.v2 as imageio
    import torch

    from src.aperture_renderer import linear_to_srgb
    from src.ff_splat import build_frame, integrate

    root = args.reuse or args.output
    effective_stop = args.f_number / args.pupil_gain
    clip = json.loads((root / "clip.json").read_text())
    if args.reuse and not (root / "gaussians").is_dir():
        raise ValueError("--reuse requires a clip processed with --keep-layers")
    video = (
        from_cache(root, clip["count"])
        if args.reuse
        else estimate(root, args.weights, args.fx, args.keep_layers, args.surface)
    )
    if args.center_blend:
        from src.ff_radiance import center_policy, load_center, use_center

        center_blend = load_center(args.center_blend)
    if args.rear_gate:
        from src.ff_radiance import apply_gate, load_gate

        rear_gate = load_gate(args.rear_gate)
    a, b, w, h = clip["roi"]
    if args.render_long_side:
        from src.ff_detail import lift, output_shape

        full_source = frames(args.video)
        w, h = output_shape(clip["roi"], args.render_long_side)
        a = b = 0
    tracks = {}
    track_high = False
    if args.track_sam or args.track_file:
        from route3_ff_track import extend_background, stabilize, subject_track

        if args.track_file:
            with np.load(args.track_file) as saved:
                masks = saved["masks"]
            track_high = bool(args.render_long_side and masks.shape == (clip["count"], h, w))
            if (not track_high and masks.shape != (clip["count"], 512, 512)) or masks.dtype != bool:
                raise ValueError("Tracking cache must match this video")
            tracks = dict(enumerate(masks))
        else:
            track_high = bool(args.render_long_side)
            tracks = subject_track(
                root,
                clip,
                args.focus,
                args.track_sam,
                args.output / "tracked-rgb",
                frames(args.video) if track_high else None,
                (w, h),
            )
        np.savez_compressed(
            args.output / "track.npz", masks=np.stack([tracks[i] for i in range(clip["count"])])
        )
        torch.cuda.empty_cache()
    select = get_focus(args, clip["roi"])
    fps = args.fps or clip["fps"]
    focus_values = []
    rows = []
    writer = imageio.get_writer(
        str(args.output / "bokeh.mp4"),
        fps=fps,
        codec="libx264",
        quality=9,
        macro_block_size=None,
        output_params=["-threads", "2"],
    )
    started = monotonic()
    try:
        with torch.inference_mode():
            for i, rgb, fields in video:
                corrected = 0
                extension = 0
                subject = None
                native_fx = float(fields["K"][0, 0])
                if i in tracks and not track_high:
                    fields, subject, corrected = stabilize(fields, tracks[i], args.subject_coc)
                    if args.extend_background:
                        fields, extension = extend_background(fields, tracks[i], rgb, subject)
                value = subject if subject is not None and args.focus_m is None else select(fields["z"])
                if args.render_long_side:
                    pair = next(full_source, None)
                    if pair is None:
                        raise ValueError("Source ends before the cached clip")
                    raw = pair[0]
                    verify, roi = letters(raw)
                    if list(roi) != clip["roi"] or not np.array_equal(
                        verify, np.load(root / "inputs" / f"{i:06}.npy")
                    ):
                        raise ValueError("The cached prediction does not match this source frame")
                    rgb, fields = lift(raw, rgb, fields, clip["roi"], (w, h))
                if i in tracks and track_high:
                    native_fx = float(fields["K"][0, 0])
                    fields, subject, corrected = stabilize(fields, tracks[i], args.subject_coc)
                    if args.extend_background:
                        fields, extension = extend_background(fields, tracks[i], rgb, subject)
                    if subject is not None and args.focus_m is None:
                        value = subject
                focus_values.append(value)
                focus = float(1 / np.median(1 / np.array(focus_values[-args.smooth :])))
                matte = None
                if args.soft_silhouette and subject is not None:
                    from src.ff_matte import estimate_silhouette

                    m = tracks[i]
                    if args.render_long_side and not track_high:
                        x, y, rw, rh = clip["roi"]
                        m = cv2.resize(
                            m[y : y + rh, x : x + rw].astype("uint8"),
                            (w, h),
                            interpolation=cv2.INTER_NEAREST_EXACT,
                        ).astype(bool)
                    lens_px = float(fields["K"][0, 0]) * args.focal_mm / (2000 * effective_stop)
                    matte = estimate_silhouette(
                        rgb,
                        m,
                        fields["z"],
                        subject,
                        focus,
                        lens_px,
                        args.subject_coc * lens_px / (native_fx * 0.025 / 1.4),
                    )
                tensors = [
                    torch.as_tensor(v, device="cuda")
                    for v in (rgb, fields["K"], fields["z"], fields["z2"], fields["rear"])
                ]
                gs = build_frame(*tensors, fields["tears"])
                result = integrate(
                    gs,
                    focus,
                    effective_stop,
                    args.samples,
                    args.focal_mm / 1000.0,
                    diagnostics=bool(args.rear_gate or args.center_blend),
                    focus_visibility=args.center_policy in ("center", "common"),
                    gate_focus=args.gate,
                    relative=args.relative_focus,
                    silhouette=matte,
                )
                if args.center_blend:
                    probability = torch.as_tensor(fields["prob"], device="cuda")
                    _, alpha = use_center(
                        center_blend, gs, result, probability, focus, effective_stop, args.focal_mm / 1000.0
                    )
                    result["layers"], _ = center_policy(gs, result, alpha, args.center_policy)
                if args.rear_gate:
                    probability = torch.as_tensor(fields["prob"], device="cuda")
                    result["layers"], _ = apply_gate(
                        rear_gate, gs, result, probability, focus, effective_stop, args.focal_mm / 1000.0
                    )
                image = linear_to_srgb(
                    result["relative" if args.relative_focus else ("gated" if args.gate else "layers")]
                ).clamp(0, 1)
                pixels = (255 * image + 0.5).byte().cpu().numpy()
                writer.append_data(pixels[b : b + h, a : a + w].copy())
                rows.append(
                    {
                        "index": i,
                        "focus": focus,
                        "raw_focus": value,
                        "corrected": corrected,
                        "extension": extension,
                        "fx": float(fields["K"][0, 0]),
                        "partial_coverage_pixels": int((matte.confidence > 0).sum())
                        if matte is not None
                        else 0,
                    }
                )
                del gs, result
    finally:
        writer.close()
    info = {
        "frames": rows,
        "render_size": [w, h],
        "fps": fps,
        "seconds": monotonic() - started,
        "aperture": args.f_number,
        "pupil_gain": args.pupil_gain,
        "effective_stop": effective_stop,
        "physical_focal_length_mm": args.focal_mm,
        "samples": args.samples,
        "source": "cached" if args.reuse else args.weights.parent.name + "/" + args.weights.name,
        "focus_xy": args.focus,
        "focus_m": args.focus_m,
        "smooth": args.smooth,
        "subject_coc": args.subject_coc,
        "extend_background": args.extend_background,
        "soft_silhouette": args.soft_silhouette,
        "gate": args.gate,
        "relative_focus": args.relative_focus,
        "surface": args.surface.parent.name if args.surface else None,
        "rear_gate": args.rear_gate.parent.name if args.rear_gate else None,
        "center_blend": args.center_blend.name if args.center_blend else None,
        "center_policy": args.center_policy if args.center_blend else None,
        "bridge": clip.get("bridge", False),
    }
    (args.output / "render.json").write_text(json.dumps(info, indent=2) + "\n")


def track_options(parser, args):
    tracking = bool(args.track_sam or args.track_file)
    auto = tracking and args.focus_m is None
    if args.subject_coc is not None and (
        not tracking or not np.isfinite(args.subject_coc) or args.subject_coc <= 0
    ):
        parser.error("--subject-coc needs a finite positive spread and a subject track")
    if args.natural_subject and not tracking:
        parser.error("--natural-subject requires a subject track")
    if auto and not args.natural_subject and args.subject_coc is None:
        args.subject_coc = 0.5
    if args.extend_background is None:
        args.extend_background = auto
    if args.extend_background and not tracking:
        parser.error("Background extension uses a subject track")
    if args.soft_silhouette is None:
        alternative = args.gate or args.relative_focus or args.center_blend or args.rear_gate
        args.soft_silhouette = bool(auto and args.subject_coc and args.extend_background and not alternative)
    if args.smooth is None:
        args.smooth = 1 if args.soft_silhouette else 3
    if args.soft_silhouette and not (auto and args.subject_coc and args.extend_background):
        parser.error("--soft-silhouette requires protected subject autofocus and exterior background extension")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT / "layers-v3/step-2400.pt")
    parser.add_argument("--da3-python", type=Path, default=ROOT.parent / "envs/infinisplat-v2/bin/python")
    parser.add_argument("--da3", type=Path, default=ROOT / "models/DA3NESTED-GIANT-LARGE-1.1")
    parser.add_argument(
        "--render-long-side",
        type=int,
        help="Render at a higher even sensor resolution from matching original frames, e.g. 1280",
    )
    parser.add_argument("--window", type=int, default=11)
    parser.add_argument("--resolution", type=int, default=504)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--surface", type=Path, help="Optional trained v3 surface correction")
    parser.add_argument(
        "--reuse-prior", type=Path, help="Use an existing clip and DA3 predictions to test new heads"
    )
    blending = parser.add_mutually_exclusive_group()
    blending.add_argument(
        "--center-blend", type=Path, help="Optional learned post-integral mixture with the input observation"
    )
    blending.add_argument("--rear-gate", type=Path, help="Optional trained rear-layer blend")
    blending.add_argument(
        "--relative-focus", action="store_true", help="Blend back radiance using relative focus between layers"
    )
    blending.add_argument("--gate", action="store_true", help="Reduce rear contributions for in-focus surfaces")
    parser.add_argument(
        "--center-policy",
        choices=["soft", "confident", "center", "common"],
        default="soft",
        help="How to constrain the learned mixture with pinhole RGB",
    )
    blending.add_argument(
        "--soft-silhouette",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Estimate partial coverage at tracked in-focus edges (default C). Use --no-soft-silhouette for B",
    )
    parser.add_argument(
        "--bridge",
        action="store_true",
        help="Add a cross-window estimate and taper between predictions on the same RGB frame",
    )
    parser.add_argument(
        "--extend-background",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use reliable exterior depth and colour near the tracked silhouette (default on for subject autofocus)",
    )
    parser.add_argument("--keep-layers", action="store_true")
    parser.add_argument("--reuse", type=Path, help="Read the saved representation instead of running inference")
    parser.add_argument("--fx", type=float, help="Optional calibrated focal length on the padded 512px sensor")
    parser.add_argument("--focal-mm", type=float, default=50.0)
    parser.add_argument(
        "--focus", type=float, nargs=2, default=[0.5, 0.5], metavar=("X", "Y"), help="Normalized image point"
    )
    style = parser.add_mutually_exclusive_group()
    style.add_argument(
        "--natural-subject",
        action="store_true",
        help="Preserve tracked subject depth variation after outlier rejection (A)",
    )
    style.add_argument(
        "--subject-coc",
        type=float,
        help="Maximum spread in px at 50mm f/1.4 around median subject depth (autofocus default 0.5)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--track-file", type=Path, help="Reuse the track.npz for this exact input clip")
    group.add_argument("--track-sam", type=Path, help="SAM2.1 Hiera Large weights for optional point tracking")
    parser.add_argument("--focus-m", type=float, help="Fixed focus in predicted depth units")
    parser.add_argument(
        "--smooth",
        type=int,
        help="Inverse-focus median length (default 1 with tracked partial coverage, 3 otherwise)",
    )
    parser.add_argument("--f-number", type=float, default=1.4)
    parser.add_argument(
        "--pupil-gain",
        type=float,
        default=1.0,
        help="Scale the virtual aperture radius at fixed focus and camera intrinsics. Default 1.",
    )
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--prior-seed", type=int, help="Optional DA3 sampling seed plus frame offset")
    parser.add_argument("--prior-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--prior-only", action="store_true")
    args = parser.parse_args()
    if any(not 0 <= p <= 1 for p in args.focus) or any(
        v is not None and (not np.isfinite(v) or v <= 0)
        for v in (
            args.smooth,
            args.focus_m,
            args.fx,
            args.focal_mm,
            args.f_number,
            args.pupil_gain,
            args.samples,
            args.fps,
            args.resolution,
            args.limit,
        )
    ):
        parser.error("Check positive camera, sampling and duration settings and image coordinates")
    track_options(parser, args)
    if args.center_policy != "soft" and not args.center_blend:
        parser.error("Select a trained --center-blend for this policy")
    if args.bridge and (args.reuse or args.reuse_prior):
        parser.error("Cached clips preserve their own window layout")
    if args.reuse and (args.reuse_prior or args.surface):
        parser.error("Use --reuse-prior for new geometry. --reuse keeps geometry fixed.")
    if args.reuse_prior and args.prior_only:
        parser.error("Choose either prior extraction or reuse")
    if args.window < 3 or (args.prior_only and args.reuse):
        parser.error("Use a window of at least 3 and one inference mode")
    cv2.setNumThreads(1)
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        parser.error("Select the allocated GPU explicitly with CUDA_VISIBLE_DEVICES")
    if args.prior_worker:
        prior(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    if args.reuse_prior:
        for key in ("inputs", "clip.json", "prior.json"):
            (args.output / key).symlink_to((args.reuse_prior / key).resolve(strict=True))
    elif not args.reuse:
        extract(args)
    if not args.prior_only:
        render_video(args)


if __name__ == "__main__":
    main()
