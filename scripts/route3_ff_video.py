"""Offline feed-forward bokeh for a video file or a directory of RGB frames.

Run from the project root with the route3 environment and CUDA_VISIBLE_DEVICES set.
Example:
  python scripts/route3_ff_video.py clip.mp4 outputs/my-render --focus .5 .5 --f-number 1.4
A clip can be refocused with --reuse pointing to a previous output folder.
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
    for start, end in clip_ranges(meta["count"], args.window):
        rgb = [np.load(args.output / "inputs" / f"{i:06}.npy") for i in range(start, end)]
        data, audit = run_mode(model, "estimated", list(range(end - start)), rgb, None, None, args.resolution)
        np.savez(args.output / "inputs" / f"prior-{start:06}.npz", **data)
        chunks.append(dict(start=start, end=end, **audit))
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
            "--window",
            str(args.window),
            "--da3",
            str(args.da3),
            "--resolution",
            str(args.resolution),
        ],
        check=True,
    )


def estimate(root, weights, fx=None, save=True):
    import torch
    from route3_ff_model import encode, load_frozen, load_layers, window
    from route3_ovg_data import srgb_to_linear

    torch.set_num_threads(2)
    net, tear = load_frozen()
    model = load_layers(weights)

    def cpu(x):
        return x.detach().cpu().numpy()

    dest = root / "gaussians"
    if save:
        dest.mkdir()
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
                packed = {
                    "K": intrinsics[i],
                    "z": cpu(pred["front"][0]),
                    "z2": cpu(pred["rear"][0]),
                    "rear": cpu(pred["color"][0].permute(1, 2, 0)),
                    "tears": cpu(t[0] > 0.5),
                    "base": cpu(z[0]),
                    "prob": cpu(pred["prob"][0]),
                }
                if save:
                    np.savez(dest / f"{s + i:06}.npz", **packed)
                yield s + i, rgb, packed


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
    clip = json.loads((root / "clip.json").read_text())
    if args.reuse and not (root / "gaussians").is_dir():
        raise ValueError("--reuse requires a clip processed with --keep-layers")
    video = (
        from_cache(root, clip["count"])
        if args.reuse
        else estimate(root, args.weights, args.fx, args.keep_layers)
    )
    tracks = {}
    if args.track_sam or args.track_file:
        from route3_ff_track import stabilize, subject_track

        if args.track_file:
            with np.load(args.track_file) as saved:
                masks = saved["masks"]
            if masks.shape != (clip["count"], 512, 512) or masks.dtype != bool:
                raise ValueError("Tracking cache must match this video")
            tracks = dict(enumerate(masks))
        else:
            tracks = subject_track(root, clip, args.focus, args.track_sam, args.output / "tracked-rgb")
        np.savez_compressed(
            args.output / "track.npz", masks=np.stack([tracks[i] for i in range(clip["count"])])
        )
        torch.cuda.empty_cache()
    select = get_focus(args, clip["roi"])
    a, b, w, h = clip["roi"]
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
                subject = None
                if i in tracks:
                    fields, subject, corrected = stabilize(fields, tracks[i], args.subject_coc)
                value = subject if subject is not None and args.focus_m is None else select(fields["z"])
                focus_values.append(value)
                focus = float(1 / np.median(1 / np.array(focus_values[-args.smooth :])))
                tensors = [
                    torch.as_tensor(v, device="cuda")
                    for v in (rgb, fields["K"], fields["z"], fields["z2"], fields["rear"])
                ]
                gs = build_frame(*tensors, fields["tears"])
                result = integrate(
                    gs,
                    focus,
                    args.f_number,
                    args.samples,
                    args.focal_mm / 1000.0,
                    gate_focus=args.gate,
                    relative=args.relative_focus,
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
                        "fx": float(fields["K"][0, 0]),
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
        "physical_focal_length_mm": args.focal_mm,
        "samples": args.samples,
        "source": "cached" if args.reuse else args.weights.parent.name + "/" + args.weights.name,
        "focus_xy": args.focus,
        "focus_m": args.focus_m,
        "smooth": args.smooth,
        "subject_coc": args.subject_coc,
        "gate": args.gate,
        "relative_focus": args.relative_focus,
    }
    (args.output / "render.json").write_text(json.dumps(info, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT / "layers-v3/step-2400.pt")
    parser.add_argument("--da3-python", type=Path, default=ROOT.parent / "envs/infinisplat-v2/bin/python")
    parser.add_argument("--da3", type=Path, default=ROOT / "models/DA3NESTED-GIANT-LARGE-1.1")
    parser.add_argument("--window", type=int, default=11)
    parser.add_argument("--resolution", type=int, default=504)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--fps", type=float)
    blending = parser.add_mutually_exclusive_group()
    blending.add_argument(
        "--relative-focus", action="store_true", help="Blend back radiance using relative focus between layers"
    )
    blending.add_argument("--gate", action="store_true", help="Reduce rear contributions for in-focus surfaces")
    parser.add_argument("--keep-layers", action="store_true")
    parser.add_argument("--reuse", type=Path, help="Read the saved representation instead of running inference")
    parser.add_argument("--fx", type=float, help="Optional calibrated focal length on the padded 512px sensor")
    parser.add_argument("--focal-mm", type=float, default=50.0)
    parser.add_argument(
        "--focus", type=float, nargs=2, default=[0.5, 0.5], metavar=("X", "Y"), help="Normalized image point"
    )
    parser.add_argument(
        "--subject-coc",
        type=float,
        help="Optional maximum subject spread in px at 50mm f/1.4 around its median depth",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--track-file", type=Path, help="Reuse the track.npz for this exact input clip")
    group.add_argument("--track-sam", type=Path, help="SAM2.1 Hiera Large weights for optional point tracking")
    parser.add_argument("--focus-m", type=float, help="Fixed focus in predicted depth units")
    parser.add_argument("--smooth", type=int, default=3, help="Length of the inverse-focus median filter")
    parser.add_argument("--f-number", type=float, default=1.4)
    parser.add_argument("--samples", type=int, default=64)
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
            args.samples,
            args.fps,
            args.resolution,
            args.limit,
        )
    ):
        parser.error("Check positive camera, sampling and duration settings and image coordinates")
    if args.window < 3 or (args.prior_only and args.reuse):
        parser.error("Use a window of at least 3 and one inference mode")
    if args.subject_coc is not None and (not (args.track_sam or args.track_file) or not 0 < args.subject_coc):
        parser.error("--subject-coc needs a positive spread and a subject track")
    cv2.setNumThreads(1)
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        parser.error("Select the allocated GPU explicitly with CUDA_VISIBLE_DEVICES")
    if args.prior_worker:
        prior(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    if not args.reuse:
        extract(args)
    if not args.prior_only:
        render_video(args)


if __name__ == "__main__":
    main()
