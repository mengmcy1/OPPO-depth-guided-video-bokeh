"""Offline experimental inference from an MP4 or an ordered folder of images.

Run from the project root, with . and scripts on PYTHONPATH and one explicitly
selected CUDA device. Omit --point for automatic selection, or supply
normalized coordinates on the first frame. For example:

  python -m route3_ff_query.infer input.mp4 outputs/new-clip --point .5 .45 --scales 1 1.5

Learned weights default to models/ours/query/portable. Use --weights to
reproduce a particular export. The third-party bundles default to the
project's sibling third_party directory. See --help for individual overrides.

The motion path uses relative depth. The output aperture is specified relative
to an 8 px separation in a 1280 x 720 control image. The same reconstructed
scene is used for all scales. Precomputed q + masks can replace the RGB
front end. The separate 'given' path expects a stack of discrete disparities
and a focus command, matching the controlled benchmark.
"""

import argparse
import json
import os
import subprocess
import time
from contextlib import ExitStack
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from route3_ff_atb import quantize
from route3_ff_optics.data import dump
from route3_ff_optics.prepare import fields
from route3_ff_video import frames
from route3_ff_visuals import writer

from src.ff_disparity import RADIUS
from src.ff_exposure_query import ExposureQuery
from src.ff_near import NearLayer
from src.ff_quadrature import pupil
from src.ff_query_inference import decode, layers, predict, resize, restore
from src.ff_rack import background_plane, pull_curve, reframe
from src.ff_rack_near import use_blocker
from src.ff_shutter import ShutterPlate
from src.ff_video_priors import choose_prior, focus_cost, focus_curve

from .assets import PORTABLE, add_paths, load_raft, require_file
from .video_inputs import stream_banks


def read_clip(source, limit):
    batch = []
    shape = None
    for im, rate in frames(source):
        if shape is None:
            shape = im.shape
            fps = rate
        if im.shape != shape:
            raise ValueError("The video changed resolution")
        h, w = im.shape[:2]
        scale = min(1280 / w, 720 / h)
        a, b = round(w * scale / 10) * 10, round(h * scale / 10) * 10
        if not a or not b:
            raise ValueError("Invalid aspect ratio")
        l, t = (1280 - a) // 2, (720 - b) // 2
        small = cv2.resize(im, (a, b), interpolation=cv2.INTER_AREA if scale <= 1 else cv2.INTER_LINEAR)
        sample = cv2.copyMakeBorder(small, t, 720 - b - t, l, 1280 - a - l, cv2.BORDER_REPLICATE)
        batch.append(cv2.cvtColor(sample, cv2.COLOR_BGR2RGB))
        if limit and len(batch) >= limit:
            break
    if len(batch) < 5:
        raise ValueError("At least five video frames are needed")
    return np.stack(batch), fps, shape, (l, t, a, b)


def file(args, key):
    directory = args.weights if args.weights is not None else PORTABLE
    return require_file(directory / f"{key}.pt")


def disparity(args, rgb):
    if args.prior == "vda":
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
    from .sizes import load

    net, transform, _ = load(
        args.prior, dp_root=args.dp2_root or args.third_party / "ext-depthpro2",
        dp_weights=args.dp2_weights,
    )
    if args.align_windows:
        from .depth_stitch import two_windows

        _, corrected, report = two_windows(net, transform, rgb)
        dump(args.dest / "window.json", report)
        return corrected
    out = net.infer_video((transform(x) for x in rgb), window=16, overlap=4, mode="buffered")
    return quantize(torch.stack([v["inverse_depth"] for v in out]).float().cpu().numpy())


def select_point(rgb, q, roi, point=None, subject="motion", *, dino_repo=None, dino_checkpoint=None):
    x, y, w, h = roi
    if point is not None:
        if not all(0 <= c <= 1 for c in point):
            raise ValueError("Expected normalized --point coordinates")
        return [x + round((w - 1) * point[0]), y + round((h - 1) * point[1])]
    if subject in ("semantic", "multiple", "conservative"):
        from .subjects import image_encoder, semantic_point

        result = semantic_point(
            rgb[:7, y : y + h, x : x + w],
            q[:7, y : y + h, x : x + w],
            image_encoder("cpu", repo=dino_repo, checkpoint=dino_checkpoint),
            multiple=subject != "semantic",
        )
        if subject in ("multiple", "conservative"):
            return [[x + i, y + j] for i, j in result]
        return [x + result[0], y + result[1]]

    from route3_ff_optics.masks import click

    from src.ff_video_priors import motion_seed

    # Compute an approximate focus from the RGB-only near-object detector.
    # The given-focus DAVIS evaluation supplies a different, external target.
    cropped = q[:, y : y + h, x : x + w]
    px, py = click(cropped[0])
    if len(q) >= 7:
        interest = cropped[0, py, px] / 255.0
        (px, py), _ = motion_seed(rgb[:7, y : y + h, x : x + w, ::-1], cropped[:7], np.full(7, interest))
    return [x + px, y + py]


def controls(args, rgb, roi):
    n = len(rgb)
    selected = "prepared" if args.prepared else args.prior
    diagnostic = {}
    if args.prepared is not None:
        with np.load(args.prepared, allow_pickle=False) as z:
            q, m = z["q"], z["masks"]
        if q.shape != rgb.shape[:3]:
            raise ValueError("Controls must match the length and 720p grid")
        point, lost = None, []
    else:
        from .more_inputs import sammodel, track

        q = disparity(args, rgb)
        point = select_point(
            rgb, q, roi, args.point, args.subject,
            dino_repo=args.dinov2_repo or args.third_party / "dinov2-depthsplat-r13",
            dino_checkpoint=args.dinov2_checkpoint,
        )
        torch.cuda.empty_cache()
        instance = sammodel(
            bundle=args.sam2_root or args.third_party / "ext-sam2-20261216",
            checkpoint=args.sam2_checkpoint,
        )
        m, lost = track(instance, args.dest, rgb, point)
        if args.subject == "conservative" and args.point is None and len(point) > 1:
            from src.ff_semantic_seed import consistent_support

            single, missed = track(instance, args.dest, rgb, point[0])
            test = consistent_support(single, m, missed, lost)
            diagnostic["track_gate"] = test
            if not test["use_expanded"]:
                point, m, lost = point[0], single, missed
        del instance
        torch.cuda.empty_cache()

    def lens(guide):
        f = focus_curve(guide, m)
        far, _ = background_plane(guide, f, m)
        return reframe(guide, f, m, far, 8.0, RADIUS)

    if args.fallback_vda:
        # Keep one decision, the same tracked mask and the same lens for all frames.
        try:
            profile, near, end = lens(q)
            cost = focus_cost(profile, m, near, RADIUS)
        except ValueError as error:
            if str(error) not in (
                "No observed background behind the focus",
                "Subject and background disparities are indistinguishable",
            ):
                raise
            cost = None
        selected = choose_prior({"dpL": cost, "vda": None})["primary"]
        diagnostic.update(requested_prior="dpL", foreground_mae_px=cost, limit_px=1.0)
        if selected == "vda":
            fallback = copy(args)
            fallback.prior = "vda"
            q = disparity(fallback, rgb)
            profile, near, end = lens(q)
    else:
        profile, near, end = lens(q)
    if args.prepared is None:
        np.savez_compressed(args.dest / "controls.npz", q=q, masks=m)
    first, last = args.sweep or (max(1, n // 5), n + 1 - max(1, n // 5))
    focus, t = pull_curve(near, end, first, last)
    if args.hold:
        t.fill(float(args.hold == "far"))
        focus = near + t * (end - near)
    return (
        q,
        m,
        profile,
        near,
        end,
        focus,
        t,
        {
            "click": point,
            "prompt_source": "cached" if args.prepared else "automatic" if args.point is None else "user",
            "misses": lost,
            "auto_strategy": args.subject if args.prepared is None and args.point is None else None,
            "prior": selected,
            **diagnostic,
            "focus": focus.tolist(),
            "amount": t.tolist(),
        },
    )


def motion(args, rgb, ctrl, disk, log):
    q, m, profile, anchor, _, _, amount, _ = ctrl
    occ, areas = use_blocker(profile, m, anchor)
    log["occluder"] = bool(occ)
    log["support"] = areas
    refined = restore(ExposureQuery(), file(args, "motion"))
    plate = restore(ShutterPlate(), file(args, "plate"))
    blocker = restore(NearLayer(), file(args, "near")) if occ else None
    raft, trans = load_raft(args.raft_checkpoint)
    z = np.stack([resize(v) for v in q])
    mask = np.stack(
        [cv2.resize(v.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0 for v in m]
    )
    for j, bank in stream_banks(
        rgb, z.astype("f") / 255, mask, raft, trans, reuse=args.reuse_flow, compact=args.compact_flow
    ):
        x = rgb[j]
        guide = resize(profile[j].astype("f") / 255.0)
        ref = predict(
            plate, x[:, :, ::-1].copy(), mask[j], guide, float(anchor[j]), 0.8 * RADIUS, blocker=blocker
        )
        sensors = fields(x, mask[j], z[j], [])
        signal = torch.as_tensor(sensors, device="cuda").permute(2, 0, 1)[None]
        pred = refined(layers(ref), signal, bank)[0]
        if j in args.snapshot:
            from src.ff_gs_scene import LocalGS

            path = args.dest / f"scene-{j:05}.npz"
            LocalGS.encode(pred, filtered=True).store(path)
            log.setdefault("scenes", []).append(
                {
                    "file": path.name,
                    "focus": 1.0 - float(amount[j]),
                    "unit_radius": 6.4,
                    "layers": 3 if occ else 2,
                }
            )
        yield [
            decode(pred, float(amount[j]), disk, "adaptive", True, radius=6.4 * scale)
            for scale in args.scales
        ]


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
        image, fps, original, roi = read_clip(args.source, args.limit)
    if args.snapshot and (
        args.engine != "motion" or min(args.snapshot) < 0 or max(args.snapshot) >= len(image)
    ):
        raise ValueError("Supply existing zero-based motion frame indices")
    if args.align_windows and not 17 <= len(image) <= 28:
        raise ValueError("Alignment is a two-window diagnostic for 17 to 28 frames")
    # Fail before running the depth/segmentation front end. The near layer is conditional.
    if args.engine == "motion":
        file(args, "motion")
        file(args, "plate")
    elif args.engine in ("given", "adaptive"):
        file(args, "ordered" if args.engine == "given" else "light")
    args.dest.mkdir(parents=True)
    log = {
        "engine": args.engine,
        "samples": None if args.engine == "atb" else args.samples,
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
    if args.engine == "given":
        ctrl = None
    else:
        ctrl = controls(args, image, roi)
        log.update(ctrl[-1])
        if args.engine != "atb":
            image = np.stack([resize(x) for x in image])
    disk = (
        None
        if args.engine == "atb"
        else pupil(args.samples, 1.0, device="cuda", dtype=torch.float32, scheme="split")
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
        for i, outputs in enumerate(source(args, image, ctrl, disk, log)):
            for index, frame in enumerate(outputs):
                if args.scales[index] == 0:
                    delta = int(cv2.absdiff(frame, image[i]).max())
                    if delta:
                        raise ValueError(("Closed pupil mismatch", i, delta))
                shot = np.ascontiguousarray(frame[y : y + h, x : x + w])
                if not cv2.imwrite(
                    str(args.dest / f"take-{index:02}/{i:05}.png"),
                    shot[:, :, ::-1],
                    [cv2.IMWRITE_PNG_COMPRESSION, 1],
                ):
                    raise OSError(args.dest)
                writers[index].append_data(shot)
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
    p.add_argument("--prior", choices=["dp", "dpS", "dpB", "dpL", "vda"], default="dp")
    p.add_argument(
        "--point",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        help="Normalized subject position, automatic by default",
    )
    p.add_argument(
        "--subject",
        choices=["motion", "semantic", "multiple", "conservative"],
        default="motion",
        help="Automatic point strategy. Semantic uses frozen DINOv2-S/14 and motion. Multiple covers its leading connected component",
    )
    p.add_argument("--prepared", type=Path, help="q + masks on 1280x720, or q + focus + K for given")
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
    p.add_argument("--samples", type=int, default=32)
    args = p.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        p.error("Select one CUDA device explicitly")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if not args.source or not args.dest:
        p.error("Select source and destination")
    if args.engine == "atb" and (args.scales != [1.0] or args.samples != 32 or args.preserve):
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
    if args.hold and args.sweep:
        p.error("Use one focus trajectory")
    if args.prepared and args.point:
        p.error("Choose cached controls or a point")
    if args.limit is not None and args.limit < 5:
        p.error("At least five frames are required")
    if not 1 <= args.samples <= 256 or (args.samples > 1 and args.samples % 2):
        p.error("Use one sample or an even number of samples up to 256")
    if args.fps is not None and not 0 < args.fps <= 240:
        p.error("Provide a positive output frame rate, up to 240")
    run(args)
