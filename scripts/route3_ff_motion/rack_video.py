"""Apply a continuous focus change to a single feed-forward shutter decomposition."""

import time
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_visuals import writer

from route3_ff_motion.render import restore
from src.ff_alpha import distance
from src.ff_disparity import RADIUS
from src.ff_rack import (
    background_plane,
    display,
    pull_curve,
    reframe,
    split_image,
    transport,
)
from src.ff_shutter import ShutterPlate

NEAR_WEIGHTS = Path(__file__).resolve().parents[2] / "outputs/route3-ff-stability-2026-12-17/near/net.pt"


THIN_WEIGHTS = NEAR_WEIGHTS.parents[2] / "route3-ff-balance-2026-12-17/balanced/net.pt"


def check_focus_request(args):
    """Validate the dedicated path before constructing a model or replacing files."""
    if getattr(args, "rack_thin_weights", None) and args.rack_occluder not in ("tracked", "moving"):
        raise ValueError("--rack-thin-weights requires --rack-occluder tracked or moving")
    if args.rack_focus is None:
        if (
            args.rack_flat
            or args.rack_target is not None
            or args.rack_radius is not None
            or args.rack_occluder
            or args.rack_weights
        ):
            raise ValueError("Add --rack-focus SUBJECT_FRAME BACKGROUND_FRAME to request a focus change")
        return
    start, end = args.rack_focus
    if min(start, end) < 1 or start == end:
        raise ValueError("Use distinct, positive, 1-based frame numbers for --rack-focus")
    if args.limit is not None and max(start, end) > args.limit:
        raise ValueError("Focus change falls outside --limit")
    if (
        args.version
        or args.geometry == "da3"
        or args.neighbor_background
        or args.r1
        or args.background_radius is not None
    ):
        raise ValueError(
            "Rack focus uses the local shutter model. Omit --version, DA3, --neighbor-background, --r1 and --background-radius"
        )
    if args.rack_flat and (args.rack_radius is None or args.rack_target is not None or args.focus_first):
        raise ValueError(
            "A flat two-plane portrait requires --rack-radius and has no depth target or primary-depth control"
        )
    if args.rack_target is not None and not 0 <= args.rack_target <= 1:
        raise ValueError("--rack-target must be a normalized disparity in [0, 1]")
    if args.rack_radius is not None and not 0 < args.rack_radius < float("inf"):
        raise ValueError("--rack-radius must be a finite, positive radius in output pixels")
    if args.rack_flat and args.rack_occluder:
        raise ValueError("--rack-occluder needs a depth profile. Omit --rack-flat.")
    if args.rack_weights and args.rack_occluder not in ("learned", "auto", "tracked", "moving"):
        raise ValueError("--rack-weights requires --rack-occluder auto, learned, tracked or moving")
    if args.rack_occluder in ("learned", "auto", "tracked", "moving"):
        args.rack_weights = args.rack_weights or NEAR_WEIGHTS
        if not args.rack_weights.is_file():
            raise ValueError("Missing near layer checkpoint. Supply --rack-weights.")
    if args.rack_occluder in ("tracked", "moving"):
        args.rack_thin_weights = getattr(args, "rack_thin_weights", None) or THIN_WEIGHTS
        if not args.rack_thin_weights.is_file():
            raise ValueError("Missing thin-layer checkpoint. Supply --rack-thin-weights.")
    args.preset = args.preset or "local32"


def validate_clip(args, n, w, h):
    if max(args.rack_focus) > n:
        raise ValueError(f"Requested focus change outside this {n}-frame video")
    limit = RADIUS * max(w, h) / 1280
    if args.rack_radius is not None and args.rack_radius > limit:
        raise ValueError(f"Maximum focal separation at {w} x {h} is {limit:.3f} px at f/1.4")


def planes(n, radius, strength):
    """Constant separation is determined entirely by the requested controls."""
    if n < 1 or not 0 < radius <= strength < float("inf"):
        raise ValueError("Invalid two-plane focus range")
    far = 0.5 * (1 - radius / strength)
    return np.full(n, 1 - far), far


def plan(args, root, masks, strength):
    n = len(masks)
    source = None
    count = None
    if args.rack_flat:
        q = None
        anchors, far = planes(n, args.rack_radius, strength)
    else:
        with np.load(root / "input/controls.npz") as z:
            q, anchors = z["q"], z["focus"]
        if q.shape != masks.shape or q.dtype != np.uint8 or anchors.shape != (n,):
            raise ValueError("Incompatible input cache")
        source = args.rack_target
        if source is None:
            source, count = background_plane(q, anchors, masks)
        if np.all(anchors <= source):
            raise ValueError("The requested background must be farther than the tracked subject")
        if args.rack_radius is not None:
            q, anchors, far = reframe(q, anchors, masks, source, args.rack_radius, strength)
        else:
            far = source
    path, t = pull_curve(anchors, far, *args.rack_focus)
    info = {
        "subject_frame": args.rack_focus[0],
        "background_frame": args.rack_focus[1],
        "selected_disparity": source,
        "background_support": count,
        "background_plane": far,
        "flat": args.rack_flat,
        "requested_radius_px": args.rack_radius,
        "ramp": "smoothstep on inverse depth, 1-based indices",
        "amount": t.tolist(),
        "anchor": anchors.tolist(),
        "focus": path.tolist(),
        "subject_radius_px": ((anchors - path) * (strength * 1.4 / args.f_number)).tolist(),
    }
    return q, anchors, path, info


def predict(net, bgr, mask, q, anchor, strength, *, flat_radius=None, blocker=None):
    """No destination plane or aperture involved in reconstruction."""
    raw = (
        torch.as_tensor(np.ascontiguousarray(bgr[:, :, ::-1]), device="cuda").float().permute(2, 0, 1)[None]
        / 255.0
    )
    dist = torch.as_tensor(distance(mask), device="cuda")[None, None].clamp(-120, 120)
    if flat_radius is None:
        value = torch.as_tensor(q, device="cuda", dtype=torch.float32)[None, None]
        signed = strength * (value - anchor)
    else:
        signed = torch.zeros_like(dist)
    scene = split_image(net, raw, dist, signed, anchor, strength, extend=False)
    if blocker is not None:
        from src.ff_rack_near import add_near

        if flat_radius is not None:
            raise ValueError("Cannot infer occlusion order from a flat portrait")
        track = torch.as_tensor(mask, device="cuda").float()[None, None]
        scene = add_near(scene, blocker, raw, track, signed)
    if flat_radius is not None:
        scene = scene._replace(gap=torch.full_like(scene.gap, flat_radius))
    return scene


def pixels(scene, focus, *, samples, scheme, stop=1.4):
    value = transport(scene, focus, samples=samples, scheme=scheme, stop=stop)["forward"]
    if not torch.isfinite(value).all():
        raise ValueError("Non-finite rack focus output")
    return (display(value) * 255 + 0.5).byte().cpu().numpy()


@torch.inference_mode()
def render(args, root, clip, video_images):
    with np.load(root / "track.npz") as z:
        masks = z["masks"]
    if masks.ndim != 3 or masks.dtype != bool or len(masks) != clip["count"]:
        raise ValueError("Invalid subject masks")
    n, h, w = masks.shape
    validate_clip(args, n, w, h)
    strength = RADIUS * max(w, h) / 1280
    q, anchors, path, info = plan(args, root, masks, strength)
    net = restore(ShutterPlate(), args.r2)
    active = args.rack_occluder
    if active in ("auto", "tracked", "moving"):
        from src.ff_rack_near import use_blocker

        detected, sizes = use_blocker(q, masks, anchors)
        info["crossing_cells"] = sizes
        active = "learned" if detected else None
    blocker = active
    if blocker == "learned":
        from src.ff_near import NearLayer

        blocker = restore(NearLayer(), args.rack_weights)

    def frames():
        if clip.get("reopen_video"):
            with closing(video_images(args.video, n, (w, h))) as frames_in:
                yield from frames_in
        else:
            for j in range(n):
                img = cv2.imread(str(root / "input" / f"{j + 1:05d}.png"))
                if img is None or img.shape[:2] != (h, w):
                    raise ValueError("Invalid input during rack focus")
                yield img

    history = alternate = None
    rate = args.fps or clip.get("fps", 24.0)
    torch.cuda.reset_peak_memory_stats()
    if args.png:
        (args.output / "frames").mkdir()
    t0 = time.monotonic()
    if active == "learned" and args.rack_occluder in ("tracked", "moving"):
        from src.ff_near_track import LayerTracks

        history = LayerTracks(compensate=args.rack_occluder == "moving")
        alternate = restore(NearLayer(infer_missing=True), args.rack_thin_weights)
        with closing(frames()) as items:
            for j, img in enumerate(items):
                field = (q[j].astype("f") / 255.0 - float(anchors[j])) * strength
                rgb = (
                    torch.as_tensor(np.ascontiguousarray(img[:, :, ::-1]), device="cuda")
                    .float()
                    .permute(2, 0, 1)[None]
                    / 255
                )
                track = torch.as_tensor(masks[j], device="cuda").float()[None, None]
                signed = torch.as_tensor(field, device="cuda")[None, None]
                pred = alternate(rgb, track, signed)
                history.observe(
                    masks[j], pred.opacity[0, 0].cpu().numpy(), field, pred.radius[0, 0].cpu().numpy()
                )
            del rgb, track, signed, pred
        info["layer_tracks"] = history.summary()
        if history.compensate:
            info["translated_links"] = len(history.translated)
            info["translated_links_used"] = sum(
                int(history.weights[k] > 0) for _, k, _, _ in history.translated
            )
        info["association_s"] = time.monotonic() - t0
        if info["layer_tracks"]["used"]:
            active = args.rack_occluder
    with writer(args.output / "bokeh.mp4", rate) as movie, closing(frames()) as items:
        for i, (mask, bgr) in enumerate(zip(masks, items, strict=True)):
            name = f"{i + 1:05d}.png"
            field = None if q is None else q[i].astype("f") / 255.0
            scene = predict(
                net,
                bgr,
                mask,
                field,
                float(anchors[i]),
                strength,
                flat_radius=args.rack_radius if q is None else None,
                blocker=blocker if history is None else history.predictor(i, blocker, alternate),
            )
            out = pixels(scene, float(path[i]), samples=args.samples, scheme=args.pupil, stop=args.f_number)
            if np.isinf(args.f_number):
                np.testing.assert_array_equal(out, bgr[:, :, ::-1])
            movie.append_data(out)
            if args.png and not cv2.imwrite(str(args.output / "frames" / name), out[:, :, ::-1]):
                raise OSError("Cannot save refocused frame")
            if (i + 1) % 10 == 0 or i + 1 == n:
                print("Rack focus", i + 1, "/", n, flush=True)
    skip = bool(args.no_cache and args.rack_flat)
    return {
        "render_and_encode_s": time.monotonic() - t0,
        "peak_render_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "fps": rate,
        "count": n,
        "shape": [w, h],
        "f_number": "closed" if np.isinf(args.f_number) else args.f_number,
        "version": "rack",
        "preset": args.preset,
        "geometry": "local",
        "camera_coordinates": "virtual",
        "reopened_video": bool(clip.get("reopen_video")),
        "samples": args.samples,
        "pupil": args.pupil,
        "aperture_filter": "source only",
        "shutter_weights": str(args.r2),
        "occluder_request": args.rack_occluder,
        "occluder": active,
        "near_weights": str(args.rack_weights) if active in ("learned", "tracked", "moving") else None,
        "thin_weights": str(args.rack_thin_weights) if history is not None else None,
        "cached": bool(args.reuse),
        "disparity_used": q is not None,
        "estimated_vda": not (skip or args.reuse),
        "rack_focus": info,
    }
