"""Clip-level fixed-focus aperture adjustment, independent of evaluated outputs."""

import math
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np


def check(args):
    option = args.input_aperture_ratio
    if option is None:
        if args.aperture_weights:
            raise ValueError("--aperture-weights requires --input-aperture-ratio auto")
        return
    if args.rack_focus:
        raise ValueError("--input-aperture-ratio assumes one fixed focus. It cannot be used with --rack-focus.")
    if option != "auto":
        try:
            args.input_aperture_ratio = float(option)
        except (ValueError, TypeError):
            raise ValueError("Expected auto or an input-to-target radius ratio in [0,1]") from None
        if not 0 <= args.input_aperture_ratio <= 1:
            raise ValueError("The input-to-target radius ratio must lie in [0,1]")
        if args.aperture_weights:
            raise ValueError("--aperture-weights requires --input-aperture-ratio auto")
        return
    if args.geometry != "local":
        raise ValueError("Automatic estimation uses the local virtual camera. Use --preset local32.")
    args.aperture_weights = args.aperture_weights or (
        Path(__file__).resolve().parents[2] / "outputs/route3-ff-input-aperture-2026-12-17/aug/net.pt"
    )
    if math.isfinite(args.f_number) and not args.aperture_weights.is_file():
        raise ValueError("Missing input aperture model. Supply --aperture-weights.")


def processed_stop(stop, used):
    if not stop > 0 or not 0 <= used <= 1:
        raise ValueError("Expected a positive f-number and fraction of variance from [0,1]")
    return stop / math.sqrt(1.0 - used) if used < 1.0 else math.inf


def calibrate(args, root, clip, q, focus, masks, strength, video_images):
    """The requested focus is untouched. Report both requested and added apertures."""
    from src.ff_input_aperture import InputAperture, estimate, patches

    start = time.monotonic()
    state = {"request": args.input_aperture_ratio}
    stop = args.f_number
    if math.isinf(stop):
        return stop, dict(state, applied_f_number="closed", estimated=False)
    if args.input_aperture_ratio == "auto":
        from route3_ff_motion.render import restore

        n, h, w = q.shape
        chosen = np.rint(np.linspace(0, n - 1, min(11, n))).astype(int).tolist()

        def fields():
            with ExitStack() as stack:
                if clip.get("reopen_video"):
                    it = video_images(args.video, n, (w, h))
                    stack.callback(it.close)
                    rows = ((j, x) for j, x in enumerate(it) if j in chosen)
                else:
                    rows = ((j, cv2.imread(str(root / f"input/{j + 1:05}.png"))) for j in chosen)
                for j, bgr in rows:
                    if bgr is None or bgr.shape != (h, w, 3):
                        raise ValueError("Expected an RGB frame registered to the disparity grid")
                    yield patches(bgr[:, :, ::-1], masks[j], q[j], float(focus[j]), strength * 1.4 / stop)

        net = restore(InputAperture(), args.aperture_weights)
        info = estimate(net, fields())
        if len(info["per_frame"]) != len(chosen):
            raise ValueError("Missing frames when estimating input defocus")
        state.update(info, indices=[k + 1 for k in chosen], estimated=True, weights=str(args.aperture_weights))
    else:
        ratio = args.input_aperture_ratio
        state.update(ratio=ratio, used=ratio**2, remaining=math.sqrt(1 - ratio**2), estimated=False)
    new = processed_stop(stop, state["used"])
    state.update(applied_f_number="closed" if math.isinf(new) else new, seconds=time.monotonic() - start)
    return new, state


def edge_radius(state, q, focus, masks, strength, lens_setting, stop):
    """Choose the same footprint as the background-radius control on this grid."""
    from src.ff_disparity import background_gain

    if not 0 < state.get("used", 0) < 1 or not math.isfinite(stop):
        return None
    if lens_setting is not None:
        radius = lens_setting["applied_px"]
    else:
        if not any(np.any((d < float(f) * 255.0) & ~m) for d, f, m in zip(q, focus, masks, strict=True)):
            return None
        radius = background_gain(q, focus, masks, strength, strength)["native_px"]
    return radius * (1.4 / stop)


def fuse_edges(raw, full, corrected, q, focus, mask, strength, stop, state):
    from src.ff_input_aperture import discontinuity, dual

    signed = (q - focus) * strength
    gate = discontinuity(signed * (1.4 / stop), mask, state["edge_radius_px"], subject_limit=0.5 * 1.4 / stop)
    return dual(raw, full, corrected, state["used"], gate)
