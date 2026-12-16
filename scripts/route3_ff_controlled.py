"""Keep RGB, VDA control and point track identical to ATB, then use v3 rear predictions and 3DGS.

The point-track protection is explicit. This is a diagnostic using an extra
depth network. No per-video training, manual masks or ATB output are used.
"""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import CODES, OUT, origin, put
from route3_ff_track import extend_background
from route3_ff_video import from_cache
from route3_ff_visuals import writer

from src.aperture_renderer import linear_to_srgb
from src.ff_detail import lift
from src.ff_disparity import disparity_surfaces
from src.ff_matte import estimate_silhouette
from src.ff_splat import build_frame, integrate

# Previously fitted plane response, W4/D2, in the 2026-11-30 dev15 record.
SLOPE = 1.2487796264658388
RADIUS = 16 * SLOPE * 1280 / 1024


@torch.inference_mode()
def render(code):
    folder = OUT / code
    data = folder / "input"
    dest = folder / "vda"
    dest.mkdir()
    root = origin(code)
    with np.load(root / "track.npz") as f:
        masks = f["masks"]
    with np.load(data / "controls.npz") as f:
        q, zf = f["q"], f["focus"]
    assert q.shape == masks.shape and len(zf) == len(q)
    started = time.monotonic()
    rows = []
    with writer(dest / "bokeh.mp4", 24) as movie:
        for i, small, f in from_cache(root, len(q)):
            source = cv2.imread(str(data / f"{i + 1:05d}.png"))
            rgb, f = lift(source, small, f, (0, 112, 512, 288), (1280, 720))
            mask = masks[i]
            lens = float(f["K"][0, 0]) * 0.025 / 1.4
            f, focus = disparity_surfaces(f, q[i].astype("f") / 255, float(zf[i]), RADIUS, lens, mask)
            # Extend the hidden colours only. Never replace a foreground
            # occluder or change the VDA control outside the subject.
            extra, _ = extend_background(f, mask, rgb, focus, radius_px=int(np.ceil(RADIUS * zf[i])))
            f["z2"] = np.where(mask, extra["z2"], f["z2"])
            f["rear"] = np.where(mask[:, :, None], extra["rear"], f["rear"])
            matte = estimate_silhouette(rgb, mask, f["z"], focus, focus, lens, 0.5)
            intended = (q[i].astype("f") / 255 - zf[i]) * RADIUS
            intended[mask] = np.clip(intended[mask], -0.5, 0.5)
            error = float(np.max(np.abs(lens * (1 / f["z"] - 1 / focus) - intended)))
            assert error < 0.0001
            gs = build_frame(
                *[torch.as_tensor(t, device="cuda") for t in (rgb, f["K"], f["z"], f["z2"], f["rear"])],
                f["tears"],
            )
            image = integrate(gs, focus, 1.4, 32, silhouette=matte)["layers"]
            assert torch.isfinite(image).all()
            movie.append_data((linear_to_srgb(image).clamp(0, 1) * 255 + 0.5).byte().cpu().numpy())
            rows.append({"frame": i + 1, "max_error_px": error, "focus": focus})
            if i % 8 == 0:
                print(code, i + 1, round(time.monotonic() - started, 1), flush=True)
            del gs, image
    put(
        dest / "render.json",
        {
            "frames": rows,
            "seconds": time.monotonic() - started,
            "radius": RADIUS,
            "calibration": SLOPE,
            "protected": 0.5,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codes", nargs="+", choices=CODES)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    for code in parser.parse_args().codes:
        render(code)
