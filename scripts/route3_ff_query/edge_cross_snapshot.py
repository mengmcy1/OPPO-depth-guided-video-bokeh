"""Locate the residual contour in a real camera snapshot, including the closed lens.

Measurements isolate one stage at a time. The display ROI and statistics
do not enter detection, depth selection, colors or the lens. No synthetic
or human target is loaded.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.aperture_renderer import srgb_to_linear
from src.ff_aperture_motion import patch
from src.ff_disparity import RADIUS as STRENGTH
from src.ff_gs_scene import LocalGS
from src.ff_quadrature import pupil
from src.ff_query_flow import raw_flow, source_indices
from src.ff_query_inference import RADIUS, colors, resize
from src.ff_step_inference import refine_support, store_patch
from src.ff_step_layers import propose
from src.ff_surface_video import render_byte
from src.ff_video_io import dump, read_clip, read_controls
from src.ff_video_models import load_raft
from src.ff_video_priors import lens_profile

from .edge_cross_probe import models


def save(path, array):
    if array.dtype != np.uint8:
        raise ValueError("Only RGB8 or mask")
    ok, buf = cv2.imencode(".png", array[:, :, ::-1] if array.ndim == 3 else array)
    if not ok:
        raise OSError(path)
    with path.open("xb") as handle:
        handle.write(buf)


def diagnostics(im, original, band):
    def hf(x):
        y = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype("f")
        return cv2.Laplacian(y, cv2.CV_32F)

    d = cv2.absdiff(im, original)
    v = abs(hf(im))[band]
    return dict(
        mae=float(d.mean()),
        pixels=int(d.max(2).astype(bool).sum()),
        max=int(d.max()),
        absolute_laplacian=float(v.mean()),
        p95=float(np.quantile(v, 0.95)),
    )


@torch.inference_mode()
def one(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    start = time.monotonic()
    folder = args.dest
    folder.mkdir(exist_ok=False, parents=True)
    inputs, *_ = read_clip(args.source, None)
    q, m = read_controls(args.controls, inputs.shape[:3])
    video = np.stack([resize(g) for g in inputs])
    guide, anc, _ = lens_profile(q, m)
    j = args.frame - 1
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    view = LocalGS.load(args.scene)
    x = video[j]
    pin = render_byte(view, disk[:1], 1.0, 0.0)
    np.testing.assert_array_equal(pin, x)
    save(folder / "raw.png", pin)
    rgb = torch.as_tensor(x, device="cuda").permute(2, 0, 1)[None].float() / 255
    d = resize(guide[j].astype("f") / 255.0)
    height = torch.as_tensor((d - float(anc[j])) * (0.8 * STRENGTH), device="cuda")[None, None]
    tracked = cv2.resize(m[j].astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
    exclusion = torch.as_tensor(tracked, device="cuda")[None, None] | (view.front.texture[None, 3:4] > 0.01)
    if view.blocker is not None:
        exclusion |= view.blocker.texture[None, 3:4] > 0.01
    if view.middle is not None:
        exclusion |= view.middle.texture[None, 3:4] > 0.01
    nets = models(args.models)

    def fit(cross):
        return propose(rgb, height, exclusion, RADIUS, nets[0], verifier=nets[1], crossing=cross)

    orig = fit(False)
    alt = fit(True)
    if alt is None:
        raise ValueError("No crossing measured")
    flow = raw_flow(*load_raft(), x, video[source_indices(j, len(video))], pairs=1).cpu().numpy()
    match, _ = refine_support(alt, flow, height, None, x)
    unit = 1.5 * RADIUS
    cloud = patch(alt, height, torch.ones_like(height), disk, maximum=unit)
    store_patch(folder / "candidate.npz", cloud)
    roi = cloud.roi

    def as_np(t):
        return t[0, 0].float().cpu().numpy()

    weights = {
        "net": alt.support,
        "review": alt.support * alt.learned,
        "motion": alt.support * alt.learned * match,
    }
    if orig is not None:
        weights["nominal"] = orig.support * orig.learned
    for k, w in weights.items():
        save(folder / (k + "-weight.png"), np.rint(255 * as_np(w)).astype("uint8"))
    for k, y in dict(
        height=height, near=alt.near, far=alt.far, disparity=(view.rear.disparity[None, None] - 1) * RADIUS
    ).items():
        field = (as_np(y) / 32 + 0.5).clip(0, 1)
        img = cv2.applyColorMap(np.rint(field * 255).astype("uint8"), cv2.COLORMAP_TURBO)
        save(folder / (k + ".png"), img[:, :, ::-1])
    region = np.zeros_like(tracked)
    region[:200, 497:907] = True
    # One fixed narrow source band for all methods, not a quality target.
    band = region & (as_np(alt.distance) < 2.5) & (abs(as_np(height)) <= 1.5)
    if not band.any():
        raise ValueError("No thin, near-focus transition")
    save(folder / "band.png", band.astype("uint8") * 255)
    summary = dict(
        focal_band=int(band.sum()),
        regions={
            k: dict(full=float(v.sum()), roi=float(as_np(v)[region].sum()), band=float(as_np(v)[band].mean()))
            for k, v in weights.items()
        },
        shots={},
    )
    for label, f, scale in [("closed", 1.0, 0.0), ("hold", 1.0, 1.0), ("wide", 1.0, 1.5), ("far", 0.0, 1.0)]:
        radius = scale * RADIUS
        samples = disk[:1] if scale == 0 else disk
        base = render_byte(view, samples, f, radius, cull=True)
        if label == "hold":
            im = cv2.imread(str(args.scene.parent / f"take-00/{j:05}.png"))[:, :, ::-1]
            np.testing.assert_array_equal(base, im)
        values = {"base": base}
        source = srgb_to_linear(torch.as_tensor(base[roi], device="cuda").float() / 255.0)
        corrected = cloud.paint(samples, radius, f, pin=True)
        for key in ("net", "review", "motion"):
            result = base.copy()
            result[roi] = colors(torch.lerp(source, corrected, weights[key][0, 0][roi][..., None]))
            if not scale:
                np.testing.assert_array_equal(result, x)
            assert not cv2.absdiff(result, base)[tracked].any()
            values[key] = result
        summary["shots"][label] = {k: diagnostics(v, base, band) for k, v in values.items()}
        for k, v in values.items():
            save(folder / f"{label}-{k}.png", v)
        print(label, summary["shots"][label], flush=True)
    dump(folder / "summary.json", summary)
    print("seconds", time.monotonic() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "controls", "scene", "models", "dest"):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument("--frame", type=int, default=27)
    one(parser.parse_args())
