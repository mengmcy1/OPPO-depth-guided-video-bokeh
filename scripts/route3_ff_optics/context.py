"""Long-baseline observations for an otherwise identical surface reader.

One extra VDA window per clip. Only the two endpoint queries are saved. The
central input, prompt, target camera and split are unchanged. No labels are
needed to align depth scales, compute optical flow or select observations.
"""

import time

import cv2
import numpy as np
import torch

from route3_ff_optics.data import DATA, OUT, dump, image, split
from route3_ff_optics.prepare import flow_candidates

FRAMES = (1, 6, 11, 16, 21, 26, 30, 35, 40, 45, 50, 55, 60)


def calibrate(q, target):
    """Affine match using the shared central frame's two disparity quantiles."""
    a, b = np.quantile(q[6], [0.05, 0.95])
    u, v = np.quantile(target, [0.05, 0.95])
    scale = 1.0 if b - a < 1 else float((v - u) / (b - a))
    result = np.clip(np.rint((q.astype("f") - a) * scale + u), 0, 255).astype("uint8")
    return result, {
        "scale": scale,
        "bias": float(u - scale * a),
        "mae": float(np.mean(abs(result[6].astype("f") - target))),
    }


@torch.inference_mode()
def cache():
    from route3_v2data_baseline_dev3_methods import unit_range
    from route3_v2data_bokeh_dev15_video import load_video_depth_model

    net, rev = load_video_depth_model()
    t0 = time.monotonic()
    dest = OUT / "context"
    dest.mkdir(exist_ok=True)
    for i, name in enumerate([s for group in split() for s in group]):
        if (dest / (name + ".json")).exists():
            continue
        unit = DATA / "units/training" / name
        x = np.load(OUT / "batch" / name / "x.npy", mmap_mode="r")
        batch = np.stack([image(unit, k) for k in FRAMES])
        np.testing.assert_array_equal(batch[6], x[:, :, :3])
        prior, _ = net.infer_video_depth(batch, 1, input_size=518, device="cuda", fp32=False)
        q, scale = calibrate((unit_range(prior) * 255).astype("uint8"), x[:, :, 3])
        observations = [flow_candidates(batch[6], x[:, :, 3], batch[t], q[t]) for t in (0, -1)]
        with (dest / (name + ".npy")).open("xb") as fp:
            np.save(fp, np.concatenate(observations, axis=2))
        dump(dest / (name + ".json"), dict(author_commit=rev, frames=FRAMES, central=30, **scale))
        if (i + 1) % 10 == 0 or (i + 1) == 295:
            print(i + 1, name, round(time.monotonic() - t0, 2), flush=True)


def local_bank(x):
    """A trained, equal-capacity control with no additional RGB frames."""
    views = []
    # Keep a valid slot only at in-bounds image locations.
    for dy, dx in [(-3, 0), (3, 0), (0, -3), (0, 3)]:
        item = x[:, :4].roll((dy, dx), (-2, -1))
        conf = torch.full_like(x[:, :1], 255)
        if dy:
            conf[:, :, slice(None, dy) if dy > 0 else slice(dy, None)] = 0
        if dx:
            conf[:, :, :, slice(None, dx) if dx > 0 else slice(dx, None)] = 0
        views.extend([item, conf])
    return torch.cat([x[:, :5], *views], dim=1)


def candidates(x, wide, mode):
    if mode == "local":
        return local_bank(x)
    if mode == "short":
        return x
    if mode not in ("long", "both") or wide is None:
        raise ValueError("Expected the two or four actual source observations")
    return torch.cat([x[:, :5] if mode == "long" else x, wide], 1)


def full_frame(name, x, mode):
    if mode == "local":
        return local_bank(x)
    if mode == "short":
        return x
    wide = np.load(OUT / "context" / (name + ".npy"))
    tensor = torch.as_tensor(wide, device=x.device).permute(2, 0, 1)[None]
    return candidates(x, tensor, mode)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cache()
