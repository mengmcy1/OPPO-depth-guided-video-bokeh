"""Separate within-window defocus changes from an actual crossfade on libby."""

import argparse
import json
from unittest.mock import patch

import cv2
import numpy as np
import torch
from route3_ff_atb import put, quantize

from route3_ff_motion.camera_report import HOME as PREVIOUS
from route3_ff_motion.window_check import data
from src.ff_video_windows import starts, video_depth

HOME = PREVIOUS.parent / "route3-ff-stability-2026-12-17"
CODES = ("original", "left", "right", "half")


def read(p):
    return json.loads(p.read_text())


def controls(q, track):
    return np.array([round(float(a[b].mean() / 255), 5) for a, b in zip(q, track, strict=True)])


@torch.inference_mode()
def collect():
    from route3_v2data_bokeh_dev15_video import load_video_depth_model

    from src.ff_video_memory import defer_high_resolution

    net, _ = load_video_depth_model()
    defer_high_resolution(net)
    from video_depth_anything import video_depth as upstream

    saved = []
    original = upstream.get_interpolate_frames

    def capture(before, after):
        saved.append((np.stack(before), np.stack(after)))
        return original(before, after)

    frames, masks = data("libby")
    assert starts(len(frames)) == (0, 22)
    # This spy is scoped to the worker invocation. Return values are unchanged.
    with patch.object(upstream, "get_interpolate_frames", capture):
        depth = video_depth(net, frames)
    assert len(saved) == 1
    left, right = saved[0]
    assert len(left) == len(right) == 8
    np.testing.assert_array_equal(depth[24:32], original(list(left), list(right)))
    folder = PREVIOUS.parent / "route3-ff-reveal-2026-12-17/cache/libby"
    with np.load(folder / "input/controls.npz") as z:
        np.testing.assert_array_equal(quantize(depth), z["q"])
        np.testing.assert_array_equal(controls(z["q"], masks), z["focus"])
    coords = read(PREVIOUS / "rail.json")["frames"]
    region = slice(25, 28)
    raw = {
        "original": depth[region],
        "left": left[1:4],
        "right": right[1:4],
        "half": left[1:4] * 0.5 + right[1:4] * 0.5,
    }
    lo, hi = depth.min(), depth.max()
    details = {}
    for k, values in raw.items():
        u = (values - lo) / (hi - lo)
        q = (255 * u.clip(0.0, 1.0)).astype(np.uint8)
        details["q_" + k] = q
        details["focus_" + k] = controls(q, masks[region])
        features = []
        for i, point in enumerate(coords):
            assert point["j"] == 26 + i
            x, y = point["x"], point["y"]
            features.append(u[i, y : y + 85, x - 7 : x + 8].astype("d") - u[i][masks[25 + i]].mean(dtype="d"))
        details["delta_" + k] = np.stack(features)
        details["clipped_" + k] = np.array([np.mean((f < 0) | (f > 1)) for f in u])
    with (HOME / "post-windows.npz").open("xb") as f:
        np.savez_compressed(f, **details)


def contribution(features, weights):
    adjacent = []
    for i in range(2):
        a, b = weights[i : i + 2]
        l, r = features["left"], features["right"]
        within = (1 - (a + b) / 2) * (l[i + 1] - l[i]) + (a + b) / 2 * (r[i + 1] - r[i])
        fading = (b - a) * 0.5 * ((r[i + 1] - l[i + 1]) + (r[i] - l[i]))
        delta = features["original"][i + 1] - features["original"][i]
        np.testing.assert_allclose(delta, within + fading, atol=1e-5, rtol=0)
        adjacent.append(
            {
                k: [float(t.mean()), float(abs(t).mean())]
                for k, t in (("actual", delta), ("within_windows", within), ("changing_weights", fading))
            }
        )
    return adjacent


@torch.inference_mode()
def render():
    from route3_ff_controlled import RADIUS

    from route3_ff_motion.camera import NETS, Clip
    from route3_ff_motion.rail import panels
    from route3_ff_motion.render import Render

    clip = Clip("libby")
    net = Render(
        HOME / "raster",
        {**NETS, "weights": PREVIOUS / "matched/net.pt"},
        ("adaptive",),
        device_controls=True,
        prune=True,
        compact=True,
    )
    coords = read(PREVIOUS / "rail.json")["frames"]
    region = []
    vals = {k: [] for k in CODES}
    with np.load(HOME / "post-windows.npz") as d:
        for j, point in enumerate(coords):
            idx, x, y = point["j"], point["x"], point["y"]
            rgb, m, q, fd, adj = clip.frame(idx - 1)
            sl = np.s_[y : y + 85, x - 20 : x + 21]
            case = {"raw": rgb[sl][:, :, ::-1]}
            for key in CODES:
                u = d["q_" + key][j].astype("f") / 255
                f = float(d["focus_" + key][j])
                if key == "original":
                    np.testing.assert_array_equal(u, q)
                    assert f == fd
                out = net(rgb, None, None, m, u, f, adjacent=adj, strength=RADIUS, samples=32, scheme="split")[
                    "adaptive"
                ]
                case[key] = out[sl].copy()
                dr = (u[sl][:, 13:28] - f) * RADIUS
                vals[key].append([float(dr.mean()), float(np.median(dr))])
                if key == "original":
                    with np.load(PREVIOUS / f"show/libby-{idx:03}.npz") as z:
                        a, b, h, w = z["box"]
                        np.testing.assert_array_equal(out[a : a + h, b : b + w], z["S32"])
            region.append(case)
        weights = [1.0 / 7, 2.0 / 7, 3.0 / 7]
        budget = contribution({k: d["delta_" + k] * RADIUS for k in CODES}, weights)
        clipped = {k: float(d["clipped_" + k].mean()) for k in CODES}
    scores = panels(region)
    summary = {
        "condition": "Fixed video normalization, refocus on the original track. Defocus budget in real-valued pixels before byte quantization. Report registered 15x85 centre, 41x85 strip.",
        "center_columns": ["mean_px", "median_px"],
        "centre": vals,
        "blend_weights": weights,
        "clipped_fraction": clipped,
        "interval_columns": ["signed_mean_px", "mean_abs_px"],
        "attribution": budget,
        "added_luma": {k: [s["centre"][0], s["band"][0]] for k, s in scores.items()},
    }
    put(HOME / "post-window-scores.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["collect", "render"])
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    (collect if args.task == "collect" else render)()
