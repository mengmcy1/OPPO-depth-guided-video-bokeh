"""Stage the synthetic videos using the same frozen RGB stack as the real probes."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

MOVIE = ROOT / "outputs/route3-ff-motion-2026-12-17/movies"
N = 11
KEYS = [f"sequence-{i:02d}" for i in range(16)]


def track(root, weights):
    from route3_ff_track import subject_track
    from route3_ff_video import letters

    scene = json.loads((root / "scene.json").read_text())
    folder = root / "inputs"
    folder.mkdir()
    src = root / "input"
    src.mkdir()
    frames = []
    for j in range(N):
        with np.load(root / f"frames/{j:03d}.npz") as a:
            bgr = a["raw"][:, :, ::-1].copy()
        x, box = letters(bgr)
        assert box == (0, 112, 512, 288)
        np.save(folder / f"{j:06d}.npy", x)
        if not cv2.imwrite(str(src / f"{j + 1:05d}.png"), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
            raise OSError(root)
        frames.append((bgr, 24.0))
    point = tuple(np.array(scene["click"]) / [1279.0, 719.0])
    clip = {"count": N, "roi": box, "window": 11, "bridge": False, "process_res": 392}
    m = subject_track(root, clip, point, weights, root / "sam", iter(frames), (1280, 720))
    masks = np.stack([m[i] for i in range(N)])
    np.savez(root / "track.npz", masks=masks)
    put(root / "clip.json", dict(clip, point=point, counts=masks.sum((1, 2)).tolist()))


def estimate_depth(
    root, model, rev, count=N, *, archived_plane=False, compressed=False, rgb_stream=None, active_windows=False
):
    folder = root / "input"
    with np.load(root / "track.npz") as file:
        masks = file["masks"]
        primary = "focus_masks" in file
        if primary:
            focus_masks = file["focus_masks"]
            if focus_masks.dtype != bool or focus_masks.shape != masks.shape or np.any(focus_masks & ~masks):
                raise ValueError("Primary focus masks must be a subset of the protected track")
            masks = focus_masks
    if masks.ndim != 3 or masks.shape[0] != count:
        raise ValueError("Incompatible track for depth inference")
    # VDA consumes an RGB array. Avoid holding both a list of decoded
    # frames and a second complete copy for np.stack.
    video = np.empty((*masks.shape, 3), dtype=np.uint8)
    if rgb_stream is not None:
        if rgb_stream.readinto(video) != video.nbytes or rgb_stream.read(1):
            raise ValueError("Wrong number of RGB bytes from the input decoder")
    else:
        for i in range(count):
            bgr = cv2.imread(str(folder / f"{i + 1:05}.png"))
            if bgr is None or bgr.shape != video.shape[1:]:
                raise ValueError(f"Invalid input frame {i + 1}")
            video[i] = bgr[..., ::-1]
    t = time.monotonic()
    if active_windows:
        from src.ff_video_windows import video_depth

        d = video_depth(model, video)
    else:
        d, _ = model.infer_video_depth(video, 1, input_size=518, device="cuda", fp32=False)
    assert d.shape == masks.shape and np.isfinite(d).all() and d.max() > d.min()
    # The first synthetic plane study multiplied before dividing. Preserve
    # those offline controls for all its arms. The public entry point uses
    # the same arithmetic order as the real-frame ATB/VDA adapter.
    from route3_ff_atb import quantize

    q = ((d - d.min()) * 255 / (d.max() - d.min())).astype("uint8") if archived_plane else quantize(d)
    valid = masks.any((1, 2))
    if not valid.any():
        raise ValueError("No track")
    # Interpolate through missing masks, extending the nearest endpoint.
    means = np.array([float(r[m].mean() / 255.0) for r, m in zip(q[valid], masks[valid], strict=True)])
    interpolated = np.interp(np.arange(count), np.where(valid)[0], means)
    focus = interpolated.round(5) if archived_plane else np.array([round(float(k), 5) for k in interpolated])
    save = np.savez_compressed if compressed else np.savez
    save(folder / "controls.npz", q=q, focus=focus)
    put(
        folder / "vda.json",
        {
            "revision": rev,
            "active_windows": active_windows,
            "focus_first": primary,
            "archived_plane": archived_plane,
            "missing": np.where(~valid)[0].tolist(),
            "seconds": time.monotonic() - t,
        },
    )


def prior(root, model):
    from route3_v2data_prior_da3 import run_mode

    imgs = [np.load(root / f"inputs/{j:06d}.npy") for j in range(N)]
    data, audit = run_mode(model, "estimated", list(range(N)), imgs, None, None, 392)
    np.savez(root / "inputs/prior-000000.npz", **data)
    put(root / "prior.json", [dict(start=0, end=N, **audit)])


def run(mode, weights, tilt=False):
    directory = MOVIE.with_name("tilt") if tilt else MOVIE
    codes = [f"tilt-{j:02}" for j in range(11)] if tilt else KEYS
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if mode == "da3":
        from depth_anything_3.api import DepthAnything3

        net = DepthAnything3.from_pretrained(str(ROOT / "models/DA3NESTED-GIANT-LARGE-1.1")).eval().cuda()
    if mode == "vda":
        from route3_v2data_bokeh_dev15_video import load_video_depth_model

        net, rev = load_video_depth_model()
    if mode in ("atb", "atb-known"):
        import route3_v2data_baseline_dev3_video as video
        from route3_ff_atb import render
        from route3_v2data_bokeh_dev15 import configure_gpu

        rev = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
        assert rev == video.FROZEN["author_commit"]
        configure_gpu(30)
        torch.manual_seed(0)
        pipe = video.get_pipeline()
    if mode == "geometry":
        from route3_ff_video import DEFAULT, estimate
    start = time.monotonic()
    for code in codes:
        root = directory / code
        if mode == "track" and not (root / "track.npz").exists():
            track(root, weights)
        if mode == "vda" and not (root / "input/vda.json").exists():
            estimate_depth(root, net, rev, archived_plane=True)
        if mode == "da3" and not (root / "prior.json").exists():
            prior(root, net)
        if mode == "geometry" and not (root / "gaussians" / f"{N - 1:06d}.npz").exists():
            assert len(list(estimate(root, DEFAULT / "layers-v3/step-2400.pt"))) == N
        if mode == "atb" and not (root / "atb/run.json").exists():
            render(code, pipe, video, rev, workspace=directory)
        if mode == "atb-known" and not (root / "atb-known/run.json").exists():
            if not tilt:
                raise ValueError("Known disparity adapter is for the inclined-plane study")
            render(code, pipe, video, rev, workspace=directory, controls="known.npz", destination="atb-known")
        print(code, mode, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["track", "vda", "da3", "geometry", "atb", "atb-known"])
    parser.add_argument("--sam", type=Path)
    parser.add_argument("--tilt", action="store_true")
    opt = parser.parse_args()
    with torch.inference_mode():
        run(opt.mode, opt.sam, opt.tilt)
