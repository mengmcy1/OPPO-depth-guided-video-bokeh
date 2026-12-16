"""Any-to-Bokeh with VDA and the same point-tracked subjects as the 720p RGB demos.

Use conda-magicbokeh for vda; conda-any2bokeh for render.
Reuses the project's four-frame memory-limited inference adapter.
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/route3-ff-atb-2026-12-16"
BASE = OUT.with_name("route3-ff-track-2026-12-16")
EXTRA = OUT.with_name("route3-ff-transfer-2026-12-16")
CODES = ["libby", "goat", "dog", "swan"]


def origin(code):
    return EXTRA / f"{code}-C" if code in ("goat", "libby") else BASE / f"full-B-{code}"


def put(path, payload):
    with path.open("x") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)


def quantize(disp):
    lo, hi = disp.min(), disp.max()
    if hi <= lo or not np.isfinite(disp).all():
        raise ValueError("Invalid disparity range")
    return ((disp - lo) / (hi - lo) * 255).astype(np.uint8)


def prepare(code, net, revision, *, workspace=None):
    from route3_ff_inspect import raw
    from route3_ff_video import letters

    root = origin(code) if workspace is None else workspace / code
    with np.load(root / "track.npz") as data:
        masks = data["masks"]
    folder = (OUT if workspace is None else workspace) / code / "input"
    folder.mkdir(parents=True)
    rgb = np.stack(raw(code, len(masks)))
    assert masks.shape == rgb.shape[:-1] and masks.dtype == bool
    for i, frame in enumerate(rgb):
        # For taller original frames the reference 512 canvas comes directly
        # from the original JPEG; verify the high-res resize via direct decode.
        name = "blackswan" if code == "swan" else code
        raw_file = ROOT / "data/raw/DAVIS-2017/DAVIS/JPEGImages/Full-Resolution" / name / f"{i:05d}.jpg"
        bgr = cv2.imread(str(raw_file))
        np.testing.assert_array_equal(letters(bgr)[0], np.load(root / "inputs" / f"{i:06d}.npy"))
        np.testing.assert_array_equal(
            cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)[:, :, ::-1], frame
        )
        if not cv2.imwrite(
            str(folder / f"{i + 1:05d}.png"), frame[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2]
        ):
            raise OSError("RGB export failed")
    torch.cuda.reset_peak_memory_stats()
    begin = time.monotonic()
    with torch.inference_mode():
        disp, _ = net.infer_video_depth(rgb, 1, input_size=518, device="cuda", fp32=False)
    torch.cuda.synchronize()
    seconds = time.monotonic() - begin
    lo, hi = disp.min(), disp.max()
    if not np.isfinite(disp).all() or hi <= lo or not masks.any(axis=(1, 2)).all():
        raise ValueError("Invalid VDA or subject track")
    q = quantize(disp)
    focus = np.array([round(float(row[m].mean() / 255), 5) for row, m in zip(q, masks, strict=True)])
    np.savez(folder / "controls.npz", q=q, focus=focus)
    put(
        folder / "vda.json",
        {
            "commit": revision,
            "frames": len(q),
            "seconds": seconds,
            "range": [float(lo), float(hi)],
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        },
    )
    print(code, "VDA", len(q), seconds, torch.cuda.max_memory_reserved() / 2**30, flush=True)


def render(code, pipe, video, revision, *, workspace=OUT, controls="controls.npz", destination="atb"):
    folder = workspace / code / "input"
    dest = workspace / code / destination
    dest.mkdir()
    with np.load(folder / controls) as f:
        q, focus = f["q"], f["focus"]
    ids = range(1, len(q) + 1)
    rgb = [folder / f"{j:05d}.png" for j in ids]
    torch.manual_seed(0)
    frames, stats = video.run_clip(pipe, dest / "adapter", rgb, q, focus, [16.0] * len(q), 4, 2, ids)
    for j in ids:
        img = frames[j]
        assert img.shape == (576, 1024, 3) and img.dtype == np.uint8
        if not cv2.imwrite(str(dest / f"{j:05d}.png"), img[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2]):
            raise OSError("ATB export failed")
    put(
        dest / "run.json",
        dict(**stats, commit=revision, shape=[576, 1024], K=16, seed=0, window=4, decode=2, overlap=2),
    )
    print(code, "ATB", stats["clip_frames"], stats["clip_render_s"], stats["peak_reserved_gib"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["vda", "render"])
    parser.add_argument("codes", nargs="*")
    args = parser.parse_args()
    codes = args.codes or CODES
    assert set(codes) <= set(CODES)
    cv2.setNumThreads(2)
    if args.mode == "vda":
        from route3_v2data_bokeh_dev15_video import load_video_depth_model

        net, revision = load_video_depth_model()
        for code in codes:
            if not (OUT / code / "input/vda.json").exists():
                prepare(code, net, revision)
    else:
        import route3_v2data_baseline_dev3_video as video

        revision = subprocess.check_output(
            ["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True
        ).strip()
        assert revision == video.FROZEN["author_commit"]
        from route3_v2data_bokeh_dev15 import configure_gpu

        configure_gpu(30)
        torch.manual_seed(0)
        pipe = video.get_pipeline()
        for code in codes:
            if not (OUT / code / "atb/run.json").exists():
                render(code, pipe, video, revision)


if __name__ == "__main__":
    main()
