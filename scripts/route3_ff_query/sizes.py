"""Matched fixed-focus backbone and input-size controls.

All backbones return a single *clip-normalized* disparity field in the
1280x720 input coordinates. Metric calibration is deliberately not used.
The optional standalone timings exclude loading weights, I/O, SAM and rendering.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_video_io import dump
from src.ff_video_models import ROOT, dp2_disparity, load_dp2, load_video_depth_model, revision, vda_disparity
from src.ff_video_priors import quantize

DP = ROOT.parent / "ext-depthpro2"
ADDITIONAL = ("dpS", "dpB", "dpL", "dp518", "da3", "da504")
REFERENCE = ("dp", "vda")


def clip(key):
    from .metrics import DATA

    p = DATA / ("tilt" if key.startswith("tilt") else "movies") / key / "input"
    a = np.stack([cv2.imread(str(p / f"{j:05}.png"))[:, :, ::-1] for j in range(1, 12)])
    if a.shape != (11, 720, 1280, 3) or a.dtype != np.uint8:
        raise ValueError(key)
    return a


def load(version, *, dp_root=DP, dp_weights=None, vda_repo=None, vda_checkpoint=None):
    if version == "vda":
        model, commit = load_video_depth_model(repo=vda_repo, checkpoint=vda_checkpoint)
        return model, None, {"revision": commit, "input_size": 518, "dtype": "fp16"}
    if version in ("da3", "da504"):
        repo = ROOT.parent / "Depth-Anything-3"
        sys.path.insert(0, str(repo / "src"))
        from depth_anything_3.api import DepthAnything3

        path = ROOT / "models/DA3NESTED-GIANT-LARGE-1.1"
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError(path)
        model = DepthAnything3.from_pretrained(str(path)).eval().cuda()
        return (
            model,
            None,
            {
                "model": path.name,
                "revision": revision(repo),
                "cameras": "none",
                "max_side": 924 if version == "da3" else 504,
            },
        )
    return load_dp2(version, dp_root=dp_root, dp_weights=dp_weights)


@torch.inference_mode()
def apply(model, transform, version, frames):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    if version == "vda":
        raw = vda_disparity(model, frames)
        shape = [518, 924]
    elif version in ("da3", "da504"):
        result = model.inference(list(frames), process_res=924 if version == "da3" else 504)
        z = result.depth
        if not (np.isfinite(z).all() and z.min() > 0):
            raise ValueError("Invalid DA3 estimate")
        raw = np.reciprocal(z)
        shape = list(raw.shape[1:])
    else:
        data = frames
        if version == "dp518":
            data = np.stack([cv2.resize(v, (924, 518), interpolation=cv2.INTER_AREA) for v in frames])
        raw = dp2_disparity(model, transform, data)
        shape = list(raw.shape[1:])
    if raw.shape[1:] != frames.shape[1:3]:
        raw = np.stack([cv2.resize(v, frames.shape[2:0:-1], interpolation=cv2.INTER_LINEAR) for v in raw])
    q = quantize(raw)
    if q.shape != frames.shape[:3]:
        raise ValueError(q.shape)
    torch.cuda.synchronize()
    return q, {
        "seconds": time.monotonic() - t,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "inference_hw": shape,
    }


def baseline(version, key):
    from .inputs import DEST
    from .metrics import DATA

    if version == "dp":
        return np.load(DEST / "depthpro" / (key + ".npy"))
    if version == "vda":
        with np.load(DATA / "movies" / key / "input/controls.npz") as z:
            return z["q"]
    return np.load(DEST / "priors" / version / (key + ".npy"))


def run(version, timing):
    from .inputs import DEST, save
    from .metrics import CODES

    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = DEST / "priors" / version
    profile = root / "profile.json"
    if timing and profile.is_file():
        raise FileExistsError(profile)
    start = time.monotonic()
    net, transform, setup = load(version)
    setup["parameters"] = sum(p.numel() for p in net.parameters())
    setup["resolution"] = [1280, 720]
    print(version, setup, flush=True)
    if timing:
        key = CODES[0]
        rgb = clip(key)
        warm, _ = apply(net, transform, version, rgb)
        old = baseline(version, key)
        diff = np.abs(warm.astype("i") - old)
        repeats = []
        for _ in range(3):
            q, v = apply(net, transform, version, rgb)
            v["max_byte_delta"] = int(np.abs(warm.astype("i") - q).max())
            repeats.append(v)
        record = {
            "model": setup,
            "clip": key,
            "frames": len(rgb),
            "warmups": 1,
            "repeats": repeats,
            "vs_cache_max": int(diff.max()),
            "vs_cache_mae": float(diff.mean()),
            "device": torch.cuda.get_device_name(0),
        }
        dump(profile, record)
        print(key, record, flush=True)
    elif version not in REFERENCE:
        for i, key in enumerate(CODES):
            path = root / (key + ".npy")
            if path.exists():
                if not path.with_suffix(".json").is_file():
                    raise ValueError(path)
                continue
            field, info = apply(net, transform, version, clip(key))
            save(path, field)
            dump(path.with_suffix(".json"), {**setup, **info})
            print(i + 1, key, info, round(time.monotonic() - start, 2), flush=True)
    else:
        raise ValueError("Use archived predictions in reference conditions")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("version", choices=ADDITIONAL + REFERENCE)
    p.add_argument("--timing", action="store_true")
    p.add_argument("--video", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--vda-repo", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--vda-checkpoint", type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.video:
        if a.version != "vda":
            raise ValueError("VDA video worker only")
        cv2.setNumThreads(1)
        net, _, _ = load(a.version, vda_repo=a.vda_repo, vda_checkpoint=a.vda_checkpoint)
        with torch.inference_mode():
            d = vda_disparity(net, np.load(a.video / "frames.npy"))
        with (a.video / "depth.npy").open("xb") as f:
            np.save(f, quantize(d))
    else:
        run(a.version, a.timing)
