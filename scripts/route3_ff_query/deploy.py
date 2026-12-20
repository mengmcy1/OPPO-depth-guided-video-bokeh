"""End-to-end time from a shared 720p depth/control handoff on take-00.

This secondary test includes on-the-fly RAFT for the motion Query, with
no observation bank cache. It excludes the given VDA, SAM and camera setup.
It is separate from the four-clip public discrete-disparity profile.
"""

import argparse
import csv
import json
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from measure_efficiency import CoreMeter, assert_idle_gpu
from route3_ff_optics.data import dump

from .inputs import DEST
from .profile import FOLDER, atb, atb_pipe, exclusive, monitor

CLIP = DEST / "more" / "take-00"


def benchmark_model(method):
    if method == "ATB-vda":
        return atb_pipe()
    from route3_ff_motion.rack_video import NEAR_WEIGHTS
    from route3_ff_motion.render import restore
    from route3_ff_optics.flow_cases import load_raft
    from route3_ff_optics.train import CHECKPOINT

    from src.ff_exposure_query import ExposureQuery
    from src.ff_near import NearLayer
    from src.ff_shutter import ShutterPlate

    use = json.loads((DEST / "pulls/additional/take-00.json").read_text())["meta"]["gate"]
    models = [restore(ShutterPlate(), CHECKPOINT), restore(NearLayer(), NEAR_WEIGHTS) if use else None]
    if method in ("mv", "mv-reuse", "mv-compact"):
        models.extend([restore(ExposureQuery(), DEST / "moving/motion/ema.pt"), *load_raft()])
    return models


def prepare(path):
    from src.ff_disparity import RADIUS
    from src.ff_rack import background_plane, pull_curve, reframe
    from src.ff_video_priors import focus_curve

    q = np.load(CLIP / "vda.npy")
    m = np.load(CLIP / "track.npy")
    f = focus_curve(q, m)
    far, _ = background_plane(q, f, m)
    guided, anchor, end = reframe(q, f, m, far, 8.0, RADIUS)
    focus, t = pull_curve(anchor, end, 5, 21)
    with np.load(CLIP / "camera-vda.npz") as z:
        np.testing.assert_array_equal(z["focus"], focus)
        np.testing.assert_array_equal(z["q"], guided)
    meta = path / "controls.npz"
    np.savez(meta, q=q, m=m, guide=guided, f=focus, t=t, anchor=anchor)
    images = path / "input"
    images.symlink_to((CLIP / "input").resolve(), target_is_directory=True)
    folder = path / "disparity"
    folder.mkdir()
    for i, (d, v) in enumerate(zip(guided, focus, strict=True)):
        if not cv2.imwrite(str(folder / f"{i + 1:05}_zf_{v:.9f}_k_{16:.9f}.png"), d):
            raise OSError(folder)
    table = path / "input.csv"
    with table.open("x") as f:
        csv.writer(f).writerows([["aif_folder", "disp_folder", "k"], [images, folder, "change"]])
    return meta, table


def measure(models, metadata, *, reuse=False, compact=False):
    from route3_ff_motion.rack_probe import colors, resize
    from route3_ff_motion.rack_video import predict
    from route3_ff_optics.prepare import fields

    from src.ff_disparity import RADIUS
    from src.ff_quadrature import pupil
    from src.ff_rack import transport

    from .more_inputs import read_rgb
    from .transfer import decode, layers
    from .video_inputs import stream_banks

    basic, near, *other = models
    with np.load(metadata) as data:
        mask, focus, anchor, step = data["m"], data["f"], data["anchor"], data["t"]
        raw = [resize(z) for z in data["q"]]
        prior = [resize(z.astype("f") / 255) for z in data["guide"]]
    ims = np.stack([resize(x) for x in read_rgb(CLIP)])
    masks = np.stack(
        [
            cv2.resize(m.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
            for m in mask
        ]
    )
    output = []
    if other:
        reader, flow, proc = other
        disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
        samples = stream_banks(
            ims, np.stack(raw).astype("f") / 255, masks, flow, proc, reuse=reuse, compact=compact
        )
    else:
        samples = ((i, None) for i in range(len(raw)))
    for j, bank in samples:
        scene = predict(
            basic,
            ims[j, :, :, ::-1].copy(),
            masks[j],
            prior[j],
            float(anchor[j]),
            RADIUS * 0.8,
            blocker=near,
        )
        if bank is None:
            out = transport(scene, float(focus[j]), methods=("forward",))["forward"]
            output.append(colors(out))
        else:
            a = torch.as_tensor(fields(ims[j], masks[j], raw[j], []), device="cuda").permute(2, 0, 1)[None]
            adjusted = reader(layers(scene), a, bank)[0]
            output.append(decode(adjusted, float(step[j]), disk, "adaptive", True))
    return np.stack(output)


@torch.inference_mode()
def run(method):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Select authorized GPU 0 explicitly")
    assert_idle_gpu()
    from route3_v2data_bokeh_dev15 import configure_gpu

    configure_gpu(30)
    if method != "ATB-vda":
        # Match the motion inference precision (default CUDA matmul, TF32 convolutions).
        torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    dest = FOLDER / "motion" / (method + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    models = benchmark_model(method)
    ref = np.load(CLIP / (method.removesuffix("-reuse").removesuffix("-compact") + ".npy"), mmap_mode="r")
    meter = CoreMeter()
    rows = []
    with tempfile.TemporaryDirectory(dir=FOLDER) as folder:
        metadata, table = prepare(Path(folder))
        for j in range(-1, 3):
            exclusive()
            if method == "ATB-vda":
                # Match atb.py, which restarts the global RNG before every clip.
                # The separately seeded per-chunk generator is insufficient.
                torch.manual_seed(0)
            meter.reset()
            with monitor() as samples:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                if method == "ATB-vda":
                    out, _ = atb(models, "take-00", table, meter)
                    pixels = np.stack([np.uint8(np.round(np.clip(v, 0, 1) * 255)) for v in out])
                    del out
                else:
                    pixels = measure(
                        models, metadata, reuse=method == "mv-reuse", compact=method == "mv-compact"
                    )
                torch.cuda.synchronize()
                total = time.perf_counter() - start
            exclusive()
            if pixels.shape != ref.shape:
                raise ValueError("Mismatched output sensor")
            err = abs(pixels.astype("f") - ref)
            record = {
                "repeat": j,
                "seconds": total,
                "allocated": torch.cuda.max_memory_allocated() / 2**30,
                "reserved": torch.cuda.max_memory_reserved() / 2**30,
                "device_sample": max(samples) / 1024,
                "max_byte": int(err.max()),
                "byte_mae": float(err.mean()),
            }
            print(method, record, flush=True)
            # An output using a different radius or prompt cannot count as a profile.
            if err.max() > 1 or err.mean() > 0.001:
                raise RuntimeError("Different result in speed harness")
            if j >= 0:
                rows.append(record)
            del pixels
    values = np.array([r["seconds"] for r in rows])
    dump(
        dest,
        {
            "method": method,
            "clip": "take-00",
            "frames": 25,
            "condition": "Given VDA, track and focus. RAFT and donor lookup inside timing if used. CPU RGB8 output.",
            "ms_per_frame": 1000 * float(values.mean()) / 25,
            "seconds": float(values.mean()),
            "std": float(values.std()),
            "fps": 25 / float(values.mean()),
            "peak_gib": max(r["allocated"] for r in rows),
            "peak_reserved_gib": max(r["reserved"] for r in rows),
            "measurements": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=["auto", "mv", "mv-reuse", "mv-compact", "ATB-vda"])
    run(p.parse_args().method)
