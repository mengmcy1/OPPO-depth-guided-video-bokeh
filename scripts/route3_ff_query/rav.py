"""Four-clip compatibility probe of Refocusing Any Video's public VBR stage.

Feed the four existing efficiency clips in their existing order, including
the original focus and nominal K. Different methods can map the same K to
different physical blur radii. Do not append this pilot to a 200-clip table.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_optics.data import ROOT, dump

from .inputs import save
from .planes import WORK, inputs

REVISION = "21d08ffd7fb9a9ffa5c90e04b71f8abe60aeb2ac"
BASE = "9cf024d5bfa8f56622af86c884f26a52f6676f2e"
ADAPTER = "3a7e4d1982ab461598ee1f0b35c01f950d97b260"


def setup(home):
    repo = home / "repo"
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != REVISION:
        raise RuntimeError("This pilot requires the registered upstream commit")
    for marker in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_HUB_DISABLE_TELEMETRY",
        "TORCH_FORCE_WEIGHTS_ONLY_LOAD",
    ):
        os.environ[marker] = "1"
    sys.path.insert(0, str(repo))
    from inference import refocus_depth as api

    return api


def prepare(api, name, args):
    rgb, q, z, k = inputs(name)
    camera = api.parse_args(
        [
            "--input",
            "rgb",
            "--depth_input",
            "disparity",
            "--pretrained_model",
            str(args.home / "svd"),
            "--checkpoint",
            str(args.home / "weights/vbr_weights/checkpoint-100000"),
            "--coc",
            str(k),
            "--num_frames",
            "14",
            "--batch_size",
            "1",
            "--num_inference_steps",
            "25",
            "--fp16",
            "--chunk_frames",
            "--decode_chunk_size",
            str(args.decode),
            "--seed",
            "42",
            "--skip_debug_outputs",
        ]
    )
    x = api.preprocess_frames(list(rgb), 576, 1024)
    guidance = api.preprocess_depth_frames(list(q), 576, 1024, z.tolist(), float(k))
    if x.shape != (1, 25, 3, 576, 1024) or x.shape != guidance.shape:
        raise ValueError((x.shape, guidance.shape))
    expected = (q.astype("f") / 255 - z[:, None, None]) * k / api.MAX_COC
    np.testing.assert_allclose(expected, guidance[0, :, 0].numpy(), atol=1.0e-6)
    return x, guidance, camera


def main(args):
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    api = setup(args.home)
    cfg = json.loads((ROOT / "configs/efficiency-track-a.json").read_text())
    pipe = None
    target = f"rav-d{args.decode}"
    for name, k in zip(cfg["scenes"][: args.limit], cfg["K"][: args.limit], strict=True):
        file = WORK / "renders" / name / (target + ".npy")
        if file.exists() and not args.inputs_only:
            if not file.with_suffix(".json").is_file():
                raise RuntimeError(file)
            continue
        x, condition, controls = prepare(api, name, args)
        if int(controls.coc) != k:
            raise ValueError("Wrong strength")
        print("SENSOR", name, k, x.shape, condition.amin().item(), condition.amax().item(), flush=True)
        if args.inputs_only:
            continue
        if not os.environ.get("CUDA_VISIBLE_DEVICES"):
            raise RuntimeError("Select an authorized GPU explicitly")
        torch.manual_seed(controls.seed)
        np.random.seed(controls.seed)
        if pipe is None:
            pipe, device, _ = api.load_model(controls)
            pipe.set_progress_bar_config(disable=True)
        # Preserve the official temporal schedule. Reseed at the start of
        # each clip as loading a new model would affect the CPU RNG stream.
        torch.manual_seed(controls.seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        with torch.no_grad():
            output = api.run_inference(pipe, x, condition, controls, device)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - t0
        if output.shape != (25, 3, 576, 1024) or not torch.isfinite(output).all():
            raise ValueError("Invalid RGB result")
        values = output.detach().cpu().permute(0, 2, 3, 1).float().numpy()
        if values.max() > 1.00001 or values.min() < -1.0e-5:
            raise ValueError("Expected [0,1] RGB")
        # The author writes PNG8 with truncation.
        video = (values * 255).astype("uint8")
        save(file, video)
        metadata = {
            "clip": name,
            "color": "RGB8",
            "width": 1024,
            "height": 576,
            "frames": 25,
            "supplied_disparity": True,
            "coc": float(controls.coc),
            "inference_seconds": elapsed,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "repo_revision": REVISION,
            "adapter_revision": ADAPTER,
            "base_revision": BASE,
            "temporal_window": 14,
            "stride": 8,
            "steps": 25,
            "decode": args.decode,
            "seed": 42,
            "precision": "fp16",
            "guidance": controls.guidance_scale,
            "noise": controls.noise_aug_strength,
            "versions": {
                p: version(p) for p in ["diffusers", "torch", "transformers", "peft", "accelerate"]
            },
        }
        dump(file.with_suffix(".json"), metadata)
        print("COMPLETE", name, round(elapsed, 3), round(metadata["peak_allocated_gib"], 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, default=ROOT.parent / "ext-rav-20261220")
    p.add_argument("--inputs-only", action="store_true")
    p.add_argument("--limit", type=int, default=4)
    p.add_argument("--decode", type=int, default=2)
    main(p.parse_args())
