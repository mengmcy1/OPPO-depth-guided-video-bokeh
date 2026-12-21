"""Frozen Video Depth Anything loader shared by inference and the original evaluations."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def configure_gpu(max_gib=24):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    allowed = max_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., allowed))
    torch.set_num_threads(3)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    return torch


def load_video_depth_model(*, repo=None, checkpoint=None):
    from xformers.ops.fmha import _set_use_fa3

    torch = configure_gpu(20)
    _set_use_fa3(False)
    spec = json.loads((ROOT / "configs/davis-eval-v2.json").read_text())["vda"]
    repo = (repo or ROOT / spec["repository"]).resolve()
    checkpoint = checkpoint or ROOT / spec["checkpoint"]
    if not (repo / "video_depth_anything/video_depth.py").is_file():
        raise FileNotFoundError(repo / "video_depth_anything/video_depth.py")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if checkpoint.stat().st_size != spec["checkpoint_bytes"]:
        raise ValueError(f"Unexpected frozen VDA checkpoint size: {checkpoint}")
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != spec["commit"]:
        raise ValueError("Unmatched frozen Video Depth Anything revision")
    sys.path.insert(0, str(repo))
    from video_depth_anything.video_depth import VideoDepthAnything

    net = VideoDepthAnything(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    net.cuda().eval()
    return net, commit
