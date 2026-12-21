"""Local model loaders and frozen video depth inference. No experiment data or CLI state."""

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing inference asset: {path}")
    return path


def add_source(repo, package, deps=None):
    """Prefer the selected checkout over site-packages, including in a reused interpreter."""
    repo = repo.resolve()
    package_dir = repo / package
    if not (package_dir / "__init__.py").is_file():
        raise FileNotFoundError(f"Missing source directory: {package_dir}")
    loaded = sys.modules.get(package)
    if loaded is not None and Path(loaded.__file__).resolve().parent != package_dir.resolve():
        raise ImportError(f"{package} already loaded from another checkout: {loaded.__file__}")
    sys.path.insert(0, str(repo))
    if deps is not None and deps.is_dir():
        sys.path.insert(1, str(deps))


def load_raft(checkpoint=None):
    import torch
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    weights = Raft_Large_Weights.C_T_SKHT_V2
    if checkpoint is None:
        home = Path(os.environ.get("TORCH_HOME", MODELS / "metrics"))
        checkpoint = home / "hub/checkpoints" / Path(weights.url).name
    # Pin explicit files to the same SHA-256 prefix used by torchvision's weight URL.
    expected = Path(weights.url).stem.rsplit("-", 1)[-1]
    with require_file(checkpoint).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if not digest.hexdigest().startswith(expected):
            raise ValueError(f"Expected RAFT Large C_T_SKHT_V2 weights: {checkpoint}")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    net = raft_large(weights=None)
    net.load_state_dict(state, strict=True)
    return net.cuda().eval(), weights.transforms()


def revision(p):
    return subprocess.check_output(["git", "-C", str(p), "rev-parse", "HEAD"], text=True).strip()


def load_dp2(version, *, dp_root, dp_weights=None):
    import torch

    add_source(dp_root / "repo/src", "depth_pro_2", dp_root / "deps")
    from depth_pro_2.model import PRESETS, create_model_and_transforms

    preset = {"dpS": "s", "dpB": "b", "dpL": "l", "dp": "h", "dp518": "h"}[version]
    config = PRESETS["depthpro2-" + preset]
    file = (dp_weights or dp_root / "weights") / Path(config.checkpoint_uri).name
    if not file.is_file():
        raise FileNotFoundError(file)
    cfg = replace(config, checkpoint_uri=str(file), fov_checkpoint_uri=None)
    model, transform = create_model_and_transforms(cfg, device="cuda", precision=torch.bfloat16)
    return (
        model,
        transform,
        {
            "model": "depthpro2-" + preset,
            "filename": file.name,
            "bytes": file.stat().st_size,
            "revision": revision(dp_root / "repo"),
            "fov": False,
            "precision": "bfloat16",
            "window": 16,
            "overlap": 4,
        },
    )


def dp2_disparity(net, transform, rgb):
    import torch

    out = net.infer_video((transform(x) for x in rgb), window=16, overlap=4, mode="buffered")
    return torch.stack([v["inverse_depth"] for v in out]).float().cpu().numpy()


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


def vda_disparity(net, rgb):
    raw, _ = net.infer_video_depth(rgb, 1, input_size=518, device="cuda", fp32=False)
    return raw


def image_encoder(device, *, repo=None, checkpoint=None):
    import torch

    add_source(repo or ROOT.parent / "dinov2-depthsplat-r13", "dinov2")
    weights = require_file(checkpoint or ROOT / "models/OVG-Net/dinov2_vits14_pretrain.pth")
    with patch.dict(os.environ, {"XFORMERS_DISABLED": "1"}):
        from dinov2.hub.backbones import dinov2_vits14

        net = dinov2_vits14(pretrained=False)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False).to(device)


def sammodel(*, bundle=None, checkpoint=None):
    bundle = bundle or ROOT.parent / "ext-sam2-20261216"
    add_source(bundle / "sam2", "sam2", bundle / "deps")
    weights = require_file(checkpoint or bundle / "sam2.1_hiera_large.pt")
    from sam2.build_sam import build_sam2_video_predictor

    return build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        str(weights),
        device="cuda",
        apply_postprocessing=False,
    )
