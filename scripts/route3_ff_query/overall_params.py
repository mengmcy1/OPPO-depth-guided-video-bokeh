"""Inventory frozen parameter tensors, excluding optimizer state and buffers.

Loading the same source presets on CPU does not change parameter shapes.
Runtime call participation and FLOP accounting are separate probes.
"""

import argparse
import gc
import sys
from dataclasses import replace
from pathlib import Path

import torch
from torchvision.models.optical_flow import raft_large

from src.ff_depth_step import StepHead, StepVerifier
from src.ff_exposure_query import ExposureQuery
from src.ff_motion_cover import MotionCover
from src.ff_near import NearLayer
from src.ff_shutter import ShutterPlate
from src.ff_video_io import dump
from src.ff_video_models import ROOT, add_source, image_encoder

from .stats import read


def inventory(model):
    tensors = list(model.parameters())
    n = sum(v.numel() for v in tensors)
    assert len({id(v) for v in tensors}) == len(tensors)
    return dict(parameters=n, tensors=len(tensors), class_name=type(model).__name__)


def modules(args):
    networks = dict(
        plate=(ShutterPlate(), args.portable / "plate.pt"),
        query=(ExposureQuery(), args.portable / "motion.pt"),
        near=(NearLayer(), args.portable / "near.pt"),
        cover=(MotionCover(), args.archive / "models/motion_gs/ema.pt"),
        step=(StepHead(), args.steps / "oriented/head.pt"),
        verifier=(StepVerifier(), args.steps / "verify/head.pt"),
        raft=(raft_large(weights=None), args.raft),
    )
    for name, (net, ck) in networks.items():
        net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True), strict=True)
        yield name, net


def video_depth(base):
    sys.path.insert(0, str((base / "Video-Depth-Anything").resolve()))
    from video_depth_anything.video_depth import VideoDepthAnything

    net = VideoDepthAnything(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
    ck = ROOT / read(ROOT / "configs/davis-eval-v2.json")["vda"]["checkpoint"]
    net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True), strict=True)
    return net


def dp2(base):
    src = base / "ext-depthpro2"
    add_source(src / "repo/src", "depth_pro_2", src / "deps")
    from depth_pro_2.model import PRESETS, create_model_and_transforms

    preset = PRESETS["depthpro2-l"]
    settings = replace(
        preset,
        checkpoint_uri=str(src / "weights" / Path(preset.checkpoint_uri).name),
        fov_checkpoint_uri=None,
    )
    return create_model_and_transforms(settings, device="cpu", precision=torch.bfloat16)[0]


def segmenter(base):
    root = base / "ext-sam2-20261216"
    add_source(root / "sam2", "sam2", root / "deps")
    from sam2.build_sam import build_sam2_video_predictor

    return build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        str(root / "sam2.1_hiera_large.pt"),
        device="cpu",
        apply_postprocessing=False,
    )


def save(args):
    torch.set_num_threads(2)
    src = args.third_party
    if args.vda_only:
        dest = args.out / "vda.json"
        if not dest.exists():
            dump(dest, inventory(video_depth(src)))
        return
    for key, net in modules(args):
        facts = inventory(net)
        print(key, facts, flush=True)
        if not (args.out / (key + ".json")).exists():
            dump(args.out / (key + ".json"), facts)
    del net
    for name, fn in (
        ("dino", lambda x: image_encoder("cpu", repo=x / "dinov2-depthsplat-r13")),
        ("sam", segmenter),
        ("dpL", dp2),
    ):
        target = args.out / (name + ".json")
        if target.exists():
            continue
        facts = inventory(fn(src))
        print(name, facts, flush=True)
        dump(target, facts)
        gc.collect()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("portable", "archive", "steps", "raft", "third-party", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--vda-only", action="store_true", help="Run this leg in the dedicated VDA environment")
    save(cli.parse_args())
