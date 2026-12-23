"""RGB-only controls for the order probes. This process never loads the generator plan or its labels."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_video_io import dump
from src.ff_video_models import (
    dp2_disparity,
    image_encoder,
    load_dp2,
    load_video_depth_model,
    sammodel,
    vda_disparity,
)
from src.ff_video_priors import quantize
from src.ff_video_subjects import track

from .stats import read


def write(file, values):
    if file.is_file():
        np.testing.assert_array_equal(np.load(file), values)
    else:
        with file.open("xb") as f:
            np.save(f, values)


@torch.inference_mode()
def extract(args):
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    torch.set_num_threads(3)
    start = time.monotonic()
    p = args.prior
    if args.track:
        from .automatic import controls
        from .more_inputs import prompt_stem
        from .subjects import semantic_point

        net = image_encoder("cpu")
        tracker = sammodel()
    elif p == "dpL":
        net, transform, info = load_dp2(p, dp_root=args.dp)
    else:
        net, rev = load_video_depth_model()
        info = dict(model="Video Depth Anything ViT-L", revision=rev, size=518)
    for i in range(args.start, args.stop):
        root = args.out / args.pool / f"path-{i:02}"
        dest = root / ((f"cluster-{p}" if args.track else p) + ".json")
        if dest.exists():
            continue
        if read(root / "sensor.json")["frames"] != 25:
            raise ValueError(root)
        video = np.stack([cv2.imread(str(root / f"input/{j:05}.png"))[:, :, ::-1] for j in range(1, 26)])
        if args.track:
            q = np.load(root / (p + ".npy"))
            pos = semantic_point(video[:7], q[:7], net, multiple=True)
            field, lost = track(tracker, root, video, pos)
            stem = prompt_stem(p)
            write(root / (stem + ".npy"), field)
            metadata = {"points": pos, "lost": lost, "source": p + " + DINOv2-S/14 + motion"}
            if not (root / (stem + ".json")).exists():
                dump(root / (stem + ".json"), metadata)
            try:
                state = controls(root, p, True, clustered=True, save_control=True)[0]
            except ValueError as err:
                dump(root / f"no-control-{p}.json", {"failure": str(err)})
                print(root.name, err, flush=True)
                continue
            dump(dest, state)
        else:
            z = dp2_disparity(net, transform, video) if p == "dpL" else vda_disparity(net, video)
            field = quantize(z)
            if field.shape != video.shape[:3]:
                raise ValueError(field.shape)
            write(root / (p + ".npy"), field)
            dump(dest, dict(**info, frames=len(video), resolution=[1280, 720]))
        print(
            root.name, p, "track" if args.track else "prior", round(time.monotonic() - start, 2), flush=True
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--pool", choices=["dev", "inputs"], default="dev")
    cli.add_argument("--dp", type=Path)
    cli.add_argument("--prior", choices=["vda", "dpL"], required=True)
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--stop", type=int, default=24)
    cli.add_argument("--track", action="store_true")
    extract(cli.parse_args())
