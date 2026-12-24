"""Diagnostics on rendered real clips: second outlines, flicker and hardened rims along the silhouette."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_alpha import distance
from src.ff_outline_metrics import flicker, hardened, second_outline
from src.ff_query_flow import raw_flow
from src.ff_video_io import dump
from src.ff_video_models import load_raft


def read(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return torch.as_tensor(image[:, :, ::-1].copy(), device="cuda").permute(2, 0, 1)[None].float() / 255


@torch.inference_mode()
def run(args):
    raft = load_raft()
    report = json.loads(args.out.read_text()) if args.out.exists() else {}
    for clip in args.clips:
        masks = np.load(args.masks / f"{clip}.npz")["masks"]
        first = Path(args.arms[0].split("=", 1)[1].rsplit("@", 1)[0]) / clip / "input"
        rgb = np.stack([cv2.imread(str(first / f"{j:05}.png"))[:, :, ::-1] for j in range(len(masks))])
        field = [torch.as_tensor(distance(m), device="cuda")[None, None].float() for m in masks]
        image = [torch.as_tensor(v.copy(), device="cuda").permute(2, 0, 1)[None].float() / 255 for v in rgb]
        back = [None] + [raw_flow(*raft, rgb[j], rgb[j - 1 : j], pairs=1)[:1, 0].permute(0, 3, 1, 2) for j in range(1, len(rgb))]
        for arm in args.arms:
            name, folder = arm.split("=", 1)
            root, tail = folder.rsplit("@", 1)
            frames = [read(Path(root) / clip / args.prior / tail / f"{j:05}.png") for j in range(len(rgb))]
            ghost = [second_outline(v, x, d) for v, x, d in zip(frames, image, field)]
            move = [flicker(frames[j - 1], frames[j], image[j - 1], image[j], back[j], field[j]) for j in range(1, len(rgb))]
            cut = [hardened(v, x, d) for v, x, d in zip(frames, image, field)]
            count = sum(n for _, n in ghost)
            report.setdefault(clip, {})[name] = dict(
                second_outline=sum(s * n for s, n in ghost) / max(1, count), flicker=float(np.mean(move)),
                hardened=sum(s * n for s, n in cut) / max(1, count),
                outline_pixels=count, per_frame=[round(s, 4) for s, _ in ghost],
            )
        print(clip, " | ".join(f"{n} {v['second_outline']:.4f} {255 * v['flicker']:.3f} {v['hardened']:.4f}" for n, v in report[clip].items()), flush=True)
    dump(args.out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", required=True, help="name=render-directory@method, the first also supplies the input frames")
    p.add_argument("--masks", type=Path, required=True, help="Folder of clip.npz with the tracked masks")
    p.add_argument("--clips", nargs="+", required=True)
    p.add_argument("--prior", default="vda")
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
