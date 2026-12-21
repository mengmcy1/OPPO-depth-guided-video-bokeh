"""Process RGB + one positive point for the new videos. All labels stay out of this module."""

import argparse
import json
import time

import cv2
import numpy as np
import torch

from src.ff_video_io import dump
from src.ff_video_models import dp2_disparity, load_video_depth_model, sammodel, vda_disparity
from src.ff_video_priors import focus_curve, fuse, quantize
from src.ff_video_subjects import track

from .inputs import DEST, save

MORE = DEST / "more"
COUNT = 25


def prompt_stem(prior):
    """The render owns cluster-PRIOR.json. Keep its input tracks separate."""
    return "cluster" if prior == "vda" else "track-cluster-" + prior


def codes():
    return [f"take-{i:02}" for i in range(48)]


def read_rgb(path):
    return np.stack([cv2.imread(str(path / f"input/{i + 1:05}.png"))[:, :, ::-1] for i in range(COUNT)])


def controls(code, version="vda"):
    """Use only RGB predictions and the same explicit 8 px pull request as on the original set."""
    from src.ff_disparity import RADIUS
    from src.ff_rack import background_plane, pull_curve, reframe

    path = MORE / code
    m = np.load(path / "track.npy", mmap_mode="r")
    q = np.load(path / (version + ".npy" if version in ("dpL", "dpStable") else "vda.npy"), mmap_mode="r")
    if version not in ("vda", "dpL", "dpStable"):
        dp = np.load(path / "dp.npy", mmap_mode="r")
        q = fuse(q, dp, version)
    focus = focus_curve(q, m)
    far, _n = background_plane(q, focus, m)
    profile, anchors, target = reframe(q, focus, m, far, 8.0, RADIUS)
    curve, t = pull_curve(anchors, target, 5, 21)
    return q, focus, m, far, profile, anchors, target, curve, t


@torch.inference_mode()
def extract(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    shape = []
    if args.kind == "vda":
        net, rev = load_video_depth_model()

        def capture(module, inputs):
            shape.append(list(inputs[0].shape))

        net.pretrained.patch_embed.register_forward_pre_hook(capture)
    elif args.kind == "dp":
        from .depth import init

        net, transform, info = init()
    elif args.kind == "dpL":
        from .sizes import load

        net, transform, info = load("dpL")
    elif args.kind == "track":
        net = sammodel()
    elif args.kind in ("controls", "controls-dpL"):
        pass
    for i, code in enumerate(codes()[: args.limit]):
        root = MORE / code
        if not (root / "complete.json").exists():
            if args.available:
                break
            raise ValueError("Input incomplete " + code)
        output = root / (args.kind + ".json")
        if output.exists():
            continue
        tic = time.monotonic()
        if args.kind in ("controls", "controls-dpL"):
            data = {}
            for variant in ["dpL"] if args.kind == "controls-dpL" else ["vda", "dp", "mix"]:
                q, _f, _m, far, profile, _anchors, target, curve, _t = controls(code, variant)
                data[variant] = {"start": 5, "end": 21, "far": far, "target": target, "n": len(q)}
                item = root / f"camera-{variant}.npz"
                if item.exists():
                    with np.load(item) as z:
                        np.testing.assert_array_equal(z["q"], profile)
                else:
                    with item.open("xb") as s:
                        np.savez(s, q=profile, focus=curve)
            dump(output, data)
        else:
            rgb = read_rgb(root)
            shape.clear()
            torch.cuda.reset_peak_memory_stats()
            if args.kind == "track":
                prompt = json.loads((root / "click.json").read_text())
                field, lost = track(net, root, rgb, prompt)
                data = {
                    "lost": lost,
                    "prompt": prompt,
                    "areas": field.sum((1, 2)).tolist(),
                    "sam_size": net.image_size,
                }
            elif args.kind in ("dp", "dpL"):
                field = quantize(dp2_disparity(net, transform, rgb))
                data = {**info, "window": 16, "overlap": 4}
            else:
                field = quantize(vda_disparity(net, rgb))
                data = {"revision": rev, "internal": shape}
            if field.shape != (COUNT, 720, 1280):
                raise ValueError(field.shape)
            save(output.with_suffix(".npy"), field)
            dump(
                output,
                dict(
                    data,
                    seconds=time.monotonic() - tic,
                    shape=list(rgb.shape),
                    peak_gib=torch.cuda.max_memory_reserved() / 2**30,
                ),
            )
        print(
            "READY",
            args.kind,
            i + 1,
            code,
            round(time.monotonic() - tic, 2),
            round(time.monotonic() - start, 2),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["track", "vda", "dp", "controls", "dpL", "controls-dpL"])
    p.add_argument("--limit", type=int)
    p.add_argument("--available", action="store_true")
    extract(p.parse_args())
