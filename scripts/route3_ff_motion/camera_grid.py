"""Controlled centre-frame comparisons with identical tracked RGB and VDA."""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.camera import (
    CATEGORIES,
    HOME,
    NETS,
    RUN,
    Clip,
    camera_inputs,
    geometry,
    image_delta,
    nets,
    plain,
)
from route3_ff_motion.render import Render
from src.ff_disparity import local_camera


@torch.inference_mode()
def main(group, tag):
    model = nets()
    gs = Render(RUN / "kernel", NETS, ("adaptive",), device_controls=True, prune=True)
    out = HOME / tag
    out.mkdir(exist_ok=True)
    start = time.monotonic()
    for code in CATEGORIES[group]:
        dest = out / (code + ".json")
        if dest.exists():
            continue
        clip = Clip(code)
        j = 5
        x, m, q, focus, adj = clip.frame(j)
        images, da, _, k = camera_inputs(clip.root / "inputs", clip.rows[0])
        rgb = images[j]
        fixed = geometry(model, images, da, j, k)
        proxy = plain(rgb)
        fields = {
            "fixed": fixed,
            "virtual": dict(fixed, K=local_camera(512, 512)),
            "neutral": dict(proxy, K=k[j]),
            "proxy": proxy,
            "no_separation": dict(fixed, z2=fixed["z"]),
            "no_color": dict(fixed, rear=rgb, prob=np.zeros_like(fixed["prob"])),
            "no_tear": dict(fixed, tears=proxy["tears"]),
            "local96": None,
            "local48": None,
            "local32": None,
        }
        imgs = {}
        times = {}
        for key, field in fields.items():
            count = int(key[5:]) if key.startswith("local") else 96
            torch.cuda.synchronize()
            t = time.monotonic()
            imgs[key] = gs(
                x,
                rgb if field else None,
                field,
                m,
                q,
                focus,
                strength=clip.strength,
                adjacent=adj,
                samples=count,
            )["adaptive"]
            times[key] = time.monotonic() - t
        score = clip.score(imgs, j)
        aligned = image_delta(imgs["local96"], imgs["proxy"])
        put(
            dest,
            {
                "times": times,
                "sse": score,
                "parity": aligned,
                "local48": image_delta(imgs["local48"], imgs["local96"]),
                "local32": image_delta(imgs["local32"], imgs["local96"]),
            },
        )
        print(code, round(time.monotonic() - start, 1), aligned, flush=True)
    print("done", gs.fast.fallbacks, torch.cuda.max_memory_reserved() / 2**30)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=("flat", "tilt"))
    p.add_argument("tag")
    a = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    main(a.group, a.tag)
