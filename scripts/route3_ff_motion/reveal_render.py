"""Neighbour transfer to predicted-control videos. No evaluation labels."""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_controlled import RADIUS

from route3_ff_motion.guard import pixels
from route3_ff_motion.plate import tensor
from route3_ff_motion.render import restore
from route3_ff_motion.reveal import (
    CATEGORIES,
    HOME,
    KEYS,
    RUN,
    SHAPE,
    TILTED,
    files,
    inputs,
)
from src.aperture_renderer import linear_to_srgb
from src.ff_detail import crop_scale_intrinsics
from src.ff_plate_optics import joint_lens
from src.ff_reveal import (
    RevealHead,
    observed_layer,
    supported_layers,
    temporal_observations,
)
from src.ff_shutter import ShutterPlate, motion_blend
from src.ff_subject import pair


def render(code, net, methods, tag):
    masks, dist, raw = inputs(code)
    root, source, cache, _ = files(code)
    synthetic = code in KEYS or code in TILTED
    if synthetic:
        cache = root / "joint-vda-576"
    h, w = masks.shape[-2:]
    data = HOME / "inputs" / code
    if not (data / "meta.json").exists():
        raise FileNotFoundError(data)
    with np.load(source / "input/controls.npz") as f:
        q = f["q"].astype("f") / 255
        focus = f["focus"]
    if synthetic:
        q = np.stack([cv2.resize(plane, SHAPE, interpolation=cv2.INTER_AREA) for plane in q])
    folder = HOME / tag / code
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(len(masks)):
        dest = folder / f"{i + 1:03}.npz"
        if dest.exists():
            continue
        obs = np.load(data / f"{i:03}.npy")
        measured = tensor(obs[:, :, :3]) / 255
        confidence = tensor(obs[:, :, 3]) / 255
        if tag in ("longer", "protected"):
            choices = [(measured, confidence)]
            for gap in [2, 3]:
                donor = np.load(HOME / f"inputs{gap}" / code / f"{i:03}.npy")
                choices.append((tensor(donor[:, :, :3]) / 255, tensor(donor[:, :, 3]) / 255))
            alternatives = temporal_observations(choices)
        image = tensor(raw(i)) / 255
        d = tensor(dist(i))
        strength = RADIUS * w / 1280
        r = tensor((q[i] - float(focus[i])) * strength)
        with np.load(root / "gaussians" / f"{i:06}.npz") as f:
            k = crop_scale_intrinsics(f["K"], (0, 112, 512, 288), (w, h))
        camera = (
            torch.as_tensor(k, device="cuda", dtype=torch.float32),
            float(k[0, 0]) * 0.025 / 1.4 / (strength * (1 + float(focus[i]))),
            0.025 / 1.4,
        )
        with np.load(cache / f"{i if synthetic or code == 'horse' else i + 1:03}.npz") as f:
            low = tensor(f["low"]) / 255
        adjacent = pair(masks, i, dist)
        if adjacent is not None:
            adjacent = (tensor(adjacent[0]), tensor(adjacent[1]), adjacent[2])
        original = net(image, d)
        result = {}
        if tag == "protected":
            options = supported_layers(
                methods["motion_gate"], image, d, original, choices, alternatives["wide"], adjacent
            )
        for name, mode in methods.items():
            used, weight = alternatives[name] if tag == "longer" else (measured, confidence)
            layers = (
                options[name] if tag == "protected" else observed_layer(image, d, original, used, weight, mode)
            )

            def fetch(image, d, layer=layers):
                return layer

            focused, offset = joint_lens(fetch, image, d, r, low, camera=camera, prune=True)
            rgb = motion_blend(focused, offset, image, d, adjacent)
            if not torch.isfinite(rgb).all():
                raise ValueError(code, i)
            result[name] = pixels(rgb)[0]
        temp = dest.with_suffix(".part.npz")
        np.savez(temp, **result)
        temp.replace(dest)


@torch.inference_mode()
def main(scopes, tag):
    start = time.monotonic()
    net = restore(ShutterPlate(), RUN / "shutter/plates/fit/net.pt")
    if tag == "direct":
        methods = {v: v for v in ("copy", "observed", "match")}
    elif tag == "protected":
        observed = restore(RevealHead(), HOME / "fit/net.pt")
        methods = {"motion_gate": observed, "recurrence": observed}
    elif tag == "longer":
        observed = restore(RevealHead(), HOME / "fit/net.pt")
        methods = {"wide": observed, "paired": observed}
    elif tag == "learned":
        observed = restore(RevealHead(), HOME / "fit/net.pt")

        def predicted_plate(image, dist, layers, obs, conf):
            # Keep the same support, but do not supply measured RGB.
            return observed(image, dist, layers, linear_to_srgb(layers[1]).clamp(0, 1), conf)

        methods = {"prior_only": predicted_plate, "temporal": observed}
    else:
        raise ValueError(tag)
    for scope in scopes:
        for code in CATEGORIES[scope]:
            render(code, net, methods, tag)
            print(code, tag, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scope", nargs="+", choices=CATEGORIES)
    p.add_argument("--tag", choices=["direct", "learned", "longer", "protected"], default="direct")
    args = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    main(args.scope, args.tag)
