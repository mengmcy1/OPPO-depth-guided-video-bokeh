"""Checkout hard-window cuts versus a third estimate on overlapping observations."""

import argparse
import json
from time import monotonic

import numpy as np
import torch
from PIL import Image
from route3_ff_bridge_data import CLIPS, FF, OUT, previous_file
from route3_ff_temporal import (
    PREVIOUS,
    array,
    cameras,
    cpu,
    display,
    formal_unit,
    p2_focus,
    plan,
    report,
    save_json,
)
from route3_ff_video import window_predictions

from src.ff_splat import build_frame, integrate
from src.ff_windows import merge_windows

MODEL = FF / "layers-v3/step-2400.pt"


def products(root, fx):
    seq = list(window_predictions(root, MODEL, fx))
    raw = {i: (rgb, pack) for r, i, rgb, pack in seq if "seam" not in r}
    joined = {i: (rgb, pack) for i, rgb, pack in merge_windows(iter(seq))}
    assert list(joined) == list(range(22))
    for i in raw:
        if i < 5 or i >= 16:
            assert raw[i][1] is joined[i][1]
    return raw, joined


def render(rgb, pack, focus, samples):
    values = [torch.as_tensor(v, device="cuda") for v in (rgb, pack["K"], pack["z"], pack["z2"], pack["rear"])]
    frame = build_frame(*values, pack["tears"])
    cache = {}
    for z in focus.values():
        if z not in cache:
            cache[z] = display(cpu(integrate(frame, z, 1.4, samples)["layers"]))
    return {key: cache[z] for key, z in focus.items()}


@torch.inference_mode()
def run(synthetic):
    started = monotonic()
    dest = OUT / "seam"
    for code in CLIPS:
        if synthetic != code.isdigit():
            continue
        root = OUT / "bridge" / code
        if synthetic:
            name = next(s for s in plan()["scenes"] if s.split("-")[1] == code)
            fx = float(cameras(formal_unit(name))[0][0, 0])
        else:
            name = code
            fx = None
        tracks = products(root, fx)
        if not synthetic:
            original = previous_file(code)
            old = json.loads((original / "render.json").read_text())
            a, b, w, h = json.loads((original / "clip.json").read_text())["roi"]
            x = a + round(old["focus_xy"][0] * (w - 1))
            y = b + round(old["focus_xy"][1] * (h - 1))
        focus_history = [[], []]
        folder = dest / name
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(5, 16) if synthetic else range(22):
            f = 20 + i if synthetic else i
            images = {}
            meta = {}
            for k, (version, data) in enumerate(zip(("hard", "bridge"), tracks, strict=True)):
                rgb, pack = data[i]
                if synthetic:
                    sub = array(PREVIOUS / "truth" / name / f"f{f:03d}.npz")["subject"][1]
                    focus = dict(**plan()["scenes"][name]["trajectory"][str(f)], P=p2_focus(pack["z"], sub))
                    photos = render(rgb, pack, focus, 64)
                else:
                    current = float(np.median(pack["z"][y - 2 : y + 3, x - 2 : x + 3]))
                    focus_history[k].append(current)
                    focus = {"P": float(1.0 / np.median(1.0 / np.array(focus_history[k][-3:])))}
                    if version == "hard":
                        assert abs(focus["P"] - old["frames"][i]["focus"]) < 1.0e-5
                    photos = render(rgb, pack, focus, 32)
                    picture = photos["P"][b : b + h, a : a + w]
                    Image.fromarray(np.rint(255 * picture).astype("uint8")).save(
                        folder / f"{version}-{i:02d}.png"
                    )
                meta[version] = {
                    "focus": focus,
                    "fx": float(pack["K"][0, 0]),
                    "rho": float(np.median(1 / pack["z"])),
                }
                for mode, photo in photos.items():
                    images[mode + "-" + version] = photo
            if synthetic:
                np.savez(folder / f"f{f:03d}.npz", **images)
            save_json(folder / f"f{f:03d}.json", meta)
            print(code, f, round(monotonic() - started, 2), flush=True)
    if synthetic:
        report(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    run(not args.real)
