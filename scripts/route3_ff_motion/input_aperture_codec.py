"""Separate decoded colour and estimated-camera changes at fixed click and target."""

import argparse
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from route3_ff_motion_video import video_images
from route3_ff_visuals import writer

from route3_ff_motion.input_aperture_equal import (
    DEST,
    MODULE,
    OUT,
    REQUEST,
    SETS,
    optics,
    row,
    write_rgb,
)
from route3_ff_motion.input_aperture_eval import read_input
from route3_ff_motion.rack_stress import track, worker
from route3_ff_motion.render import restore
from route3_ff_motion.stability import read
from src.ff_disparity import RADIUS, background_gain
from src.ff_input_aperture import InputAperture, estimate, patches

OUTPUT = DEST / "codec.json"


def encode(key, base, folder):
    film = folder / (key + ".mp4")
    with writer(film, 24) as out:
        for j in range(11):
            out.append_data(read_input(base / key, j)[:, :, ::-1].copy())
    frames = folder / key / "input"
    frames.mkdir(parents=True)
    for j, bgr in enumerate(video_images(film, 11, (1280, 720)), 1):
        write_rgb(frames / f"{j:05}.png", bgr[:, :, ::-1])


def compare(key, base, folder, net):
    q0, f0, m0, s0 = optics(key)
    with np.load(folder / key / "input/controls.npz") as z, np.load(folder / key / "track.npz") as t:
        q1, f1, m1 = z["q"], z["focus"], t["masks"]
    s1 = background_gain(q1, f1, m1, RADIUS, REQUEST)
    assert len(q0) == len(q1) == 11
    v = np.array([read_input(base / key, j)[:, :, ::-1] for j in range(11)])
    t = np.array([read_input(folder / key, j)[:, :, ::-1] for j in range(11)])
    loss = np.mean((v.astype("f") - t) ** 2, dtype="d")
    ratios = {}
    for image, label in ((v, "png"), (t, "h264")):
        for q, f, m, s, kind in ((q0, f0, m0, s0, "png"), (q1, f1, m1, s1, "h264")):
            tiles = (patches(image[j], m[j], q[j], float(f[j]), RADIUS * s["gain"]) for j in range(11))
            ratios[label + "_" + kind] = estimate(net, tiles)["ratio"]
    original = read(OUT / (key + ".json"))["estimates"]["aug"]["ratio"]
    np.testing.assert_allclose(ratios["png_png"], original, atol=1e-6, rtol=0)
    # Two-factor average marginal effects, measured in units of input radius fraction.
    effect = (ratios["h264_png"] - original + ratios["h264_h264"] - ratios["png_h264"]) / 2
    out = dict(
        ratios=ratios,
        image=effect,
        controls=ratios["h264_h264"] - original - effect,
        psnr=float(10 * np.log10(255**2 / loss)),
        native_radius=[s0["native_px"], s1["native_px"]],
        mask_iou=float((m0 & m1).sum() / (m0 | m1).sum()),
    )
    print(
        key, np.round(list(ratios.values()), 4), round(out["image"], 4), round(out["controls"], 4), flush=True
    )
    return out


def run(base):
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=base, prefix="compressed-") as tmp:
        folder = Path(tmp)
        with ThreadPoolExecutor(3) as pool:
            futures = [pool.submit(encode, key, base, folder) for key in SETS]
            for key, job in zip(SETS, futures, strict=True):
                job.result()
                track(key, folder / key, row=row(key))
                print("track", key, flush=True)
        torch.cuda.empty_cache()
        worker("magicbokeh", "depth", SETS, folder, entry=MODULE)
        model = restore(InputAperture(), DEST / "aug/net.pt")
        output = {k: compare(k, base, folder, model) for k in SETS}
        if (DEST / "entry/mp4.json").exists():
            other = read(DEST / "entry/mp4.json")["input_aperture"]["ratio"]
            print("entry", other, output["input85-07"]["ratios"]["h264_h264"], flush=True)
        put(OUTPUT, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
