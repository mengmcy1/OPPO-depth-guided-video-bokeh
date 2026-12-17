"""Native four-clip review. Review labels enter only after rendering."""

import argparse
import subprocess
import time

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from route3_ff_flicker import correspondence, luma
from route3_ff_motion.camera_review import check_mp4
from route3_ff_motion.rack_atb import REAL, load, path_specs
from route3_ff_motion.rack_real import film, layout
from route3_ff_motion.reel import badge
from route3_ff_motion.scores import average, full_measure
from route3_ff_motion.validation import check_annotation

from route3_ff_optics.data import OUT, dump
from route3_ff_optics.evaluate import load_model
from route3_ff_optics.motion import (
    RADIUS,
    SIZE,
    Clip,
    inference,
    load_occluder,
    mix,
    old_fields,
)
from src.ff_alpha import distance
from src.ff_optical_gs import display
from src.ff_quadrature import pupil


def real_frames(code, atb, shutter, blocker, models, samples, local=False):
    clip = Clip(code)
    ref, info = load(atb, code)
    _, _, _, _, focus, t, controls = path_specs(code, "profile")
    np.testing.assert_array_equal(t, clip.t)
    np.testing.assert_array_equal(focus, info["focus"])
    disk = pupil(samples, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    for j, amount in enumerate(t):
        x = clip.sensors(j)
        observed = x[0, :3].permute(1, 2, 0).cpu().numpy()
        prior = old_fields(clip, j, x, shutter, blocker)
        layers = {m: net(x) for m, net in models.items()}
        main = layers["mixed"]
        out = {"ATB": ref[j]}
        diagnostics = {}
        settings = [
            ("original", main, "fixed", "both_filter"),
            ("mixed", main, "ray", "locked_filter"),
            ("cycles", layers["static"], "ray", "locked_filter"),
            ("planes", main, "fixed", "planes_filter"),
        ]
        if local:
            settings = [
                settings[0],
                ("local", main, "ray", "local_filter"),
                ("local_c", layers["static"], "ray", "local_filter"),
            ]
        for name, base, method, option in settings:
            state = mix(base, prior, option, amount, disk)
            out[name] = inference(state, amount, disk, method)
            if name in ("mixed", "cycles", "local", "local_c"):
                depth = state.d[0, 1]
                bg = prior["alpha"][0, 0] < 0.01
                q = torch.quantile(depth[bg], depth.new_tensor([0.1, 0.5, 0.9]))
                diagnostics[name] = {
                    "background_q": q.tolist(),
                    "near_blur_median": float(((depth[bg] - 1).abs() * RADIUS).median()),
                    "far_blur_median": float((depth[bg].abs() * RADIUS).median()),
                }
                exact = mix(base, prior, option.removesuffix("_filter"), amount, disk)
                pinhole = (display(exact.pinhole())[0] * 255).round().byte()
                if not torch.equal(pinhole, x[0, :3]):
                    raise RuntimeError("Pinhole factorization changed")
        yield j, amount, observed, out, diagnostics, controls


def video_frame(code, j, n, t, raw, views):
    key = "local" if "local" in views else "mixed"
    label = "候选  ·  仅更新遮挡区" if key == "local" else "候选  ·  光圈监督与背景高斯"
    im = layout(code, j, n, t, [raw, views["ATB"], views["original"], views[key]])
    for off, text in [(0, "原版  ·  主体跟踪与近物遮挡"), (768, label)]:
        bar = badge(text, off > 0)
        im[480:524, off : off + 768] = [18, 35, 41]
        im[480:524, off : off + bar.shape[1]] = bar
    block = badge("ATB  ·  同一拉焦进度")
    im[:44, 768:] = [18, 35, 41]
    im[:44, 768 : 768 + block.shape[1]] = block
    return im


@torch.inference_mode()
def review(code, folder, atb, shutter, blocker, nets, local):
    movie = folder / (code + ".mp4")
    n = len(np.load(atb / (code + ".npy"), mmap_mode="r"))
    old = prev = None
    scores = []
    frames = []
    with film(movie, fps=12) as out:
        for j, amount, rgb, views, aux, meta in real_frames(code, atb, shutter, blocker, nets, 32, local):
            a, _ = check_annotation(code, j + 1)
            gt = cv2.resize(a.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
            lum = luma(rgb)
            flow = correspondence(old, lum) if old is not None else None
            values, prev = full_measure(rgb, distance(gt), views, prev, flow)
            old = lum
            frames.append({"number": j + 1, "amount": amount, "values": values, "aux": aux})
            scores.append(values)
            out.send(video_frame(code, j, n, amount, rgb, views))
            if (
                j in {0, n // 2, n - 1}
                or (code == "goat" and j in (11, 12))
                or (code == "libby" and j in (25, 26, 27))
            ):
                with (folder / f"{code}-{j + 1:02}.npz").open("xb") as f:
                    np.savez(f, rgb=rgb, **views)
    check_mp4(movie, n)
    summary = {}
    for name, subset in [
        ("near", scores[: meta["first"]]),
        ("far", scores[meta["last"] - 1 :]),
        ("full", scores),
    ]:
        summary[name] = average(subset)
    dump(folder / (code + ".json"), {"metrics": summary, "frames": frames})
    return n


def combine(folder, counts):
    path = folder / "OPPO-optical-GS.mp4"
    listing = folder / "parts.txt"
    with listing.open("x") as f:
        for code in counts:
            f.write(f"file '{code}.mp4'\n")
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-n",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-i",
            str(listing),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(path),
        ],
        check=True,
    )
    check_mp4(path, sum(counts.values()))


def run(dest, *, local=False):
    t0 = time.monotonic()
    atb = OUT / "real-atb"
    counts = {}
    blocker = load_occluder()
    shutter = load_model(OUT, "init").shutter
    nets = {"mixed": load_model(OUT / "mixed", "ray"), "static": load_model(OUT / "v2", "ray")}
    dest.mkdir(parents=True)
    for code in REAL:
        counts[code] = review(code, dest, atb, shutter, blocker, nets, local)
        print(code, counts[code], round(time.monotonic() - t0, 2), flush=True)
    combine(dest, counts)


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    p.add_argument("dest")
    p.add_argument("--local", action="store_true")
    args = p.parse_args()
    run(OUT / args.dest, local=args.local)
