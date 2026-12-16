"""Isolate foreground-depth changes on the unmodified libby input and subject trajectory."""

import argparse
import json
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import EXTRA, OUT, put
from route3_ff_track import extend_background, stabilize
from route3_ff_video import from_cache
from route3_ff_visuals import writer

from src.aperture_renderer import linear_to_srgb
from src.ff_detail import lift
from src.ff_matte import estimate_silhouette
from src.ff_occluder import near_consensus, temporal_near
from src.ff_splat import build_frame, integrate


@torch.inference_mode()
def render(temporal=False):
    origin = EXTRA / "libby-C"
    root = OUT / "libby"
    dest = root / ("temporal" if temporal else "spatial")
    dest.mkdir()
    with np.load(origin / "track.npz") as f:
        masks = f["masks"]
    ref = json.loads((origin / "render.json").read_text())["frames"]
    rows = []

    def capture():
        for idx, small, fields in from_cache(origin, len(masks)):
            source = cv2.imread(str(root / "input" / f"{idx + 1:05d}.png"))
            rgb, f = lift(source, small, fields, (0, 112, 512, 288), (1280, 720))
            mask = masks[idx]
            f, focus, _ = stabilize(f, mask, 0.5)
            assert abs(focus - ref[idx]["focus"]) < 1.0e-6
            f, _ = extend_background(f, mask, rgb, focus)
            lens = float(f["K"][0, 0]) * 0.025 / 1.4
            yield source, rgb, f, focus, lens, lens * (1.0 / f["z"] - 1.0 / focus)

    observations = capture()
    last, current, nxt = None, next(observations), next(observations)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    begin = time.monotonic()
    with writer(dest / "bokeh.mp4", 24) as movie:
        for i, mask in enumerate(masks):
            source, rgb, f, focus, lens, _ = current
            matte = estimate_silhouette(rgb, mask, f["z"], focus, focus, lens, 0.5)
            if temporal:
                neighbours = []
                if last is not None and nxt is not None:
                    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
                    for j, row in [(i - 1, last), (i + 1, nxt)]:
                        shift = flow.calc(gray, cv2.cvtColor(row[0], cv2.COLOR_BGR2GRAY), None)
                        neighbours.append((shift, row[0], masks[j], row[5]))
                changed, count = temporal_near(f, mask, source, focus, lens, neighbours)
            else:
                changed, count = near_consensus(f, mask, source, focus, lens)
            assert np.array_equal(changed["z"][mask], f["z"][mask])
            gs = build_frame(
                *[
                    torch.as_tensor(x, device="cuda")
                    for x in [rgb, f["K"], changed["z"], changed["z2"], f["rear"]]
                ],
                f["tears"],
            )
            result = integrate(gs, focus, 1.4, 32, silhouette=matte)["layers"]
            pixels = (linear_to_srgb(result).clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()
            movie.append_data(pixels)
            rows.append({"frame": i + 1, "count": count})
            if 22 <= i <= 29:
                np.savez(
                    dest / f"{i + 1:02}.npz",
                    before=lens * (1 / f["z"] - 1 / focus),
                    after=lens * (1 / changed["z"] - 1 / focus),
                    mask=mask,
                    confidence=matte.confidence,
                )
            del gs, result
            last, current, nxt = current, nxt, next(observations, None)
            if i % 5 == 0:
                print(i + 1, count, round(time.monotonic() - begin, 2), flush=True)
    put(dest / "render.json", {"frames": rows, "seconds": time.monotonic() - begin})


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("--temporal", action="store_true")
    render(parser.parse_args().temporal)
