"""Matched real-clip ablations from a tracked, 720p B baseline saved with --keep-layers."""

import json
from contextlib import ExitStack

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from route3_ff_flicker import OUT, ROOT
from route3_ff_track import extend_background, stabilize
from route3_ff_video import frames, from_cache, letters

from src.aperture_renderer import linear_to_srgb
from src.ff_detail import lift
from src.ff_matte import estimate_silhouette
from src.ff_splat import build_frame, integrate


def encode(path, rate):
    return imageio.get_writer(
        str(path), fps=rate, codec="libx264", quality=9, macro_block_size=None, output_params=["-threads", "2"]
    )


@torch.inference_mode()
def compare(code):
    folder = OUT / f"full-B-{code}"
    meta = json.loads((folder / "clip.json").read_text())
    settings = json.loads((folder / "render.json").read_text())
    w, h = settings["render_size"]
    if not (
        settings["aperture"] == 1.4
        and settings["physical_focal_length_mm"] == 50
        and settings["samples"] == 32
        and settings["subject_coc"] == 0.5
        and settings["extend_background"]
        and (w, h) == (1280, 720)
        and settings["smooth"] == 3
    ):
        raise ValueError("Expected the full 720p B clip at 50 mm, f/1.4 and K32")
    source = frames(
        ROOT
        / "data/raw/DAVIS-2017/DAVIS/JPEGImages/Full-Resolution"
        / ("blackswan" if code == "swan" else "dog")
    )
    with np.load(folder / "track.npz") as f:
        masks = f["masks"]
    rows = []
    with ExitStack() as stack:
        writers = {}
        for mode in ["direct", "matte", "guard"]:
            dest = OUT / f"full-{mode}-{code}"
            dest.mkdir()
            writers[mode] = stack.enter_context(encode(dest / "bokeh.mp4", settings["fps"]))
        for i, rgb, fields in from_cache(folder, meta["count"]):
            raw = next(source)[0]
            np.testing.assert_array_equal(letters(raw)[0], np.load(folder / "inputs" / f"{i:06}.npy"))
            rgb, f = lift(raw, rgb, fields, meta["roi"], (w, h))
            m = masks[i]
            f, focus, _ = stabilize(f, m, 0.5)
            if focus is None:
                raise ValueError("Lost the tracked support")
            f, _ = extend_background(f, m, rgb, focus)
            if abs(focus - settings["frames"][i]["raw_focus"]) > 1.0e-6:
                raise ValueError("Baseline geometry mismatch")
            matte = estimate_silhouette(rgb, m, f["z"], focus, focus, float(f["K"][0, 0]) * 0.025 / 1.4, 0.5)
            args = [torch.as_tensor(x, device="cuda") for x in [rgb, f["K"], f["z"], f["z2"], f["rear"]]]
            gs = build_frame(*args, f["tears"])
            results = integrate(gs, focus, 1.4, 32, diagnostics=True, silhouette=matte)
            photos = {}
            for key, mode in [("unmodified", "direct"), ("ungated", "matte"), ("layers", "guard")]:
                image = linear_to_srgb(results[key]).clamp(0, 1)
                pixels = (255 * image + 0.5).byte().cpu().numpy()
                writers[mode].append_data(pixels)
                photos[mode] = pixels
            if i in [0, 21, 22, len(masks) - 1]:
                off = integrate(gs, focus, float("inf"), 1, diagnostics=True, silhouette=matte)
                zero = {}
                for key in ["visible", "layers"]:
                    mse = float((linear_to_srgb(off[key]) - linear_to_srgb(gs.rgb)).square().mean())
                    zero[key] = float(-10 * np.log10(max(1.0e-12, mse)))
                assert torch.equal(off["unmodified"], off["layers"])
                del off
            else:
                zero = None
            active = matte.confidence > 0
            assert np.array_equal(photos["guard"][~active], photos["direct"][~active])
            rows.append(
                {
                    "frame": i + 1,
                    "focus": focus,
                    "coverage": int(active.sum()),
                    "proposed": int((matte.support > 0).sum()),
                    "zero": zero,
                }
            )
            del gs, results, args
            if i % 10 == 0:
                print(code, i, rows[-1], flush=True)
    with (OUT / f"full-pairs-{code}.json").open("x") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", choices=["swan", "dog"])
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    compare(parser.parse_args().code)
