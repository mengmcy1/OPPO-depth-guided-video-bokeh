"""Prepare three contiguous synthetic clips and two RGB-only examples, reusing exact prior windows."""

import json

import cv2
import numpy as np
from route3_ovg_subpixel import ROOT, save_json
from route3_v2data_B_inputs import formal_unit, observed_rgb, to_srgb8

from src.ff_windows import bridge_ranges

FF = ROOT / "outputs/route3-feedforward-2026-12-16"
OUT = ROOT / "outputs/route3-ff-optical-2026-12-16"
CLIPS = ("004", "005", "010", "swan", "dog")


def previous_file(code):
    if code == "swan":
        return FF / "auto-near"
    if code == "dog":
        return OUT / "dog"
    return FF / ("movie-" + code)


def prepare():
    import torch
    from depth_anything_3.api import DepthAnything3
    from route3_v2data_prior_da3 import run_mode

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(22 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    weights = ROOT / "models/DA3NESTED-GIANT-LARGE-1.1"
    model = DepthAnything3.from_pretrained(str(weights)).eval().cuda()
    for code in CLIPS:
        dest = OUT / "bridge" / code
        original = previous_file(code)
        previous = json.loads((original / "clip.json").read_text())
        if (dest / "prior.json").exists():
            continue
        inputs = dest / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        artificial = code.isdigit()
        if artificial:
            name = next((FF / "evaluation-v3").glob("development-" + code + "-*")).name
            unit = formal_unit(name)
        for i in range(22):
            file = inputs / f"{i:06}.npy"
            if file.exists():
                continue
            if artificial:
                data = to_srgb8(observed_rgb(unit, 20 + i))
                if 5 <= i < 16:
                    old = np.load(original / "inputs" / f"{i - 5:06}.npy")
                    np.testing.assert_array_equal(old, data)
                np.save(file, data)
            else:
                file.symlink_to((original / "inputs" / file.name).resolve(strict=True))
        meta = dict(previous, count=22, bridge=True)
        save_json(dest / "clip.json", meta)
        ranges = [(0, 11), (11, 22)]
        windows = [(*r, None) for r in ranges] + list(bridge_ranges(ranges, 11))
        rows = []
        for start, end, seam in sorted(windows):
            f = inputs / f"prior-{start:06}.npz"
            reuse = artificial == (seam is not None)
            if reuse:
                previous_start = 0 if artificial else start
                source = original / "inputs" / f"prior-{previous_start:06}.npz"
                if not f.exists():
                    f.symlink_to(source.resolve(strict=True))
                old = next(
                    r for r in json.loads((original / "prior.json").read_text()) if r["start"] == previous_start
                )
                assert old["end"] - old["start"] == end - start
                row = dict(old, start=start, end=end, reused=True)
            else:
                images = [np.load(inputs / f"{i:06}.npy") for i in range(start, end)]
                data, audit = run_mode(
                    model, "estimated", list(range(end - start)), images, None, None, previous["process_res"]
                )
                if not f.exists():
                    np.savez(f, **data)
                row = dict(audit, start=start, end=end, reused=False)
            if seam is not None:
                row["seam"] = seam
            rows.append(row)
        save_json(dest / "prior.json", rows)
        print("prior", code, flush=True)


if __name__ == "__main__":
    prepare()
