"""Joint occupancy / plate colour / depth / residual-ray intervention on fixed cases.

This is a four-factor diagnostic. The only deployment cell is pppp with
the fallback. Each letter g denotes use of ground truth for that variable.
No fitted image-space coefficients, training or per-case selection.
"""

import json
import time
from itertools import product

import cv2
import numpy as np
import torch
from route3_ff_alpha_score import model
from route3_ff_atb import put

from route3_ff_motion.cache import RUN
from route3_ff_motion.crossing import ROOT, SEED, measure, optical
from route3_ff_motion.data import BORDER, render
from route3_ff_motion.plate import tensor
from route3_ff_motion.render import restore
from route3_ff_motion.scene import background_patch, manifest, prepare
from src.aperture_renderer import linear_to_srgb, srgb_to_linear
from src.ff_defocus import DefocusHead, guarded, pack
from src.ff_plate_optics import camera_lens
from src.ff_shutter import (
    ShutterPlate,
    background_radius,
    feasible,
    layer_change,
    layer_mix,
)
from src.ff_small_splat import SmallSplat


def rear(i, d, fg, backgrounds):
    # Reconstruct only the hidden source. Verify the centre observation
    # against the immutable study image, using the same source draw.
    rng = np.random.default_rng(SEED + i)
    _, _, _, x, _ = prepare(fg[i], "dev")
    rng.integers(len(x))
    a, b = [background_patch(record, rng) for record in backgrounds[2 * i : 2 * i + 2]]
    mask = d["alpha"][..., None]
    np.testing.assert_array_equal(a * mask + (1 - mask) * b, d["plate"])
    return b


def summarize(rows, names):
    out = {}
    for zone in rows[0]:
        matrix = np.asarray([r[zone] for r in rows])
        matrix = matrix[matrix[:, 0] > 0]
        joint = matrix.sum(0)
        psnr = 10 * np.log10(3 * joint[0] / joint[1:].clip(min=1.0e-15))
        out[zone] = {"cases": len(matrix), "psnr": dict(zip(names, psnr.tolist(), strict=True))}
    return out


@torch.inference_mode()
def run():
    fg, bg = manifest()
    lookup = {r["asset_id"]: r for r in bg["dev"]}
    backgrounds = [lookup[key] for key in json.loads((ROOT / "inputs.json").read_text())["backgrounds"]]
    support = model()
    density = restore(ShutterPlate(), RUN / "shutter/plates/fit/net.pt")
    head = restore(DefocusHead("weights"), RUN / "shutter/weights/net.pt")
    cam = (
        torch.tensor([[800.0, 0, 72.0], [0, 800.0, 72.0], [0, 0, 1]], device="cuda"),
        800 * 0.025 / 1.4 / 48,
        0.025 / 1.4,
    )
    renderer = SmallSplat(RUN / "kernel")
    sl = np.s_[BORDER:-BORDER, BORDER:-BORDER]
    start = time.monotonic()
    paths = sorted(ROOT.glob("???.npz"))
    rows = []
    for index in range(0, len(paths), 16):
        crop = []
        for f in paths[index : index + 16]:
            with np.load(f) as items:
                crop.append(dict(items))
        batch = list(optical(crop, "step"))
        while len(batch) < 16:
            batch.append(batch[-1])
        data = render(batch, support, renderer)
        x = pack(data, "cuda")
        r1 = guarded(x, head(x), variant="low")
        a, b, _ = density(x[:, :3], x[:, 12:13])
        rad = background_radius(x[:, 13:14], x[:, 12:13])
        trust = layer_mix(x[:, 13:14], x[:, 12:13], rad)
        for j, d in enumerate(crop):
            ii = slice(j, j + 1)
            raw = srgb_to_linear(x[ii, :3])

            def u8(y):
                return (y[0].permute(1, 2, 0) * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()

            y = {"R1": u8(r1[ii])}
            hidden = tensor(rear(index + j, d, fg["dev"], backgrounds)[sl])
            for ia, ib, ir, ih in product("pg", repeat=4):
                name = ia + ib + ir + ih
                alpha = a[ii] if ia == "p" else tensor(d["fg"][sl][..., 3])
                plate = b[ii] if ib == "p" else tensor(d["plate"][sl])
                radius = rad[ii] if ir == "p" else tensor(d["step_true"][sl])
                colors, _ = feasible(raw, plate, alpha)
                donor = None if ih == "p" else (hidden, torch.full_like(radius, 12.0))
                blur = camera_lens(colors, radius, camera=cam, fill=donor)
                pred = linear_to_srgb(layer_change(raw, colors, alpha, blur).clamp(0, 1))
                y[name] = u8(torch.lerp(r1[ii], pred, trust[ii]))
                y[name + "-all"] = u8(pred)
            rows.append(measure(d, "step", y))
        print(len(rows), round(time.monotonic() - start, 2), flush=True)
    assert len(rows) == 91
    summary = summarize(rows, list(y))
    put(ROOT / "factors-details.json", {"order": list(y), "entries": rows})
    put(
        ROOT / "factors.json",
        {
            "order": ["foreground_alpha", "background_colour", "background_radius", "farther_fill"],
            "seconds": time.monotonic() - start,
            "summary": summary,
        },
    )
    print(summary["intersection"]["psnr"])


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run()
