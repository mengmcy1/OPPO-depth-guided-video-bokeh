"""Study coverage, background decomposition, and the 3D version on equal apertures."""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import OUT, origin, put
from route3_ff_atb_review import SIZES
from route3_ff_controlled import RADIUS

from route3_ff_motion.cache import CODES, RUN, load, previous
from route3_ff_motion.data import DATA, read
from route3_ff_motion.guard import pixels
from route3_ff_motion.new import COUNT, NEW, POINTS
from route3_ff_motion.plate_data import PLATES
from route3_ff_motion.render import restore
from src.aperture_renderer import linear_to_srgb, srgb_to_linear
from src.ff_detail import crop_scale_intrinsics
from src.ff_plate_optics import camera_lens, compose_plate
from src.ff_shutter import ShutterPlate, layer_change


def tensor(d):
    x = torch.as_tensor(d, dtype=torch.float32, device="cuda")
    return x.permute(2, 0, 1)[None] if x.ndim == 3 else x[None, None]


def camera(folder, code, j):
    path = folder / code if code in POINTS or code.startswith("sequence-") else origin(code)
    with np.load(path / "gaussians" / f"{j - 1:06d}.npz") as f:
        k = crop_scale_intrinsics(f["K"], (0, 112, 512, 288), (1280, 720))
    with np.load(folder / code / "input/controls.npz") as f:
        fd = float(f["focus"][j - 1])
    anchor = RADIUS * (1 + fd)
    return (
        torch.as_tensor(k, dtype=torch.float32, device="cuda"),
        float(k[0, 0]) * 0.025 / 1.4 / anchor,
        0.025 / 1.4,
    )


def variants(net, d, cam):
    raw = tensor(d["raw"]) / 255
    dist = tensor(d["distance"])
    free = tensor(d["free"])
    base = linear_to_srgb(tensor(d["base"])).clamp(0, 1)
    result, a = compose_plate(net, raw, dist, free, base, camera=cam, inspect=True)
    # Same occupancy as the plate, but no colour separation.
    linear = srgb_to_linear(raw)
    ordinary = camera_lens(linear, a["plate_radius"])
    keep = layer_change(linear, linear, a["alpha"], ordinary)
    alpha = torch.lerp(base, linear_to_srgb(keep.clamp(0, 1)), a["trust"])
    predictions = {"shutter": result, "planar": a["lookup"], "occupancy": alpha}
    if not all(torch.isfinite(v).all() for v in predictions.values()):
        raise ValueError("Nonfinite image")
    return {k: pixels(v)[0] for k, v in predictions.items()}, a


@torch.inference_mode()
def main(mode):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    start = time.monotonic()
    net = restore(ShutterPlate(), PLATES / "fit/net.pt")
    if mode == "dev":
        for k in ("shutter", "planar", "occupancy"):
            (DATA / k).mkdir(exist_ok=True)
        cam = (
            torch.tensor([[800.0, 0, 72.0], [0, 800.0, 72.0], [0, 0, 1]], device="cuda"),
            800 * 0.025 / 1.4 / 48,
            0.025 / 1.4,
        )
        latent = []
        for i, (_, d) in enumerate(read("dev")):
            predictions, a = variants(net, d, cam)
            for k, v in predictions.items():
                name = DATA / k / f"{i:04d}.npy"
                if not name.exists():
                    np.save(name, v)
            alpha = a["alpha"].cpu().numpy()[0, 0]
            region = (abs(d["distance"]) <= 8) & (cv2.dilate(d["pole"], np.ones((31, 31), "uint8")) < 0.001)
            latent.append(
                [
                    int(region.sum()),
                    float(abs(d["alpha"] - alpha)[region].sum()),
                    float(abs(d["alpha"] - d["model"])[region].sum()),
                ]
            )
            if not i % 50:
                print("dev", i, round(time.monotonic() - start, 2), flush=True)
        assert i == 363
        total = np.sum(latent, axis=0)
        put(
            PLATES / "coverage.json",
            {
                "n": int(total[0]),
                "shutter": total[1] / total[0],
                "prior": total[2] / total[0],
                "seconds": time.monotonic() - start,
            },
        )
        return
    codes = list(POINTS) if mode == "extra" else CODES
    folder = NEW if mode == "extra" else OUT
    count = 0
    for code in codes:
        dest = RUN / "plate" / code
        dest.mkdir(exist_ok=True, parents=True)
        ids = (
            sorted(previous(code))
            if mode == "short"
            else range(1, (COUNT if mode == "extra" else SIZES[code]) + 1)
        )
        for j in ids:
            fname = dest / f"{j:03d}.npz"
            if fname.exists():
                continue
            pred, info = variants(net, load(code, j), camera(folder, code, j))
            if mode == "short":
                inspect = dest / f"fields-{j:03d}.npz"
                if not inspect.exists():
                    np.savez(
                        inspect, **{k: y[0].half().cpu().numpy() for k, y in info.items() if k != "lookup"}
                    )
            temp = fname.with_suffix(".part.npz")
            np.savez(temp, **pred)
            temp.replace(fname)
            count += 1
        print(mode, code, count, round(time.monotonic() - start, 2), flush=True)
    put(RUN / "plate" / (mode + ".json"), {"n": count, "seconds": time.monotonic() - start})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["short", "all", "extra", "dev"])
    main(p.parse_args().mode)
