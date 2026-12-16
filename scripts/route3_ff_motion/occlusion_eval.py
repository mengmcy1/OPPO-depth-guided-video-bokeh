"""Paired blind field tests: radius, farther fill, joint, and discrete assignment."""

import json
import time

import cv2
import numpy as np
import torch
from route3_ff_alpha_score import model
from route3_ff_atb import put
from route3_ff_visuals import grid

from route3_ff_motion.cache import RUN
from route3_ff_motion.crossing import ROOT, measure, optical
from route3_ff_motion.data import BORDER, render
from route3_ff_motion.guard import pixels
from route3_ff_motion.occlusion import DEST
from route3_ff_motion.render import restore
from src.aperture_renderer import linear_to_srgb, srgb_to_linear
from src.ff_alpha import distance
from src.ff_defocus import DefocusHead, guarded, pack
from src.ff_plate_optics import camera_lens
from src.ff_rear import RearField, control
from src.ff_shutter import ShutterPlate, background_radius, layer_change, layer_mix
from src.ff_small_splat import SmallSplat


def summarize(rows, names):
    out = {}
    for zone in rows[0]:
        matrix = np.array([r[zone] for r in rows])
        matrix = matrix[matrix[:, 0] > 0]
        sums = matrix.sum(0)
        psnr = 10 * np.log10(3 * sums[0] / sums[1:].clip(min=1.0e-15))
        delta = 10 * np.log10(matrix[:, 1:2].clip(min=1.0e-15) / matrix[:, 1:].clip(min=1.0e-15))
        out[zone] = {
            "cases": len(matrix),
            "psnr": dict(zip(names, psnr.tolist(), strict=True)),
            "median": np.median(delta, 0).tolist(),
            "wins": (delta > 1.0e-6).sum(0).tolist(),
            "losses": (delta < -1.0e-6).sum(0).tolist(),
        }
    return out


@torch.inference_mode()
def run():
    support = model()
    density = restore(ShutterPlate(), RUN / "shutter/plates/fit/net.pt")
    head = restore(DefocusHead("weights"), RUN / "shutter/weights/net.pt")
    model3 = restore(RearField(), DEST / "rear.pt")
    camera = (
        torch.tensor([[800.0, 0.0, 72.0], [0.0, 800.0, 72.0], [0.0, 0.0, 1]], device="cuda"),
        800 * 0.025 / 1.4 / 48,
        0.025 / 1.4,
    )
    renderer = SmallSplat(RUN / "kernel")
    sl = np.s_[BORDER:-BORDER, BORDER:-BORDER]
    start = time.monotonic()
    samples = sorted(ROOT.glob("???.npz"))
    stats = {}
    original = json.loads((ROOT / "summary.json").read_text())
    for mode in ("step", "equal"):
        rows = []
        diagnostic = []
        radii = []
        for index in range(0, len(samples), 16):
            crop = []
            for f in samples[index : index + 16]:
                with np.load(f) as item:
                    crop.append(dict(item))
            batch = list(optical(crop, mode))
            while len(batch) < 16:
                batch.append(batch[-1])
            x = pack(render(batch, support, renderer), "cuda")
            r1 = guarded(x, head(x), variant="low")
            image = x[:, :3]
            d = x[:, 12:13]
            q = x[:, 13:14]
            a, b, _ = density(image, d)
            r0 = background_radius(q, d)
            gate = layer_mix(q, d, r0)
            latent = model3(image, d, q, a, b, r0)
            rn, rf, bg, confidence = control(latent, b, r0)
            sharp = control(latent, b, r0, hard=True)[0]
            for j, obs in enumerate(crop):
                k = slice(j, j + 1)
                raw = srgb_to_linear(image[k])
                hidden = (bg[k], rf[k])
                values = {}
                lenses = {}
                for name, r, fill in [
                    ("original", r0, None),
                    ("radius", rn, None),
                    ("fill", r0, hidden),
                    ("joint", rn, hidden),
                    ("discrete", sharp, hidden),
                ]:
                    rear = camera_lens(b[k], r[k], camera=camera, fill=fill)
                    y = linear_to_srgb(layer_change(raw, b[k], a[k], rear).clamp(0, 1))
                    values[name] = pixels(torch.lerp(r1[k], y, gate[k]))[0]
                    lenses[name] = rear
                rows.append(measure(obs, mode, values))
                alpha = obs["fg"][sl][..., 3]
                region = (abs(distance(alpha > 0.5)) <= 4) & (abs(obs["distance"][sl]) <= 6) & (alpha < 0.95)
                region[:16] = False
                region[-16:] = False
                region[:, :16] = False
                region[:, -16:] = False
                truth = obs[mode + "_true"][sl]
                values_r = [z[j, 0].cpu().numpy()[region] for z in (r0, rn, rf, confidence, gate)]
                if region.any():
                    radii.append(np.stack([truth[region], *values_r], 1))
                diagnostic.append([int(region.sum()), float(confidence[j].mean())])
                if index + j in (0, 4, 7, 36, 64, 80):
                    panel = DEST / f"{mode}-{index + j:03}.png"
                    if not panel.exists():
                        grid(
                            f"{mode} / {index + j}",
                            ["输入", "原背景高斯", "只换半径", "只改填色", "联合估计", "参考"],
                            [
                                [
                                    obs["raw"][sl],
                                    values["original"],
                                    values["radius"],
                                    values["fill"],
                                    values["joint"],
                                    obs[mode + "_ref"][sl],
                                ]
                            ],
                            220,
                            "同一个快门分层头，先估计两个背景深度，再向光线剩余空间补色。",
                        ).save(panel)
            print(mode, len(rows), round(time.monotonic() - start, 2), flush=True)
        table = summarize(rows, list(values))
        ground = np.concatenate(radii)
        agg = {
            "mean_confidence": float(ground[:, 4].mean()),
            "mean_gate": float(ground[:, 5].mean()),
            "center_mae": np.abs(ground[:, 1:3] - ground[:, :1]).mean(0).tolist(),
            "far_mae": float(abs(ground[:, 3] - 12.0).mean()),
            "pixels": len(ground),
        }
        for zone, v in table.items():
            prev = original["modes"][mode][zone]["psnr"]["estimated-gs"]
            assert abs(v["psnr"]["original"] - prev) < 0.001
        stats[mode] = {"regions": table, "intersection_diagnostic": agg}
        put(DEST / (mode + "-raw.json"), {"scores": rows, "diagnostic": diagnostic})
        print(mode, table["intersection"], agg, flush=True)
    put(DEST / "summary.json", {"variants": list(values), "cases": stats, "seconds": time.monotonic() - start})


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run()
