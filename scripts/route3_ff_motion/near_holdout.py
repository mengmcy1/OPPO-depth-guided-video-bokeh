"""Check radius calibration on interventions with previously unseen source assets."""

import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.near_train import DEST, load, synth
from route3_ff_motion.render import restore
from src.aperture_renderer import aperture_disk, srgb_to_linear
from src.ff_near import NearLayer, integrate_local, merge


@torch.inference_mode()
def main():
    target = DEST / "calibration.json"
    if target.exists():
        raise FileExistsError(target)
    model = restore(NearLayer(), DEST / "net.pt")
    data = load("dev", "cuda")
    gen = torch.Generator("cuda").manual_seed(700017)
    points = aperture_disk(12, 1.0, device="cuda", dtype=torch.float32)
    test = []
    for _ in range(64):
        group = synth(data, gen)
        obs, mask, signed, a, pm, _, ref, r = group
        out = model(obs, mask, signed)
        torch.testing.assert_close(
            merge(out.premultiplied, out.opacity, out.sharp), srgb_to_linear(obs), atol=2.0e-6, rtol=0
        )
        actual = integrate_local(torch.cat([pm, a], 1), r, points)
        pred = integrate_local(torch.cat([out.premultiplied, out.opacity], 1), out.radius, points)
        restored = merge(pred[:, :3], pred[:, 3:], out.behind)
        truth = merge(actual[:, :3], actual[:, 3:], srgb_to_linear(ref))
        targetmask = a > 0.5

        def count(x):
            return x.sum((1, 2, 3))

        n = count(targetmask)
        safe = n.clamp_min(1)

        def iou(m, targetmask=targetmask):
            return count(m & targetmask) / count(m | targetmask).clamp_min(1)

        raw = (signed > 1) & (mask < 0.5)
        refined = out.opacity > 0.5
        edge = (actual[:, 3:] > 0.02) & (actual[:, 3:] < 0.98)
        vals = [
            n,
            r.flatten(),
            iou(raw),
            iou(refined),
            count(abs(signed - r) * targetmask) / safe,
            count(abs(out.radius - r) * targetmask) / safe,
            count(out.radius * targetmask) / safe,
            count(refined.float()) / (a.shape[-2] * a.shape[-1]),
            count(raw.float()) / (a.shape[-2] * a.shape[-1]),
            count(edge),
            count((restored - truth).abs() * edge) / 3,
        ]
        test.append(torch.stack(vals, 1))
    rows = torch.cat(test).cpu().numpy()
    result = {
        "dev_crops": len(data),
        "seed": 700017,
        "draws": len(rows),
        "bins": {},
        "notes": "Generated anew from held-out crops with replacement. Bins in pixel radius. Metrics per draw except rendered error, pooled on partial-visibility pixels in linear light.",
    }
    for lo, hi in ((2, 6), (6, 10), (10, 15), (2, 15)):
        sel = (rows[:, 0] > 0) & (rows[:, 1] >= lo) & (rows[:, 1] < hi)
        x = rows[sel]
        t = x.mean(0)
        result["bins"][f"{lo}-{hi}"] = {
            "n": len(x),
            "true_radius": float(t[1]),
            "raw_iou": float(t[2]),
            "network_iou": float(t[3]),
            "raw_abs": float(t[4]),
            "network_abs": float(t[5]),
            "estimated_radius": float(t[6]),
            "linear_mae_in_partial_area": float(x[:, 10].sum() / max(1, x[:, 9].sum())),
        }
    control = rows[rows[:, 0] == 0]
    result["no_near"] = {
        "n": len(control),
        "raw_fraction": float(control[:, 8].mean()),
        "network_fraction": float(control[:, 7].mean()),
    }
    assert np.isfinite(rows).all()
    put(target, result)
    print(result, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
