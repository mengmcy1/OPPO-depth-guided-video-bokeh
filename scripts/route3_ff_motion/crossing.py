"""Paired background-depth discontinuities at a moving focused silhouette.

Each input is used twice, with the same two synthetic background colours,
same foreground motion, same shutter, same guides and same aperture.
Vary only the depth of the nearer of two background layers. Both are
behind the focal plane. The paired renderer comparison changes only
the transport of the shutter head's predicted plate.
"""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.cache import RUN
from route3_ff_motion.data import BORDER, SIDE, construct, render
from route3_ff_motion.scene import (
    background_patch,
    blocked,
    expose,
    manifest,
    prepare,
    shift,
)
from src.ff_motion import byte, srgb

ROOT = RUN / "crossings"
SEED = 35521


def make(data):
    i, row, backgrounds = data
    dest = ROOT / f"{i:03d}.npz"
    if dest.exists():
        return
    rng = np.random.default_rng(SEED + i)
    rgba, m, _, x, y = prepare(row, "dev")
    j = int(rng.integers(len(x)))
    h = SIDE // 2
    xx, yy = np.clip([x[j], y[j]], h, np.array(m.shape[::-1]) - h)
    cut = np.s_[yy - h : yy + h, xx - h : xx + h]
    # A depth step crosses the physical edge of the focused animal.
    a, b = [background_patch(record, rng) for record in backgrounds]
    y, x = np.indices((SIDE, SIDE), dtype="f")
    phi = rng.uniform(0, 2 * math.pi)
    dist = (x - h) * math.cos(phi) + (y - h) * math.sin(phi)
    if i % 2:
        dist = np.abs(dist + rng.uniform(3, 10)) - rng.uniform(4, 10)
    alpha = (0.5 - dist).clip(0, 1)
    plate = alpha[..., None] * a + (1 - alpha[..., None]) * b
    card = np.dstack((a * alpha[..., None], alpha))
    angle = rng.uniform(0, 2 * math.pi)
    vf = rng.uniform(2, 16) * np.array([math.cos(angle), math.sin(angle)])
    observed, _, subject = expose(rgba[cut], plate, vf, (0, 0), 0.0)

    # Identical perturbations in both arms. A proxy for depth estimation,
    # never used for optical targets or scoring.
    def bias(field):
        return cv2.GaussianBlur(shift(field, rng.uniform(-2.0, 2.0, 2)), (0, 0), 2.0)

    vector = [bias(alpha), bias(subject[..., 3])]
    front = subject[..., :3]
    t = 1 - subject[..., 3:]
    common = {
        "raw": byte(srgb(observed)),
        "mask": m[cut],
        "distance": dist,
        "fg": subject,
        "plate": plate,
        "alpha": alpha,
        "name": row["asset_id"],
    }
    for mode, near in [("equal", 12.0), ("step", 3.0)]:
        # Both signs are negative in the shifted-source convention.
        ref = blocked(np.zeros_like(b), np.ones_like(t), b, 12.0, card, -near, samples=384)
        base_r = np.where(alpha > 0.5, near, 12.0).astype("f")
        prior = -(near * vector[0] + 12 * (1 - vector[0])) * (1 - vector[1])
        common.update(
            {mode + "_ref": byte(srgb(front + t * ref)), mode + "_free": prior, mode + "_true": base_r}
        )
    temp = dest.with_suffix(".part.npz")
    np.savez(temp, **common)
    temp.replace(dest)


def create():
    ROOT.mkdir(exist_ok=True)
    fg, bg = manifest()
    used = {x["bg"] for x in json.loads((RUN / "shutter/dev/index.json").read_text())}
    for key in ["movies", "tilt"]:
        used.update(x["bg"] for x in json.loads((RUN / key / "plan.json").read_text()))
    backgrounds = [row for row in bg["dev"] if row["asset_id"] not in used]
    np.random.default_rng(SEED).shuffle(backgrounds)
    assert len(backgrounds) >= 2 * len(fg["dev"])
    start = time.monotonic()
    with ThreadPoolExecutor(7) as pool:
        jobs = [(i, row, backgrounds[2 * i : 2 * i + 2]) for i, row in enumerate(fg["dev"])]
        for n, _ in enumerate(pool.map(make, jobs)):
            if n % 15 == 0:
                print(n, round(time.monotonic() - start, 2), flush=True)
    put(
        ROOT / "inputs.json",
        {
            "seed": SEED,
            "development_assets": len(jobs),
            "seconds": time.monotonic() - start,
            "backgrounds": [r["asset_id"] for r in backgrounds[: 2 * len(jobs)]],
        },
    )


def optical(batch, mode):
    for d in batch:
        a = d["fg"][..., 3]
        sample = d["raw"], d[mode + "_ref"], a, d["mask"], d[mode + "_free"], d["alpha"], {}
        yield sample, construct(sample)


def measure(d, mode, values):
    from src.ff_alpha import distance

    partial = d["fg"][..., 3]
    edge = abs(distance(partial > 0.5)) <= 4
    region = abs(d["distance"]) <= 6
    zones = {
        "image": np.ones_like(edge),
        "animal": edge,
        "step": region & (partial < 0.95),
        "intersection": region & edge & (partial < 0.95),
        "visible": region & (partial < 0.02),
    }
    c = BORDER + 16
    ref = d[mode + "_ref"][c:-c, c:-c]
    error = np.stack([((p[16:-16, 16:-16].astype("f") - ref) / 255.0) ** 2 for p in values.values()]).sum(-1)
    result = {}
    for key, m in zones.items():
        mask = m[c:-c, c:-c]
        result[key] = [int(mask.sum()), *error[:, mask].sum(1, dtype="float64").tolist()]
    return result


def summarize(rows, names):
    out = {}
    for key in rows[0]:
        a = np.asarray([r[key] for r in rows])
        a = a[a[:, 0] > 0]
        cells = a.sum(0)
        pooled = 10 * np.log10(3 * cells[0] / cells[1:].clip(1.0e-14))
        out[key] = {
            "pixels": int(cells[0]),
            "cases": len(a),
            "psnr": dict(zip(names, pooled.tolist(), strict=True)),
        }
        for stage in ("oracle", "known", "estimated"):
            l = names.index(stage + "-lookup") + 1
            g = names.index(stage + "-gs") + 1
            diff = 10 * np.log10(a[:, l].clip(min=1.0e-12) / a[:, g].clip(min=1.0e-12))
            out[key][stage] = {
                "median": float(np.median(diff)),
                "wins": int((diff > 1.0e-6).sum()),
                "losses": int((diff < -1.0e-6).sum()),
            }
    return out


@torch.inference_mode()
def run():
    from route3_ff_alpha_score import model
    from route3_ff_visuals import grid

    from route3_ff_motion.plate import tensor
    from route3_ff_motion.render import restore
    from src.aperture_renderer import linear_to_srgb, srgb_to_linear
    from src.ff_defocus import DefocusHead, guarded, pack
    from src.ff_plate_optics import camera_lens
    from src.ff_shutter import ShutterPlate, background_radius, layer_change, layer_mix
    from src.ff_small_splat import SmallSplat

    support = model()
    density = restore(ShutterPlate(), RUN / "shutter/plates/fit/net.pt")
    head = restore(DefocusHead("weights"), RUN / "shutter/weights/net.pt")
    camera = (
        torch.tensor([[800.0, 0.0, 72.0], [0.0, 800.0, 72.0], [0.0, 0.0, 1.0]], device="cuda"),
        800 * 0.025 / 1.4 / 48,
        0.025 / 1.4,
    )
    fast = SmallSplat(RUN / "kernel")
    sl = np.s_[BORDER:-BORDER, BORDER:-BORDER]
    t = time.monotonic()
    scores = {}
    samples = sorted(ROOT.glob("???.npz"))
    assert len(samples) == 91
    for mode in ["equal", "step"]:
        rows = []
        for index in range(0, len(samples), 16):
            batch = []
            for file in samples[index : index + 16]:
                with np.load(file) as items:
                    batch.append(dict(items))
            scene = list(optical(batch, mode))
            while len(scene) < 16:
                scene.append(scene[-1])
            record = render(scene, support, fast)
            x = pack(record, "cuda")
            low = guarded(x, head(x), variant="low")
            alpha, plate, _ = density(x[:, :3], x[:, 12:13])
            inferred = background_radius(x[:, 13:14], x[:, 12:13])
            trust = layer_mix(x[:, 13:14], x[:, 12:13], inferred)
            for j, d in enumerate(batch):
                slot = slice(j, j + 1)

                def image(v):
                    return (v[0].permute(1, 2, 0) * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()

                def display(v):
                    return linear_to_srgb(v.clamp(0, 1)).clamp(0, 1)

                inputs = x[slot, :3]
                y = {"A": image(x[slot, 3:6]), "R1": image(low[slot])}
                true = tensor(d[mode + "_true"][sl])
                for kind, cam in [("lookup", None), ("gs", camera)]:
                    # Exact colour, occupancy and nearest visible plate depth.
                    # Neither renderer receives hidden texels under the second blocker.
                    lens = camera_lens(tensor(d["plate"][sl]), true, camera=cam)
                    fg = tensor(d["fg"][sl])
                    y["oracle-" + kind] = image(display(fg[:, :3] + (1 - fg[:, 3:]) * lens))
                    for key, r in [("known", true), ("estimated", inferred[slot])]:
                        rear = camera_lens(plate[slot], r, camera=cam)
                        rgb = display(layer_change(srgb_to_linear(inputs), plate[slot], alpha[slot], rear))
                        y[key + "-" + kind] = image(torch.lerp(low[slot], rgb, trust[slot]))
                rows.append(measure(d, mode, y))
                if index + j in (0, 4, 7, 36, 64, 80):
                    panel = ROOT / f"{mode}-{index + j:03}.png"
                    if not panel.exists():
                        grid(
                            f"{mode} / {index + j}",
                            ["输入", "中心层查找", "中心层高斯", "估计查找", "估计高斯", "参考"],
                            [
                                [
                                    d["raw"][sl],
                                    y["oracle-lookup"],
                                    y["oracle-gs"],
                                    y["estimated-lookup"],
                                    y["estimated-gs"],
                                    d[mode + "_ref"][sl],
                                ]
                            ],
                            218,
                            "第二、三列使用真实中心层颜色和深度。估计列共用所有预测，只改变背景投影。",
                        ).save(panel)
            print(mode, len(rows), round(time.monotonic() - t, 2), flush=True)
        scores[mode] = summarize(rows, list(y))
        put(ROOT / (mode + "-details.json"), rows)
    put(
        ROOT / "summary.json",
        {"modes": scores, "seconds": time.monotonic() - t, "calls": fast.calls, "fallbacks": fast.fallbacks},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["create", "render"])
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if parser.parse_args().action == "create":
        create()
    else:
        run()
