"""Fixed-focus evaluation of high-contrast background left next to a thin silhouette.

The previous renderer and all checkpoints are read-only. Targets are opened
only after the forward pass. Use the exact 720p short-video controls, which
differ from the continuous focus-pull experiment.
"""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_motion.full_review import (
    RADIUS,
    control,
    distance_at,
    pair,
    read_input,
    single,
    source,
)
from route3_ff_motion.input_aperture_strength import SAVE, key, rect
from route3_ff_motion.post_factors import DEST, simulator
from route3_ff_motion.stability import read

from route3_ff_optics.data import OUT, dump
from src.ff_horn_support import exit_weight, revert, thin_proximity
from src.ff_shutter import background_radius, layer_mix


def encode(x):
    return (x[0].permute(1, 2, 0) * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()


def forward(
    net, src, mask, q, f, adj, strength, radius, used, *, response=None, details=False, extended=False
):
    gate, d = control(q, f, mask, strength, radius, used)
    v, x = net(
        src,
        None,
        None,
        mask,
        d,
        f,
        adjacent=adj,
        strength=strength,
        samples=32,
        scheme="split",
        keep_input=True,
        keep_float=True,
        response=response,
    )
    raw = cv2.resize(src, (q.shape[1], q.shape[0]), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    dist, signed = x[:, 12:13], x[:, 13:14]
    current, ctrl = v["adaptive"], v["low"]
    adjacent = None
    if extended == "travel" and adj is not None:
        a, b, step = adj
        adjacent = (
            torch.as_tensor(a, device=x.device)[None, None],
            torch.as_tensor(b, device=x.device)[None, None],
            step,
        )
    ex = exit_weight(dist, signed, adjacent=adjacent)
    prox = torch.as_tensor(thin_proximity(mask, extended_only=extended), device=x.device)[None, None]
    options = {
        "single": current,
        "narrow": revert(current, ctrl, ex * prox),
        "all": revert(current, ctrl, ex),
    }
    images = {k: single(raw, encode(image), used, gate) for k, image in options.items()}
    if not np.array_equal(images["single"][mask], images["narrow"][mask]):
        raise ValueError("Unexpected change inside track")
    extra = {}
    if details:
        alpha, _bg, _ = net.plate(x[:, :3], dist)
        far = background_radius(signed, dist)
        maps = {
            "mask": torch.as_tensor(mask, device=x.device)[None, None],
            "distance": dist,
            "adjusted_coc": signed,
            "alpha": alpha,
            "radius": far,
            "trust": layer_mix(signed, dist, far),
            "gate": ex * prox,
            "coverage": x[:, 16:17],
        }
        extra = {k: p[0, 0].cpu().numpy() for k, p in maps.items()}
        extra["coc"] = (q - f) * strength
        extra["factor"] = gate * used
        extra["raw"] = raw
        extra["low"] = encode(ctrl)
        extra.update({k: encode(v[k]) for k in ("plain", "base", "joint", "adaptive")})
    return images, extra


@torch.inference_mode()
def real(dest, extended=False):
    from route3_ff_flicker import correspondence, luma
    from route3_ff_motion.render import restore
    from route3_ff_motion.scores import average, full_measure
    from route3_ff_motion.validation import check_annotation

    from src.ff_alpha import distance
    from src.ff_aperture_response import Response

    net = simulator(("adaptive", "base", "low", "plain", "joint"))
    model = restore(Response(True, normalize=True), DEST / "supervised/angular/net.pt")
    t0 = time.monotonic()
    for name in ["goat", "dog", "swan", "libby"]:
        folder, q, f, m = source(name)
        dist = distance_at(m)
        info = read(SAVE / f"{name}-16.json")
        used = read(SAVE / f"estimate-{name}-16.json")["estimates"]["aug"]["used"]
        assert info["angular"] == (name == "libby")
        checked = 0
        rows = []
        counts = []
        prev = last = None
        path = dest / name
        if (path / "review.json").exists():
            continue
        path.mkdir(parents=True, exist_ok=True)
        for i in range(len(m)):
            j = i + 1
            src = read_input(folder, i)
            images, extra = forward(
                net,
                src,
                m[i],
                q[i].astype("f") / 255.0,
                float(f[i]),
                pair(m, i, dist),
                RADIUS,
                info["radius"],
                used,
                response=model if info["angular"] else None,
                details=(name == "goat"),
                extended=extended,
            )
            if key(name, 16, j).exists():
                a, b, w, h = rect(name, j)
                with np.load(key(name, 16, j)) as old:
                    np.testing.assert_array_equal(images["single"][b : b + h, a : a + w], old["single"])
                checked += 1
            if name == "goat" and not (path / f"{j:02}.npz").exists():
                # The crop is only an export. Inference uses the full frame with no ROI.
                cut = np.s_[114:396, 534:990]
                atb = cv2.imread(str(folder / f"atb/{j:05d}.png"))
                extra["ATB"] = cv2.resize(atb, (1280, 720), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
                with (path / f"{j:02}.npz").open("xb") as fp:
                    np.savez_compressed(fp, **{k: v[cut] for k, v in {**images, **extra}.items()})
            elif j in (12, 13, 27, 34) and not (path / f"{j:02}.npz").exists():
                with (path / f"{j:02}.npz").open("xb") as fp:
                    np.savez_compressed(
                        fp, raw=src[:, :, ::-1], single=images["single"], narrow=images["narrow"]
                    )
            raw = src[:, :, ::-1].copy()
            ann, _ = check_annotation(name, j)
            lum = luma(raw)
            flow = correspondence(last, lum) if last is not None else None
            metrics, prev = full_measure(raw, distance(ann), images, prev, flow)
            rows.append(metrics)
            last = lum
            change = abs(images["narrow"].astype("f") - images["single"]).max(-1)
            counts.append(
                [int((change > 0).sum()), int((change > 10).sum()), float(change.mean()), int(change.max())]
            )
            if j % 10 == 0 or j == len(m):
                print(name, j, round(time.monotonic() - t0, 1), flush=True)
        if checked != info["frames"]:
            raise ValueError(name)
        dump(
            path / "review.json",
            {
                "frames": len(m),
                "matched": checked,
                "used": used,
                "summary": average(rows),
                "rows": rows,
                "delta": counts,
            },
        )


@torch.inference_mode()
def synthetic(dest, extended=False):
    from route3_ff_motion.camera_report import CODES
    from route3_ff_motion.input_aperture_budget import fields
    from route3_ff_motion.input_aperture_fast import SAVE as SINGLE
    from route3_ff_motion.occlusion_clips import files
    from route3_ff_motion.rack_probe import measure, resize, stats, zones

    from src.ff_alpha import distance
    from src.ff_disparity import background_gain

    net = simulator(("adaptive", "low"))
    t0 = time.monotonic()
    for code in CODES:
        if (dest / (code + ".json")).exists():
            continue
        folder, q, f, m = source(code)
        used = read(SINGLE.parent / f"augmented/{code}.json")["estimates"]["aug"]["used"]
        radius = background_gain(q, f, m, RADIUS, 8)["native_px"]
        prev = None
        rows = []
        for i, mask, z, adj in fields(q, m):
            src = read_input(folder, i)
            arms, _ = forward(
                net, src, mask, z, float(f[i]), adj, RADIUS * 0.8, radius * 0.8, used, extended=extended
            )
            with np.load(files(code)[0] / f"frames/{i:03}.npz") as x:
                gt = resize(x["ref"])
                masks = zones(x["subject"].astype("f"))
                masks["boundary4"] = resize(
                    (abs(distance(x["subject"].astype("f") > 0.5)) <= 4).astype("f")
                )
            result, prev = measure(arms, gt, masks, prev)
            rows.append(result)
        metrics = stats(rows, list(arms))
        arch = read(SINGLE / f"{code}.json")["metrics"]["full"]["single"]
        np.testing.assert_allclose(metrics["full"]["single"], arch, atol=1.0e-5, rtol=0)
        dump(
            dest / (code + ".json"),
            {
                "keys": list(arms),
                "metrics": metrics,
                "frames": len(rows),
                "totals": {k: np.sum([r[k] for r in rows], 0).tolist() for k in rows[0]},
            },
        )
        print(code, round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("real", "synthetic"))
    p.add_argument("--extended", action="store_true")
    p.add_argument("--travel", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    variant = "travel" if args.travel else args.extended
    dest = OUT / ("travel" if args.travel else ("extended" if args.extended else "exterior"))
    if args.action == "real":
        real(dest, variant)
    else:
        synthetic(dest / "clips", variant)
