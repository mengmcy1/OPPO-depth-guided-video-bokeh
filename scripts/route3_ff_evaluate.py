"""Frozen head versus A on native 512px observations. No F2 in the new renderer."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from route3_ff_data import (
    ABLATION,
    FF,
    TRAIN_FRAMES,
    cpu,
    frozen,
    head,
    observed_rgb,
    setup,
)
from route3_ff_model import encode, load_layers, window
from route3_ovg_data import neighbors
from route3_v2data_h2_inputs import hg, jobs, save_json, save_npz, source, tag
from route3_v2data_h2_optics import h, optical_data

from src.ff_splat import build_frame, integrate


def encode_unit(unit, frame, net, tear):
    i = TRAIN_FRAMES.index(frame)
    with np.load(ABLATION / "da3/B" / unit.name / "estimated.npz") as f:
        data = dict(f)
    assert np.array_equal(data["indices"], np.arange(len(TRAIN_FRAMES)))
    base = hg.array(source(unit.name, frame, "E1"))
    images = {j: observed_rgb(unit, TRAIN_FRAMES[j]) for j in [i, *neighbors(i, len(TRAIN_FRAMES))]}
    K = np.repeat(base["K"][None], len(TRAIN_FRAMES), axis=0)
    x = window(images, data, i, K)
    features, z, t = encode(net, tear, x)
    np.testing.assert_allclose(cpu(z[0]), base["depth"], rtol=1e-6, atol=2e-6)
    assert np.array_equal(cpu(t[0] > 0.5), base["tear"])
    return x, features


def camera_layers(pred, x, t):
    k = x["K"][0]
    rgb = x["rgb"][0].permute(1, 2, 0)
    front = pred["front"][0]
    back = pred["rear"][0]
    color = pred["color"][0].permute(1, 2, 0)
    return build_frame(rgb, k, front, back, color, t)


@torch.inference_mode()
def evaluate(args):
    setup(8)
    t0 = monotonic()
    if not args.replay:
        net, tear = frozen(), head().eval()
        model = load_layers(args.model)
    for _, job in enumerate(jobs()[: args.limit]):
        _, name, f, unit, *_ = job
        folder = FF / args.output / name / f"f{f:03d}"
        if (folder / "report.json").is_file():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        if args.replay:
            previous = FF / args.replay / name / f"f{f:03d}"
            prior = h.read(previous / "report.json")
            packed = hg.array(previous / "layers.npz")
            pred = {k: torch.as_tensor(v[None], device="cuda") for k, v in packed.items()}
            x = {
                "K": torch.as_tensor(hg.array(source(name, f, "E1"))["K"][None], device="cuda"),
                "rgb": torch.as_tensor(observed_rgb(unit, f), device="cuda")
                .permute(2, 0, 1)
                .contiguous()[None],
            }
        else:
            x, features = encode_unit(unit, f, net, tear)
            pred = model(features)
        t = hg.array(source(name, f, "E1"))["tear"]
        cloud = camera_layers(pred, x, t)
        depth = cpu(pred["front"][0])
        save_npz(folder / "layers.npz", **{k: cpu(pred[k][0]) for k in ("front", "rear", "color", "prob")})
        zero = integrate(cloud, 1.0, float("inf"), 1, diagnostics=True, gate_focus=True, relative=True)
        assert torch.equal(zero["relative"], zero["layers"])
        assert torch.equal(zero["layers"], zero["gated"])
        assert torch.equal(zero["layers"], zero["plate"]) and not torch.count_nonzero(zero["weight"])
        all_pixels = np.ones(depth.shape, bool)
        baseline = h.display(cpu(cloud.rgb))
        scores = {
            k: h.region_sse(h.display(cpu(zero[k])), baseline, all_pixels)["psnr"]
            for k in ("visible", "layers")
        }
        if args.f2:
            ray = cloud.K.new_zeros((1, 2))
            V, T = h.foreground_samples(cloud.front, cloud.K, 1.0, ray)
            fill = h.f2_for(unit, None, f, x, 1.0, ray, version="v2")
            scores = {
                "visible": scores["visible"],
                "F2": h.region_sse(h.to_display(V + T[..., None] * fill), baseline, all_pixels)["psnr"],
            }
        cases = []
        for c, subject, truth, masks in optical_data(job, cpu(cloud.K)):
            focus = h.p2_focus(depth, subject)
            if args.f2:
                rays = hg.offsets(cloud.K, c["fstop"])
                V, T = h.foreground_samples(cloud.front, cloud.K, focus, rays)
                fill = h.f2_for(unit, None, f, x, focus, rays, version="v2")
                im = h.to_display(V + T[..., None] * fill)
                cases.append(
                    {
                        "key": c["id"],
                        "plane": c["focus_index"],
                        "stop": c["fstop"],
                        "mode": "P",
                        "variant": "F2",
                        "focus": focus,
                        "scores": hg.half_report(im, truth, masks),
                    }
                )
                if c["fstop"] == 1.4:
                    np.save(folder / (c["id"] + "-F2.npy"), im)
                del V, T, fill
                continue
            data = integrate(
                cloud, focus, c["fstop"], diagnostics=True, gate_focus=args.gate, relative=args.relative
            )
            if args.replay:
                original = next(
                    row for row in prior["scores"] if row["key"] == c["id"] and row["variant"] == "layers"
                )
                from route3_v2data_h2_optics import compare

                compare(
                    hg.half_report(h.display(cpu(data["layers"])), truth, masks), original["scores"], c["id"]
                )
            outputs = ["plate", "layers"] if not args.replay else []
            if args.gate:
                outputs.append("gated")
            if args.relative:
                outputs.append("relative")
            for arm in outputs:
                im = h.display(cpu(data[arm]))
                cases.append(
                    {
                        "key": c["id"],
                        "plane": c["focus_index"],
                        "stop": c["fstop"],
                        "mode": "P",
                        "variant": arm,
                        "focus": focus,
                        "rear_fraction": float(data["rear_fraction"]) if args.relative else None,
                        "scores": hg.half_report(im, truth, masks),
                    }
                )
                if c["fstop"] == 1.4:
                    np.save(folder / (c["id"] + "-" + arm + ".npy"), im)
        save_json(folder / "report.json", {"name": name, "frame": f, "scores": cases, "zero": scores})
        del cloud
        print(tag(name), f, round(monotonic() - t0, 2), scores, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=FF / "layers-v1/step-2400.pt")
    p.add_argument("--output", default="evaluation")
    p.add_argument("--limit", type=int, default=45)
    p.add_argument("--replay")
    p.add_argument("--gate", action="store_true")
    p.add_argument("--relative", action="store_true")
    p.add_argument("--f2", action="store_true")
    a = p.parse_args()
    if a.replay and (sum((a.f2, a.gate, a.relative)) != 1 or a.replay == a.output):
        p.error("Set one of --gate, --relative or --f2 and a new --output for replay")
    evaluate(a)
