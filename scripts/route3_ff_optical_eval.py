"""Pair v3 and focus-independent surface corrections with identical optical gates."""

import argparse
from time import monotonic

import numpy as np
import torch
from route3_ff_data import FF, cpu, save_json, setup
from route3_ff_evaluate import camera_layers, encode_unit
from route3_ff_model import load_frozen, load_layers
from route3_ff_optical_cache import MODEL, OUT
from route3_v2data_h2_inputs import hg, jobs, source, tag
from route3_v2data_h2_optics import compare, depth_truth, h, optical_data

from src.ff_radiance import (
    apply_gate,
    center_policy,
    load_center,
    load_gate,
    use_center,
)
from src.ff_splat import integrate
from src.ff_surface import load_surface


def outputs(frame, prob, focus, stop, gates, samples=64, visibility=False):
    rendered = integrate(frame, focus, stop, samples, diagnostics=True, focus_visibility=visibility)
    images = {k: rendered[k] for k in ("plate", "layers")}
    fields = {"transmission": rendered["weight"]}
    for label, net in gates.items():
        render = use_center if label in ("local", "global", "sharp", "conditional") else apply_gate
        images[label], fields[label] = render(net, frame, rendered, prob, focus, stop)
    if visibility:
        for key, where in (("center", "center_support"), ("common", "common_support")):
            for variant, alpha in [
                (key, rendered[where]),
                ("learned_" + key, rendered[where] * fields["global"]),
            ]:
                fields[variant] = alpha
                images[variant] = torch.lerp(rendered["layers"], frame.rgb, alpha[..., None])
    if "conditional" in gates:
        # Model confidence is a probability. Compare direct blending and
        # conservative mixing with only the probability above equal odds.
        images["confident"], fields["confident"] = center_policy(
            frame, rendered, fields["conditional"], "confident"
        )
    if "global" in gates and samples > 1:
        images["pin"] = frame.rgb
    return images, fields, rendered["visible"]


def signed_defocus(k, z, true_z, valid, focus, c, area):
    use = area & valid
    factor = float(k[0, 0]) * 0.025 / c["fstop"]
    ref = factor * (1.0 / true_z[use] - 1.0 / c["focus_m"])
    est = factor * (1.0 / z[use] - 1.0 / focus)
    strong = np.abs(ref) > 1.0
    # Final prediction only. Empty groups retain missing values.
    return {
        "n": int(use.sum()),
        "n_blurred": int(strong.sum()),
        "signed": float(np.median(est - ref)) if len(ref) else None,
        "abs50_90": np.quantile(np.abs(est - ref), [0.5, 0.9]).tolist() if len(ref) else [],
        "flipped": float(np.mean(est[strong] * ref[strong] < 0)) if strong.any() else None,
        "too_sharp": float(np.mean(np.abs(est[strong]) <= 1)) if strong.any() else None,
    }


def summarize_usage(masks, weights):
    w = cpu(weights["transmission"])
    result = {}
    for k, mask in masks.items():
        trans = w[mask]
        result[k] = {"weight": float(trans.mean())}
        for key, g in weights.items():
            if key == "transmission":
                continue
            q = cpu(g)[mask]
            result[k][key] = {
                "mean": float(q.mean()),
                "over_99": float((q > 0.99).mean()),
                "weighted": float((q * trans).sum() / max(1.0e-12, trans.sum())),
            }
    return result


@torch.inference_mode()
def evaluate(geometry, center=False, visibility=False, sharp=False):
    center = center or visibility
    setup(8)
    a, t = load_frozen()
    layers = load_layers(MODEL)
    correction = load_surface(OUT / geometry / "weights.pt") if geometry != "v3" else None
    gates = {"direct": load_gate(OUT / "direct/weights.pt")}
    if sharp:
        gates = {key: load_center(OUT / "sharp" / (key + ".pt")) for key in ("sharp", "conditional")}
    elif visibility:
        gates = {"global": load_center(OUT / "center/global.pt")}
    elif center:
        gates = {m: load_center(OUT / "center" / (m + ".pt")) for m in ("local", "global")}
    elif geometry == "v3":
        gates["gate"] = load_gate(OUT / "gate/weights.pt")
    t0 = monotonic()
    for idx, job in enumerate(jobs()):
        _, name, f, unit, *_ = job
        folder = (
            OUT
            / (
                "sharp-eval"
                if sharp
                else "visibility-eval"
                if visibility
                else "center-eval"
                if center
                else "evaluation"
            )
            / geometry
            / name
            / f"f{f:03d}"
        )
        marker = folder / "report.json"
        if marker.is_file():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        x, features = encode_unit(unit, f, a, t)
        raw = layers(features)
        pred = raw if correction is None else correction.refine(features, raw)
        data = hg.array(source(name, f, "E1"))
        cloud = camera_layers(pred, x, data["tear"])
        prob = pred["prob"][0]
        z = cpu(cloud.front_depth)
        archive = h.read(FF / "evaluation-v3" / name / f"f{f:03d}" / "report.json")
        closed, aux, visible = outputs(cloud, prob, 1.0, float("inf"), gates, 1, visibility=visibility)
        assert not torch.count_nonzero(aux["transmission"])
        assert all(torch.equal(v, closed["plate"]) for v in closed.values())
        if center or sharp:
            assert all(torch.count_nonzero(aux[k]) == 0 for k in gates)
        reference = h.display(cpu(cloud.rgb))
        full = np.ones(z.shape, bool)
        zero = {
            k: h.region_sse(h.display(cpu(v)), reference, full)["psnr"]
            for k, v in [("visible", visible), ("complete", closed["layers"])]
        }
        assert zero["visible"] >= 50 and zero["complete"] >= 60
        true_z, _, valid = depth_truth(unit, f)
        rows = []
        checks = []
        np.savez(folder / "geometry.npz", front=z, rear=cpu(cloud.back_depth), prob=cpu(prob))
        for c, subject, truth, masks in optical_data(job, data["K"]):
            focus = h.p2_focus(z, subject)
            key = c["id"]
            imgs, weights, _ = outputs(cloud, prob, focus, c["fstop"], gates, visibility=visibility)
            # Use one whole RGB endpoint at each pixel for the GT-only diagnostic.
            srgb = {k: h.display(cpu(v)) for k, v in imgs.items()}
            choose = ((srgb["layers"] - truth) ** 2).sum(-1) <= ((srgb["plate"] - truth) ** 2).sum(-1)
            srgb["oracle"] = np.where(choose[..., None], srgb["layers"], srgb["plate"])
            if center:
                use_pin = ((srgb["pin"] - truth) ** 2).sum(-1) < ((srgb["layers"] - truth) ** 2).sum(-1)
                srgb["pin_oracle"] = np.where(use_pin[..., None], srgb["pin"], srgb["layers"])
            factor = float(data["K"][0, 0]) * 0.025 / c["fstop"]
            blurred = valid & (factor * np.abs(1.0 / true_z - 1.0 / c["focus_m"]) > 2)
            for arm, im in srgb.items():
                values = hg.half_report(im, truth, masks)
                if geometry == "v3" and arm in ("layers", "plate"):
                    old = next(r for r in archive["scores"] if r["key"] == key and r["variant"] == arm)
                    checks.append(compare(values, old["scores"], key))
                rows.append(
                    {
                        "key": key,
                        "variant": arm,
                        "stop": c["fstop"],
                        "plane": c["focus_index"],
                        "focus": focus,
                        "scores": values,
                        "blurred": h.region_sse(im, truth, blurred),
                    }
                )
            analysis = {
                "weight": summarize_usage(masks, weights),
                "coc": {k: signed_defocus(data["K"], z, true_z, valid, focus, c, m) for k, m in masks.items()},
            }
            save_json(folder / (key + ".json"), analysis)
            if f == 30 and c["fstop"] == 1.4:
                np.savez(
                    folder / (key + ".npz"),
                    **srgb,
                    truth=truth,
                    T=cpu(weights["transmission"]),
                    **{
                        "alpha_" + k: cpu(v)
                        for k, v in weights.items()
                        if k
                        in (
                            "local",
                            "global",
                            "direct",
                            "common",
                            "learned_common",
                            "sharp",
                            "conditional",
                            "confident",
                        )
                    },
                )
        save_json(
            marker,
            {
                "geometry": geometry,
                "name": name,
                "frame": f,
                "scores": rows,
                "zero": zero,
                "max_archive_db": max(checks, default=None),
            },
        )
        del cloud
        print(idx, tag(name), f, round(monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("geometry", choices=["v3", "focus", "paired"])
    parser.add_argument("--center", action="store_true")
    parser.add_argument("--visibility", action="store_true")
    parser.add_argument("--sharp", action="store_true")
    args = parser.parse_args()
    if sum([args.center, args.visibility, args.sharp]) > 1:
        parser.error("One optical family per output")
    evaluate(args.geometry, args.center, args.visibility, args.sharp)
