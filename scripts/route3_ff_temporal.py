"""RGB-window inference and same-surface temporal evaluation on the three fixed clips."""

import argparse
from collections import defaultdict
from time import monotonic

import cv2
import numpy as np
import torch
from route3_ff_data import FF, cpu, save_json
from route3_ff_video import estimate, from_cache
from route3_v2data_A_video import FRAMES, PREVIOUS, array, display
from route3_v2data_A_video import OUT as FILM
from route3_v2data_A_video_F2 import plan
from route3_v2data_A_video_report import quantiles
from route3_v2data_B_inputs import cameras, formal_unit, observed_rgb, to_srgb8
from route3_v2data_stage1_evaluate import p2_focus

from src.c1_bokehme import region_sse
from src.ff_splat import build_frame, integrate

DEST = FF / "sequences"
MODES = ("P", "tracking", "fixed")


def prepare():
    for name in plan()["scenes"]:
        key = name.split("-")[1]
        unit = formal_unit(name)
        folder = FF / "sequence-rgb" / key
        folder.mkdir(parents=True, exist_ok=True)
        for f in FRAMES:
            p = folder / f"f{f:03d}.png"
            rgb = to_srgb8(observed_rgb(unit, f))
            if not p.exists():
                assert cv2.imwrite(str(p), rgb[:, :, ::-1])
            else:
                np.testing.assert_array_equal(cv2.imread(str(p))[:, :, ::-1], rgb)


@torch.inference_mode()
def evaluate(version, relative=False):
    started = monotonic()
    for name, spec in plan()["scenes"].items():
        folder = FF / ("movie-" + name.split("-")[1])
        k, _ = cameras(formal_unit(name))
        assert np.allclose(k, [[k[0, 0], 0, 256], [0, k[0, 0], 256], [0, 0, 1]])
        if version == "v1" and (folder / "gaussians").exists():
            video = from_cache(folder, len(FRAMES))
        else:
            video = estimate(
                folder,
                FF / ("layers-" + version) / ("step-7200.pt" if version == "v4" else "step-2400.pt"),
                fx=float(k[0, 0]),
                save=False,
            )
        dest = DEST / name
        dest.mkdir(parents=True, exist_ok=True)
        for i, rgb, field in video:
            f = FRAMES[i]
            marker = dest / f"f{f:03d}.json"
            if marker.exists():
                continue
            sub = array(PREVIOUS / "truth" / name / f"f{f:03d}.npz")["subject"][1]
            focus = dict(**spec["trajectory"][str(f)], P=p2_focus(field["z"], sub))
            tensors = [
                torch.as_tensor(v, device="cuda")
                for v in (rgb, field["K"], field["z"], field["z2"], field["rear"])
            ]
            cloud = build_frame(*tensors, field["tears"])
            cache = {}
            images = {}
            fractions = {}
            for mode in MODES:
                z = focus[mode]
                if z not in cache:
                    result = integrate(
                        cloud,
                        z,
                        1.4,
                        64,
                        diagnostics=True,
                        gate_focus=(version != "v1" and not relative),
                        relative=relative,
                    )
                    outputs = ("relative",) if relative else ("plate", "layers", "gated")
                    if relative:
                        fractions[str(z)] = float(result["rear_fraction"])
                    cache[z] = {k: display(cpu(result[k])) for k in outputs if k in result}
                for variant, image in cache[z].items():
                    images[mode + "-" + variant] = image
            np.savez(marker.with_suffix(".npz"), **images)
            save_json(marker, {"focus": focus, "fractions": fractions})
            del cloud
            print("clip", name, f, round(monotonic() - started, 2), flush=True)


def report(destination=None):
    destination = destination or DEST
    summary = {}
    all_v = defaultdict(list)
    counts = defaultdict(int)
    for name in plan()["scenes"]:
        dest = destination / name
        by_scene = summary[name] = {}
        errors = {}
        prior_masks = None
        for i, f in enumerate(FRAMES):
            old = array(FILM / "films" / name / f"f{f:03d}.npz")
            frames = array(dest / f"f{f:03d}.npz")
            masks = array(FILM / "supports" / name / f"f{f:03d}.npz")
            frames.update({"P-archive": old["b"], "tracking-archive": old["d"], "fixed-archive": old["e"]})
            previous = errors
            errors = {}
            for key, img in frames.items():
                mode = "fixed" if key.startswith("fixed") else "tracking"
                ref = old["GT_" + mode]
                errors[key] = img - ref
                area = region_sse(img, ref, masks[mode])
                method = by_scene.setdefault(key, {"far_sse": 0.0, "pixels": 0})
                method["far_sse"] += area["sse"]
                method["pixels"] += area["pixels"]
            if i:
                pair = array(PREVIOUS / "truth" / name / f"pair-{FRAMES[i - 1]:03d}-{f:03d}.npz")
                s, t, w = pair["source"], pair["target"], pair["weights"]
                for key, e in errors.items():
                    aligned = (e.reshape(-1, 3)[t] * w[..., None]).sum(1)
                    change = np.abs(aligned - previous[key].reshape(-1, 3)[s]).mean(-1)
                    for zone in ["full", "rod_edge", "far"]:
                        label = ("fixed" if key.startswith("fixed") else "tracking") if zone == "far" else zone
                        domain = prior_masks[label].ravel()
                        assert np.isfinite(change).all()
                        for group in (name, "all"):
                            all_v[group, key, zone].append(change[domain[s]])
                            counts[group, key, zone] += int(domain.sum())
            prior_masks = masks
        for key, method in by_scene.items():
            method["far_db"] = float(-10 * np.log10(method["far_sse"] / (3 * method["pixels"])))
    summary["all"] = {key: {} for key in by_scene}
    for (name, key, zone), parts in all_v.items():
        summary[name][key][zone] = quantiles(np.concatenate(parts), counts[name, key, zone])
    for key, r in summary["all"].items():
        vals = [summary[s][key] for s in plan()["scenes"]]
        r["far_db"] = float(
            -10 * np.log10(sum(v["far_sse"] for v in vals) / (3 * sum(v["pixels"] for v in vals)))
        )
    save_json(destination / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("prepare", "evaluate", "report"))
    p.add_argument("--version", choices=("v1", "v3", "v4"), default="v1")
    p.add_argument("--relative", action="store_true")
    a = p.parse_args()
    if a.version != "v1":
        DEST = FF / ("sequences-" + a.version)
    if a.relative:
        DEST = FF / ("sequences-relative-" + a.version)
    if a.mode == "prepare":
        prepare()
    else:
        if a.mode == "evaluate":
            evaluate(a.version, a.relative)
        report()
