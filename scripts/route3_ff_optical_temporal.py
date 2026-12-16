"""Reapply the commissioned 33-frame trajectories using the same RGB-only DA3 windows."""

import argparse
from time import monotonic

import numpy as np
import torch
from route3_ff_optical_cache import FF, MODEL, OUT
from route3_ff_optical_eval import outputs
from route3_ff_temporal import (
    FRAMES,
    MODES,
    PREVIOUS,
    array,
    cameras,
    cpu,
    display,
    estimate,
    formal_unit,
    p2_focus,
    plan,
    report,
    save_json,
)

from src.ff_radiance import load_center, load_gate
from src.ff_splat import build_frame


@torch.inference_mode()
def run(geometry, center=False, visibility=False, sharp=False):
    started = monotonic()
    result_dir = (
        OUT
        / (
            "sharp-sequences"
            if sharp
            else "visibility-sequences"
            if visibility
            else "center-sequences"
            if center
            else "sequences"
        )
        / geometry
    )
    gate = {"direct": load_gate(OUT / "direct/weights.pt")}
    if sharp:
        gate = {key: load_center(OUT / "sharp" / (key + ".pt")) for key in ("sharp", "conditional")}
    elif visibility:
        gate = {"global": load_center(OUT / "center/global.pt")}
    elif center:
        gate = {key: load_center(OUT / "center" / (key + ".pt")) for key in ("local", "global")}
    for name, spec in plan()["scenes"].items():
        folder = FF / ("movie-" + name.split("-")[1])
        k, _ = cameras(formal_unit(name))
        weights = OUT / geometry / "weights.pt" if geometry != "v3" else None
        video = estimate(folder, MODEL, fx=float(k[0, 0]), save=False, surface_weights=weights)
        dest = result_dir / name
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
            previous = (
                array(FF / "sequences-v3" / name / marker.with_suffix(".npz").name) if geometry == "v3" else {}
            )
            for mode in MODES:
                z = focus[mode]
                if z not in cache:
                    values, _, _ = outputs(
                        cloud, cloud.K.new_tensor(field["prob"]), z, 1.4, gate, visibility=visibility
                    )
                    cache[z] = {k: display(cpu(v)) for k, v in values.items() if k not in ("plate", "pin")}
                for variant, image in cache[z].items():
                    key = mode + "-" + variant
                    images[key] = image
                    if key in previous:
                        np.testing.assert_allclose(previous[key], image, atol=1.0e-6, rtol=1.0e-6)
            np.savez(marker.with_suffix(".npz"), **images)
            save_json(marker, {"focus": focus})
            del cloud
            print("clip", name, f, round(monotonic() - started, 2), flush=True)
    report(result_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("geometry", choices=["v3", "focus", "paired"])
    p.add_argument("--center", action="store_true")
    p.add_argument("--visibility", action="store_true")
    p.add_argument("--sharp", action="store_true")
    args = p.parse_args()
    if sum([args.center, args.visibility, args.sharp]) > 1:
        p.error("One optical family per output")
    run(args.geometry, args.center, args.visibility, args.sharp)
