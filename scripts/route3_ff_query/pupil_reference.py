"""Read-only Cycles sub-aperture probes on B's *training* partition.

Run inside Blender. Use the dataset renderer, seed convention, sensor and
per-ray clip; collect the individual frames rather than only their average.
No renderer label is consumed by the learned reconstruction.
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from route3_v2data_B_render import configure, render_image, srgb


def view_offsets():
    ids = np.arange(8, dtype=np.float64)
    radius = np.sqrt((ids + 0.5) / 8)
    theta = ids * np.pi * (3 - np.sqrt(5))
    p = np.stack([radius * np.cos(theta), radius * np.sin(theta)], 1)
    return np.concatenate([p, -p])


def save(path, data):
    with path.open("xb") as f:
        np.save(f, data, allow_pickle=False)


def trial(root, dest, spp):
    if root.parent.name != "training" or not root.name.startswith("training-"):
        raise ValueError("Only B training assets are allowed")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Select the allocated GPU before starting Cycles")
    if shutil.disk_usage(dest.parent).free < 62 * 2**30:
        raise RuntimeError("The project disk reserve would be exceeded")
    dest.mkdir(exist_ok=False)
    start = time.monotonic()
    data = json.loads((root / "scene-spec.json").read_text())
    audit = json.loads((root / "labels/radiance-audit.json").read_text())
    if data["partition"] != "training":
        raise ValueError(root.name)
    seed = audit["sampling_seed_base"] + 30
    near = data["near_anchor_m"]
    far = near * data["depth_ratio"]
    mid = 2 / (1 / near + 1 / far)
    offsets = view_offsets()
    with np.load(root / "labels/f030-pinhole.npz") as z:
        pose = z["camera_c2w"]
        camera_k = z["K"]
    np.testing.assert_allclose(
        camera_k, [[512 * 50 / 36, 0, 256], [0, 512 * 50 / 36, 256], [0, 0, 1]], atol=0.0001
    )
    for i in range(2):
        with np.load(root / f"labels/f030-focus{i}-K16.npz") as z:
            np.testing.assert_allclose(z["aperture_xy"], offsets * 0.025 / 1.4, atol=1e-7)
    bpy.ops.wm.open_mainfile(filepath=str(root / "scene.blend"), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    configure(scene, False)
    camera = scene.camera
    scene.frame_set(30)
    control = camera.matrix_world.copy()
    np.testing.assert_allclose(np.asarray(control) @ np.diag([1, -1, -1, 1]), pose, atol=2e-5)
    np.testing.assert_allclose(
        [camera.data.lens, camera.data.sensor_width, camera.data.shift_x, camera.data.shift_y],
        [50.0, 36.0, 0.0, 0.0],
        atol=1e-5,
    )
    if camera.data.dof.use_dof or (scene.render.resolution_x, scene.render.resolution_y) != (512, 512):
        raise ValueError("Unexpected sensor or native DoF enabled")
    filename = dest / "subview.exr"

    def frame(seed_value, samples):
        if filename.exists():
            raise FileExistsError(filename)
        result = render_image(scene, filename, seed_value, samples, transparent=False)
        return np.clip(result[..., :3], 0.0, 1.0).astype("f2")

    center = frame(seed, audit["pinhole_samples"])
    with np.load(root / "observations/f030.npz") as z:
        original = z["rgb_linear"].astype("f")
    delta = abs(srgb(center.astype("f")) - srgb(original))
    mae = float(np.mean(delta))
    if mae > 0.002 or np.quantile(delta, 0.99) > 0.01:
        raise ValueError(("Replayed centre differs; inspect cameras and assets", mae))
    lens = camera.copy()
    lens.data = camera.data.copy()
    lens.animation_data_clear()
    lens.data.animation_data_clear()
    scene.collection.objects.link(lens)
    scene.camera = lens
    rows = []
    lenses = [("near", near, 1.4), ("far", far, 1.4)]
    lenses.append(("middle", mid, 1.0))
    for tag, focus, stop in lenses:
        images = []
        for j, xy in enumerate(offsets):
            ax, ay = (xy * 0.025 / stop).tolist()
            lens.matrix_world = control @ Matrix.Translation((ax, -ay, 0))
            lens.data.shift_x = -ax / (0.036 * focus / 0.05)
            lens.data.shift_y = ay / (0.036 * focus / 0.05)
            sample = frame(seed + 512 + j, spp)
            images.append(sample)
            if j == 5:
                repeat = frame(seed + 4096 + j, spp)
                err = srgb(repeat.astype("f")) - srgb(sample.astype("f"))
                noise = {
                    "index": j,
                    "mse": float((err**2).mean()),
                    "p99": float(np.quantile(abs(err), 0.99)),
                }
                save(dest / (tag + "-repeat.npy"), repeat)
        save(dest / (tag + ".npy"), np.stack(images))
        row = {"focus_m": focus, "stop": stop, "setting": tag}
        row["repeat"] = noise
        rows.append(row)
        print("PUPIL", root.name, tag, round(time.monotonic() - start, 3), flush=True)
    item = {
        "name": root.name,
        "category": data["category"],
        "frame": 30,
        "spp": spp,
        "seed": seed,
        "width": 512,
        "height": 512,
        "pupil": offsets.tolist(),
        "center_mae": mae,
        "center_max": float(delta.max()),
        "center_p99": float(np.quantile(delta, 0.99)),
        "seconds": time.monotonic() - start,
        "methods": rows,
        "version": bpy.app.version_string,
    }
    with (dest / "ready.json").open("x") as f:
        json.dump(item, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--samples", type=int, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    trial(args.source.resolve(), args.dest.resolve(), args.samples)
