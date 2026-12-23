"""Blender entry to collect antipodal RGB pairs for B *training* units.

No scene file is saved. Nodes, random seeds, crop and sign convention
follow the previous internal validation measurement in pupil_reference.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pupil_reference import configure, render_image, srgb, view_offsets


def write_capture(scene_path, dest, spp, indices, check):
    start = time.monotonic()
    assert scene_path.parent.name == "training" and scene_path.name.startswith("training-")
    assert json.loads((scene_path / "scene-spec.json").read_text())["partition"] == "training"
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdecimal():
        raise RuntimeError("Use exactly one explicitly selected GPU")
    if shutil.disk_usage(dest.parent).free < 62 * 2**30:
        raise RuntimeError("Check disk allocation")
    if len(set(indices)) != len(indices) or not all(0 <= j < 16 for j in indices):
        raise ValueError("Invalid pupil IDs")
    dest.mkdir(exist_ok=False)
    audit = json.loads((scene_path / "labels/radiance-audit.json").read_text())
    seed = audit["sampling_seed_base"] + 30
    spec = json.loads((scene_path / "scene-spec.json").read_text())
    near = spec["near_anchor_m"]
    far = near * spec["depth_ratio"]
    offsets = view_offsets()
    coords = scene_path / "labels"
    for i in range(2):
        with np.load(coords / f"f030-focus{i}-K16.npz") as z:
            np.testing.assert_allclose(z["aperture_xy"], offsets * 0.025 / 1.4, atol=1.0e-7)
            eye = z["camera_c2w"]
            np.testing.assert_allclose(
                z["K"], [[512 * 50 / 36, 0, 256], [0, 512 * 50 / 36, 256], [0, 0, 1]], atol=1.0e-4
            )
    bpy.ops.wm.open_mainfile(filepath=str(scene_path / "scene.blend"), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    configure(scene, False)
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
    scene.frame_set(30)
    camera = scene.camera
    base = camera.matrix_world.copy()
    np.testing.assert_allclose(np.asarray(base) @ np.diag([1, -1, -1, 1]), eye, atol=2.0e-5)
    np.testing.assert_allclose(
        [camera.data.lens, camera.data.sensor_width, camera.data.shift_x, camera.data.shift_y],
        [50, 36, 0, 0],
        atol=1.0e-5,
    )
    if camera.data.dof.use_dof or (scene.render.resolution_x, scene.render.resolution_y) != (512, 512):
        raise ValueError("Unexpected original optics")

    def frame(s, n):
        f = dest / "single.exr"
        if f.exists():
            raise FileExistsError(f)
        return np.clip(render_image(scene, f, s, n, transparent=False)[..., :3], 0.0, 1.0)

    center = frame(seed, audit["pinhole_samples"])
    with np.load(scene_path / "observations/f030.npz") as z:
        input_rgb = z["rgb_linear"].astype("f")
    err = abs(srgb(center) - srgb(input_rgb))
    mae = float(err.mean())
    p99 = float(np.quantile(err, 0.99))
    if mae > 0.002 or p99 > 0.01:
        raise ValueError(("Mismatched center", scene_path.name, mae, p99))
    seconds = time.monotonic() - start
    print("match", scene_path.name, mae, p99, seconds, flush=True)
    lens = camera.copy()
    lens.data = camera.data.copy()
    lens.animation_data_clear()
    lens.data.animation_data_clear()
    scene.collection.objects.link(lens)
    scene.camera = lens
    results = []
    noise = []
    for pos, distance in enumerate((near, far)):
        shots = []
        for j in indices:
            ax, ay = offsets[j] * 0.025 / 1.4
            lens.matrix_world = base @ Matrix.Translation((ax, -ay, 0))
            lens.data.shift_x = -ax / (0.036 * distance / 0.05)
            lens.data.shift_y = ay / (0.036 * distance / 0.05)
            x = frame(seed + 512 + j, spp)
            if check and j == indices[0]:
                repeat = frame(seed + 4096 + j, spp)
                extra = frame(seed + 8192 + j, 128)
                noise.append(
                    {
                        "rays": j,
                        "repeat_mse": float(np.mean((srgb(x) - srgb(repeat)) ** 2)),
                        "vs128_mse": float(np.mean((srgb(x) - srgb(extra)) ** 2)),
                    }
                )
            shots.append(np.rint(255 * srgb(x)).clip(0, 255).astype("uint8"))
        results.append(np.stack(shots))
    with (dest / "rgb.npy").open("xb") as f:
        np.save(f, np.stack(results), allow_pickle=False)
    doc = dict(
        name=scene_path.name,
        version=bpy.app.version_string,
        indices=indices,
        focus_m=[near, far],
        seed=seed,
        aperture=1.4,
        frame=30,
        spp=spp,
        center_mae=mae,
        center_p99=p99,
        noise=noise,
        initialization_s=seconds,
        total_s=time.monotonic() - start,
    )
    with (dest / "ready.json").open("x") as f:
        json.dump(doc, f, indent=1, allow_nan=False)
    print("captured", scene_path.name, doc["total_s"], noise, flush=True)


def subset(j):
    # Stratify the radius and rotate the two strata across training units.
    # Four antipodal pairs out of eight, one from each radial quartile.
    seq = np.random.default_rng(122323 + j)
    rays = [2 * a + int(seq.integers(2)) for a in range(4)]
    return rays + [k + 8 for k in rays]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("data", "out", "split"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--ids", nargs="+", type=int, required=True)
    cli.add_argument("--samples", type=int, default=32)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    split = json.loads(args.split.read_text())
    train = split["train"]
    if len(train) != 265 or len(set(train)) != 265 or set(train) & set(split["validation"]):
        raise RuntimeError("Require the B optical training split")
    args.out.mkdir(parents=True, exist_ok=True)
    for idx in args.ids:
        if not 0 <= idx < len(train):
            raise ValueError("Invalid training index")
        name = train[idx]
        assert Path(name).name == name
        dst = args.out / name
        if (dst / "ready.json").is_file():
            prev = json.loads((dst / "ready.json").read_text())
            if prev["spp"] != args.samples or prev["indices"] != subset(idx):
                raise ValueError("Previous capture settings")
            continue
        write_capture(args.data / "units/training" / name, dst, args.samples, subset(idx), args.check)
