"""Read-only Cycles optical ground-truth renderer for the sealed v2 3D test set.

Reads scene.blend and scene-spec.json strictly read-only from the sealed test root
and writes f030-focus{0,1}-N1.4-{optics,hdr}.npz and optical-audit.json into a
derived output directory, matching scripts/route3_v2data_B_render.py bit-for-bit:
  - 64 symmetric golden-angle equal-weight disk subviews
  - 1024 Cycles OptiX samples per subview (BOX 1.0 filter, scene-linear RGB)
  - LDR clipping at 1.0 before averaging + scene-linear HDR average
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

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from route3_ovg_subpixel import save_json, save_npz

SIZE = 512
LDR_LIMIT = 1.0
SUBVIEWS = 64


def enable_optix():
    pref = bpy.context.preferences.addons["cycles"].preferences
    pref.compute_device_type = "OPTIX"
    pref.get_devices()
    for device in pref.devices:
        device.use = device.type == "OPTIX"
    if sum(d.use for d in pref.devices) != 1:
        raise RuntimeError(f"Expected 1 dedicated OptiX device, got {[(d.name, d.type, d.use) for d in pref.devices]}")


def configure(scene):
    scene.cycles.device = "GPU"
    enable_optix()
    scene.render.use_compositing = False
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.exr_codec = "ZIP"
    scene.cycles.use_persistent_data = True
    scene.render.film_transparent = False


def render_image(scene, filename, seed, spp):
    scene.render.film_transparent = False
    scene.cycles.seed = seed
    scene.cycles.samples = spp
    scene.render.filepath = str(filename)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(filename), check_existing=False)
    try:
        pixels = np.empty(SIZE * SIZE * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        rgb = pixels.reshape(SIZE, SIZE, 4)[::-1].copy()
        if not np.all(np.isfinite(rgb)):
            raise ValueError("Cycles returned non-finite RGB")
        return rgb
    finally:
        bpy.data.images.remove(image)
        if filename.exists():
            filename.unlink()


def integration_offsets(fstop):
    i = np.arange(SUBVIEWS // 2)
    radius = np.sqrt((i + 0.5) / len(i))
    theta = i * np.pi * (3 - np.sqrt(5))
    positive = np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=-1)
    return np.concatenate([positive, -positive]) * 0.05 / (2 * fstop)


def render_one_case(scene, camera, base_transform, out_dir, case_id, focus, fstop, seed, spp):
    target = out_dir / f"{case_id}-optics.npz"
    hdr_path = out_dir / f"{case_id}-hdr.npz"
    offsets = integration_offsets(fstop)
    meta = dict(id=case_id, focus_m=float(focus), fstop=float(fstop), subviews=SUBVIEWS)
    if target.is_file() and hdr_path.is_file():
        with np.load(target) as saved, np.load(hdr_path) as raw:
            if np.array_equal(saved["aperture_xy"], offsets) and all(
                f["rgb_linear"].shape == (SIZE, SIZE, 3) and np.isfinite(f["rgb_linear"]).all()
                for f in (saved, raw)
            ):
                return meta, True
        raise ValueError(f"Corrupt or mismatched optical cache: {target}")
    hdr = np.zeros((SIZE, SIZE, 3), np.float64)
    ldr = np.zeros_like(hdr)
    workfile = out_dir / f"tmp-{case_id}-{os.getpid()}.exr"
    for idx, (ax, ay) in enumerate(offsets):
        camera.matrix_world = base_transform @ Matrix.Translation((ax, -ay, 0))
        camera.data.shift_x = -ax / (0.036 * focus / 0.05)
        camera.data.shift_y = ay / (0.036 * focus / 0.05)
        rgba = render_image(scene, workfile, seed + idx, spp)
        rgb = rgba[..., :3]
        hdr += rgb
        ldr += np.clip(rgb, 0.0, LDR_LIMIT)
    camera.matrix_world = base_transform
    camera.data.shift_x = camera.data.shift_y = 0.0
    save_npz(target, rgb_linear=(ldr / SUBVIEWS).astype(np.float16), aperture_xy=offsets)
    hdr = hdr / SUBVIEWS
    if abs(hdr).max() > np.finfo(np.float16).max:
        raise ValueError("HDR overflows float16")
    save_npz(hdr_path, rgb_linear=hdr.astype(np.float16))
    return meta, False


def render_unit(unit_dir: Path, out_dir: Path, fstops, frame=30, seed=20261120, spp=1024):
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = out_dir / "optical-audit.json"
    source = json.loads((unit_dir / "scene-spec.json").read_text())
    near = float(source["near_anchor_m"])
    focuses = (near, near * float(source["depth_ratio"]))
    needed = [f"f{frame:03d}-focus{idx}-N{fstop:g}" for idx in range(2) for fstop in fstops]
    if audit_path.is_file() and all((out_dir / f"{c}-optics.npz").is_file() for c in needed):
        print(f"[SKIP] {unit_dir.name} already rendered", flush=True)
        return
    if shutil.disk_usage(out_dir).free < 20 * 2**30:
        raise RuntimeError("Low disk space (<20 GiB free)")
    t0 = time.monotonic()
    bpy.ops.wm.open_mainfile(filepath=str(unit_dir / "scene.blend"))
    scene = bpy.context.scene
    camera = scene.camera
    configure(scene)
    lens = camera.copy()
    lens.data = camera.data.copy()
    lens.animation_data_clear()
    lens.data.animation_data_clear()
    scene.collection.objects.link(lens)
    scene.camera = lens
    rows = []
    try:
        scene.frame_set(frame)
        pose = camera.matrix_world.copy()
        for idx, focus in enumerate(focuses):
            for fstop in fstops:
                case_id = f"f{frame:03d}-focus{idx}-N{fstop:g}"
                t_case = time.monotonic()
                meta, cached = render_one_case(scene, lens, pose, out_dir, case_id, focus, fstop, seed + frame, spp)
                meta["seconds"] = round(time.monotonic() - t_case, 2)
                meta["cached"] = cached
                rows.append(meta)
                tag = "(cached)" if cached else f"{meta['seconds']:.1f}s"
                print(f"  {unit_dir.name} {case_id} {tag}", flush=True)
    finally:
        scene.camera = camera
        bpy.data.objects.remove(lens, do_unlink=True)
    save_json(
        audit_path,
        dict(
            scene_id=unit_dir.name,
            partition=source["partition"],
            category=source["category"],
            frame=frame,
            optical=rows,
            exposure_ev=0,
            color_space="scene-linear RGB",
            subviews=SUBVIEWS,
            cycles_samples_per_subview=spp,
            seed=seed,
            total_seconds=round(time.monotonic() - t0, 2),
        ),
    )
    print(f"[DONE] {unit_dir.name} in {time.monotonic() - t0:.1f}s", flush=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sealed-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=30)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--fstops", type=float, nargs="+", default=[1.4])
    p.add_argument("--spp", type=int, default=1024)
    args = p.parse_args(argv)
    units = sorted(
        [
            d
            for part in ("test_unseen_assets", "test_unseen_occlusions")
            for d in (args.sealed_root / "units" / part).iterdir()
            if d.is_dir()
        ]
    )
    if len(units) != 30:
        raise RuntimeError(f"Expected 30 sealed units, found {len(units)}")
    selected = units[args.start : args.stop : args.step]
    print(f"Rendering {len(selected)}/{len(units)} sealed units (fstops={args.fstops}, spp={args.spp})", flush=True)
    for unit in selected:
        render_unit(unit, args.out_root / unit.name, args.fstops, spp=args.spp)


if __name__ == "__main__":
    main()
