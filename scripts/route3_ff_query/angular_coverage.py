"""Measure the foreground fraction of the footprint of each actual camera sample.

Use only B's training partition. Training uses the previously selected physical
sub-aperture cameras. The internal evaluation split is stored separately and
uses all 16 cameras. No geometry is loaded by the trained model for inference.
"""

import argparse
import ctypes as ct
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .angular_targets import offsets, validate_capture


def read(p):
    return json.loads(p.read_text())


class Mesh:
    def __init__(self, file, lib):
        with np.load(file) as z:
            self.k = z["intrinsics"].astype("d")
            self.camera = z["camera_c2w_opencv"][29]
            self.layer = z["foreground_object_ids"]
            self.which = np.ascontiguousarray(np.isin(z["triangle_object_id"], self.layer), dtype="u1")
            vertices = []
            faces = []
            total = 0
            for mid, m in zip(z["object_ids"], z["object_world_matrices"][29], strict=True):
                tri = z[f"object_{mid}_faces"]
                points = z[f"object_{mid}_vertices"]
                pos = points @ m[:3, :3].T + m[:3, 3]
                vertices.append((pos - self.camera[:3, 3]) @ self.camera[:3, :3])
                faces.append(tri + total)
                total += len(points)
        self.v = np.ascontiguousarray(np.vstack(vertices), dtype="d")
        self.f = np.ascontiguousarray(np.vstack(faces), dtype="i4")
        if (
            self.v.shape != (total, 3)
            or self.f.shape != (len(self.which), 3)
            or self.which.ndim != 1
            or not np.isfinite(self.v).all()
        ):
            raise ValueError("Bad geometry")
        p = ct.c_void_p
        self.raster = ct.CDLL(str(lib.resolve())).coverage
        self.raster.restype = ct.c_int
        self.raster.argtypes = [ct.c_int, p, ct.c_int, p, p, ct.c_int, ct.c_int, *([ct.c_double] * 7), p]

    def counts(self, n, xy=(0.0, 0.0), focus=1.0):
        out = np.empty((512, 512), dtype="u2")
        k = self.k
        status = self.raster(
            len(self.v),
            self.v.ctypes.data,
            len(self.f),
            self.f.ctypes.data,
            self.which.ctypes.data,
            512,
            n,
            k[0, 0],
            k[1, 1],
            k[0, 2],
            k[1, 2],
            *xy,
            focus,
            out.ctypes.data,
        )
        if status or out.max() > n * n:
            raise ValueError("Invalid coverage")
        return out


def summary(soft, hard, mask):
    x = soft[mask]
    y = hard[mask]
    mixed = (x > 0) & (x < 1)
    return [int(mask.sum()), int(mixed.sum()), float(abs(x - y).sum(dtype="d")), float(x.sum(dtype="d"))]


def labels(job):
    args, tag, key = job
    if not key.startswith("training-") or Path(key).name != key:
        raise ValueError(key)
    folder = args.out / tag / key
    if (folder / "stats.json").is_file():
        done = read(folder / "stats.json")
        if done["grid"] != 8 or not (folder / "counts.npy").is_file():
            raise FileExistsError(folder)
        return done
    start = time.monotonic()
    home = args.data / "units/training" / key
    if read(home / "scene-spec.json")["partition"] != "training":
        raise ValueError(key)
    spec = read(args.batch / "batch" / key / "settings.json")
    indices = validate_capture(args.captures, key, spec) if tag == "train" else list(range(16))
    mesh = Mesh(home / "labels/scene-geometry.npz", args.lib)
    audit = read(home / "labels/radiance-audit.json")
    assert audit["render_filter"] == "BOX 1.0"
    with np.load(home / "labels/f030-pinhole.npz") as z:
        np.testing.assert_allclose(z["K"], mesh.k, atol=1.0e-5)
        np.testing.assert_allclose(z["camera_c2w"], mesh.camera, atol=1.0e-5)
        center = np.isin(z["object_id"], mesh.layer)
        from_file = z["foreground_alpha"].astype("f")
    gt = np.load(args.batch / "batch" / key / "labels.npy")
    np.testing.assert_array_equal(gt[..., 0], from_file)
    difference = []
    pin = mesh.counts(1)
    difference.append(int(np.count_nonzero(pin != center)))
    samples = [mesh.counts(8)]
    alpha = samples[0].astype("f") / 64.0
    results = {
        "center": summary(alpha, center, np.ones_like(center)),
        "center_edge": summary(alpha, center, gt[..., 3] > 0),
    }
    # A second resolution on the centre and one view at each focal distance.
    extra = []

    def convergence(high, coarse):
        aa = high.astype("f") / 256.0
        bb = coarse.astype("f") / 64.0
        where = ((aa > 0) & (aa < 1)) | ((bb > 0) & (bb < 1))
        return [int(where.sum()), float(np.abs(aa[where] - bb[where]).sum(dtype="d"))]

    if args.precision:
        extra.append(convergence(mesh.counts(16), samples[0]))
    for focal, focus in enumerate(spec["focus"]):
        with np.load(home / f"labels/f030-focus{focal}-K16.npz") as z:
            np.testing.assert_allclose(z["aperture_xy"], offsets() * 0.025 / 1.4, atol=1.0e-7)
            np.testing.assert_allclose(z["K"], mesh.k, atol=1.0e-5)
            np.testing.assert_allclose(z["camera_c2w"], mesh.camera, atol=1.0e-5)
            fg = np.isin(z["object_id"][indices], mesh.layer)
            live = (z["known"] & ~z["dynamic_occlusion"])[indices]
            hidden = (z["hidden"] & z["recoverable"])[indices]
        for i, ray in enumerate(indices):
            xy = offsets()[ray] * 0.025 / 1.4
            probe = mesh.counts(1, xy, focus)
            difference.append(int(np.count_nonzero(probe != fg[i])))
            current = mesh.counts(8, xy, focus)
            samples.append(current)
            if args.precision and i == 0:
                extra.append(convergence(mesh.counts(16, xy, focus), current))
            m = live[i]
            a = fg[i]
            weights = {
                "edge": m & (gt[..., 3] > 0),
                "recover": m & hidden[i],
                "rear": m & hidden[i] & ~a,
                "front": m & a & ~hidden[i] & (gt[..., 3] > 0),
            }
            for zone, keep in weights.items():
                dest = ("near_" if focal == 0 else "far_") + zone
                values = summary(current.astype("f") / 64.0, a, keep)
                results[dest] = (np.asarray(results.get(dest, [0] * 4)) + values).tolist()
    info = dict(
        name=key,
        stage=tag,
        grid=8,
        indices=indices,
        point_disagreement=difference,
        source_fractional=int(((from_file > 0) & (from_file < 1)).sum()),
        source_not_center=int(np.count_nonzero(center != from_file)),
        areas=results,
        check16=extra,
        category=spec["category"],
        seconds=time.monotonic() - start,
    )
    if max(difference) > 26:
        raise ValueError((key, "Coordinate or object mismatch", difference))
    folder.mkdir(exist_ok=False, parents=True)
    with (folder / "counts.npy").open("xb") as f:
        np.save(f, np.stack(samples).astype("u1"), allow_pickle=False)
    with (folder / "stats.json").open("x") as f:
        json.dump(info, f, indent=1, allow_nan=False)
    print(tag, key, max(difference), sum(difference), round(info["seconds"], 2), flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("split", "batch", "data", "captures", "out", "lib"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--partition", choices=("train", "validation"), required=True)
    parser.add_argument("--ids", nargs="+", type=int)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--precision", action="store_true")
    args = parser.parse_args()
    files = read(args.split)
    assert len(set(files["train"] + files["validation"])) == 295 and len(files["train"]) == 265
    keys = files[args.partition]
    if args.ids:
        keys = [keys[i] for i in args.ids]
    start = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        out = list(pool.map(labels, [(args, args.partition, k) for k in keys]))
    print(
        len(out),
        max(max(r["point_disagreement"]) for r in out),
        round(time.monotonic() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    main()
