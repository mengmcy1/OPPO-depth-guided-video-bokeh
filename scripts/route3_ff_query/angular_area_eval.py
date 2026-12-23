"""Per-pixel coverage and RGB on actual mixed sensor cells, both seeds.

Bin the same disoccluded background / occluding foreground rays as the
earlier experiment, then compare prediction to geometric AREA. Aggregate
the sums to check that removing the bins reproduces the original ray table.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_optical_gs import display
from src.ff_video_io import dump

from . import data as queries
from . import occlusion_b, pupil_eval, static
from .angular_eval import fitted, load_runs
from .angular_summary import LOCATIONS
from .static_width import SEEDS, parser, ray_ground, setup, train
from .stats import read

CURRENT = (
    "box_rays",
    "box_all",
    "box_color",
    "ray_color",
    "axial_zero",
    "axial_disk",
    "ray_push",
    "ray_single",
    "reader_only",
)
ORIGINAL = ("original", "camera", "ray", "both", "relative_rgb", "tent")
FIELDS = ("n", "sse", "coverage_mae", "coverage_sse", "predicted_mass", "true_mass", "wrong_layer_mass")


def compare(x, y, image_err, zone, front):
    use_mixed = (y > 0) & (y < 1)
    # Split by strictly zero / one, without any learned threshold.
    split = (zone & ~use_mixed, zone & use_mixed)
    err = x - y
    fields = (torch.ones_like(x), image_err, err.abs(), err.square(), x, y, (1 - x) if front else x)
    return torch.stack([torch.stack([(v * w).sum(dtype=torch.float64) for v in fields]) for w in split])


def metrics(scene, method, controls, targets, disk, soft):
    rows = {}
    for i, lens in enumerate(("near", "far")):
        _, _, rays, truth = targets[i]
        pred, alpha = pupil_eval.render_views(scene, method, controls[i * 2], disk)
        err = (display(pred) - display(truth)).square().mean(1)
        for name in ("observed_rear", "foreground_ob"):
            rows[lens + "_" + name] = compare(alpha, soft[i], err, rays[name], name == "foreground_ob")
    return {k: v.cpu().numpy() for k, v in rows.items()}


def validate(rows, source, code):
    for lens in ("near", "far"):
        for key in ("observed_rear", "foreground_ob"):
            data = source["rays"][lens][code][key]
            total = rows[lens + "_" + key].sum(axis=0)
            np.testing.assert_allclose(total[[0, 1, 6]], data[:3], atol=1.0e-6, rtol=2.0e-5)


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    _, names = setup(args)
    cache = {}
    pc = args.out
    for s in args.seeds:
        args.out = args.control
        frozen = static.Arms([occlusion_b.METHODS[s]["on"]]) if "original" in args.methods else None
        models = load_runs(args, s, [t for t in args.methods if t in ORIGINAL and t != "original"])
        args.out = pc
        models.update(load_runs(args, s, [t for t in args.methods if t in CURRENT]))
        cache[s] = (frozen, models)
    queries.DEST = args.banks
    start = time.monotonic()
    for name in names[args.start : args.stop]:
        item = train.Data(name)
        batch = item.crop()
        x = batch[0][:, :5].contiguous()
        disk = pupil_eval.labels(name, "cuda")[0]
        ref = ray_ground(args, item, disk, name)
        meta = read(pc / f"validation/{name}/stats.json")
        if meta["stage"] != "validation" or meta["indices"] != list(range(16)):
            raise ValueError(name)
        grid = np.load(pc / f"validation/{name}/counts.npy")
        if grid.shape != (33, 512, 512) or grid.max() > 64:
            raise ValueError(name)
        soft = torch.as_tensor(grid[1:], device="cuda").reshape(2, 16, 512, 512).float() / 64.0
        for s, (kit, weights) in cache.items():
            scenes = fitted(weights, name, x)
            if kit is not None:
                _, frozen, _ = next(kit.predict(name, x))
                scenes["original"] = (frozen.merged(), "adaptive")
            for k, (scene, method) in scenes.items():
                dest = pc / f"area/{s}/{k}/{name}.json"
                if dest.is_file():
                    continue
                old = args.control if k in ORIGINAL else pc
                source = read(old / f"evaluation/{LOCATIONS.get(k, k)}/{s}/metrics/{name}.json")
                rows = metrics(scene, method, batch[3], ref, disk, soft)
                validate(rows, source, k)
                dump(dest, {n: v.tolist() for n, v in rows.items()})
        print(name, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    c = parser()
    c.add_argument("--methods", nargs="+", choices=CURRENT + ORIGINAL, required=True)
    c.add_argument("--seeds", type=int, nargs="+", default=SEEDS, choices=SEEDS)
    c.add_argument("--control", type=Path, required=True)
    run(c.parse_args())
