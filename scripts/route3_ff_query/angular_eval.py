"""Matched-camera evaluation of aperture-supervised models on the B internal split.

Build predicted surfaces without opening a ray image. The two trained
endpoints at f/1.4 have independent 64-ray photographic labels, as do
the f/2 endpoints. A separate f/1 midpoint uses direct 16-view Cycles RGB.
"""

import time

import cv2
import numpy as np
import torch

from src.ff_axial_support import limit_core
from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_query_surfaces import render
from src.ff_video_io import dump

from . import data as queries
from . import occlusion_b, pupil_eval, static
from .angular_train import RECIPES, build_model
from .occlusion import measurements
from .order_replay import save
from .static_width import (
    LOCATIONS,
    SEEDS,
    diagnostics,
    parser,
    ray_ground,
    setup,
    train,
)
from .stats import read

FROZEN = ("original", "core", "smooth", "soft5", "soft17", "other", "rolled")
TEST = ("mute", "shuffle", "raw", "tent_at_test", "thin_at_test", "core_at_test")


def load_runs(args, seed, methods):
    out = {}
    for method in methods:
        root = args.out / f"runs/{seed}/{method}"
        if not (root / "complete.json").exists():
            raise FileNotFoundError(root / "complete.json")
        cfg = read(root / "config.json")
        if cfg["train"] != 265 or cfg["steps"] != 2650 or cfg["seed"] != seed:
            raise ValueError("Invalid checkpoint")
        net = build_model()
        net.load_state_dict(torch.load(root / "ema.pt", map_location="cpu", weights_only=True))
        net.eval()
        out[method] = (net, cfg)
    return out


def frozen(kit, name, x):
    _, value, mode = next(kit.predict(name, x))
    if mode != {"base_mode": "adaptive", "obs_mode": "merged"}:
        raise ValueError("Incompatible learned model")
    placed = value.merged()
    return {
        k: (v, "adaptive")
        for k, v in {
            "original": placed,
            "core": limit_core(placed, "opaque"),
            "smooth": limit_core(placed, "local"),
            "soft5": limit_core(placed, "local", 5),
            "soft17": limit_core(placed, "local", 17),
            "other": limit_core(placed, "inverted"),
            "rolled": limit_core(placed, "rolled"),
        }.items()
    }


def fitted(runs, name, x, ablate=False):
    sources = {}
    scenes = {}
    for arm, (net, cfg) in runs.items():
        key = cfg["input"]
        if key not in sources:
            sources[key] = queries.load_bank(name, (0, 0, 512, 0), x, key)
        features = sources[key]
        base, value = net(x, features)
        placed = value.merged()
        scenes[arm] = (placed, cfg["project"])
        if ablate and arm == "both":
            alt = queries.ablate(features, "shuffle", x)
            scenes.update(
                mute=(net.query(base, x, features, stop="color").merged(), "adaptive"),
                shuffle=(net.query(base, x, alt).merged(), "adaptive"),
                raw=(base, "adaptive"),
                tent_at_test=(placed, "push_gated"),
                thin_at_test=(placed, "tangent"),
                core_at_test=(limit_core(placed, "local"), "adaptive"),
            )
    if ablate:
        scenes = {k: v for k, v in scenes.items() if k in TEST}
    return scenes


def ray_scores(scene, method, command, disk, reference, masks):
    observed, a = pupil_eval.render_views(scene, method, command, disk)
    mean = display(observed.mean(0))
    ideal = display(reference)
    actual = display(observed)
    flip = actual.roll(len(disk) // 2, 0)
    loss = (actual - ideal).square().mean(1)
    backward = (flip - ideal).square().mean(1)
    values = {}
    for key, mask in masks.items():
        measure = (1.0 - a) if key in ("blocked", "foreground_ob") else a
        values[key] = [
            int(mask.sum()),
            float((loss * mask).sum(dtype=torch.float64)),
            float((measure * mask).sum(dtype=torch.float64)),
            float((backward * mask).sum(dtype=torch.float64)),
            float((measure.roll(len(disk) // 2, 0) * mask).sum(dtype=torch.float64)),
        ]
    left, right = actual.chunk(2)
    lu, ru = ideal.chunk(2)
    values["paired_contrast"] = [
        loss.numel() // 2,
        float(((left - right) - (lu - ru)).square().mean(1).sum(dtype=torch.float64)),
    ]
    return mean, values


def plain(reference, pictures, maskset):
    rows = measurements(reference, pictures, maskset, base=next(iter(pictures)), ssim=False)
    return {k: {s: [v[0], v[1]] for s, v in m.items()} for k, m in rows.items()}


def inspect(args, where, name, seed, batch, item, scenes, unit, disk, labels, save_frames):
    sensor, y, gt, commands, _ = batch
    desc = dict(scene=name, seed=seed, category=item.meta["category"], strength=item.meta["strength"])
    x = sensor[:, :5].contiguous()
    center = {}
    pictures = {}
    for k, (value, method) in scenes.items():
        center[k] = static.check(value, {"base_mode": method}, commands, unit, x)
        image = display(render(value, commands, unit, base_mode=method, chunk=8))
        if image.shape != gt.shape or not torch.isfinite(image).all():
            raise ValueError((k, name))
        pictures[k] = image.permute(0, 2, 3, 1).cpu().numpy()
    refs = gt.permute(0, 2, 3, 1).cpu().numpy()
    desc["pinhole"] = center
    scores = {}
    rays = {}
    sample = {}
    tag3 = "middle"
    for i, tag in enumerate((*LOCATIONS, tag3)):
        if i < 2:
            masks, n, rr, views = labels[i]
            command = commands[2 * i]
            evaluated = {k: masks[k] for k in ("full", "ob", "any", "weighted", "blocked", "unobserved")}
            evaluated.update(diagnostics(item, i, args.data, y.cpu().numpy()))
            z = {k: v[2 * i] for k, v in pictures.items()}
            scores[tag] = plain(refs[2 * i], z, evaluated)
            scores[tag + "2"] = plain(
                refs[2 * i + 1],
                {k: v[2 * i + 1] for k, v in pictures.items()},
                {k: evaluated[k] for k in ("full", "edge")},
            )
            if save_frames:
                for label, im in z.items():
                    sample[tag + "-" + label] = occlusion_b.byte(im)
        else:
            command = pupil_eval.camera(batch)[-1]
            path = args.banks / f"pupil/cycles/{name}/middle.npy"
            views = torch.as_tensor(np.load(path, mmap_mode="c"), device="cuda").movedim(-1, 1).float()
            rr = {}
        comparison = {}
        for k, (value, method) in scenes.items():
            mean, metrics = ray_scores(value, method, command, disk, views, rr)
            comparison[k] = mean.permute(1, 2, 0).cpu().numpy()
            rays.setdefault(tag, {})[k] = metrics
        if i == 2:
            reference = display(views.mean(0)).permute(1, 2, 0).cpu().numpy()
            scores[tag] = plain(
                reference, comparison, {"full": np.ones((512, 512), "f"), "edge": y[3].cpu().numpy()}
            )
            if save_frames:
                sample[tag + "-target"] = occlusion_b.byte(reference)
                for label, im in comparison.items():
                    sample[tag + "-" + label] = occlusion_b.byte(im)
    desc.update(scores=scores, rays=rays)
    if save_frames:
        save(where / "frames" / (name + ".npz"), sample)
    dump(where / "metrics" / (name + ".json"), desc)


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    _, names = setup(args)
    start = time.monotonic()
    cache = {}
    for seed in args.seeds:
        if args.study == "frozen":
            cache[seed] = static.Arms([occlusion_b.METHODS[seed]["on"]])
        else:
            cache[seed] = load_runs(args, seed, args.recipes)
    queries.DEST = args.banks
    unit = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    for name in names[args.start : args.stop]:
        item = train.Data(name)
        batch = item.crop()
        x = batch[0][:, :5].contiguous()
        disk = pupil_eval.labels(name, "cuda")[0]
        labels = ray_ground(args, item, disk, name)
        for seed, params in cache.items():
            where = args.out / "evaluation" / args.study / str(seed)
            if (where / "metrics" / (name + ".json")).is_file():
                previous = read(where / "metrics" / (name + ".json"))
                expected = FROZEN if args.study == "frozen" else TEST if args.test else args.recipes
                if set(previous["pinhole"]) != set(expected):
                    raise FileExistsError(where)
                continue
            scenes = frozen(params, name, x) if args.study == "frozen" else fitted(params, name, x, args.test)
            inspect(args, where, name, seed, batch, item, scenes, unit, disk, labels, seed == 1217)
        print(name, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--study", required=True)
    cli.add_argument("--recipes", nargs="+", choices=RECIPES)
    cli.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    cli.add_argument("--test", action="store_true")
    cfg = cli.parse_args()
    if cfg.study != "frozen" and not cfg.recipes:
        cli.error("Select the matching trained controls")
    if cfg.test and cfg.recipes != ["both"]:
        cli.error("Test only the combined model")
    run(cfg)
