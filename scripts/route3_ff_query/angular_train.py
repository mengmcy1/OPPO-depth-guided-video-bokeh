"""Joint supervision of radiance and surface visibility across a finite pupil.

All comparisons keep the original crop sampler and 12-point integrated
photometric objective. The additional 4 off-axis observations are paired
by pupil orientation and have no trainable inference path of their own.
"""

import json
import math
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.ff_optical_gs import display
from src.ff_quadrature import paired_seed
from src.ff_video_io import dump

from . import angular_targets as targets
from . import data as queries
from .joint import build_model
from .pupil_eval import render_views
from .static_width import SEEDS, parser, setup
from .static_width import train as optics_train
from .stats import read
from .train import average, objective, penalty

RECIPES = {
    "camera": (False, False, "adaptive", "long"),
    "ray": (True, False, "adaptive", "long"),
    "visible": (False, True, "adaptive", "long"),
    "relative": (False, True, "adaptive", "long"),
    "relative_rgb": (True, True, "adaptive", "long"),
    "both": (True, True, "adaptive", "long"),
    "tent": (True, True, "push_gated", "long"),
    "single": (True, True, "adaptive", "local"),
    "tent_native": (True, True, "push_gated", "long"),
    "single_native": (True, True, "adaptive", "local"),
    "box_rays": (True, True, "adaptive", "long"),
    "box_all": (True, True, "adaptive", "long"),
    "ray_color": (True, False, "adaptive", "long"),
    "box_color": (True, True, "adaptive", "long"),
    "axial_zero": (True, True, "tangent", "long"),
    "ray_push": (True, False, "push_gated", "long"),
    "ray_single": (True, False, "adaptive", "local"),
    "reader_only": (True, False, "adaptive", "long"),
    "axial_disk": (True, True, "isotropic", "long"),
}


def profile(args):
    photo, coverage, method, source = RECIPES[args.recipe]
    # Start from exactly the SAME weights for all four supervision arms
    # and both matched initialization controls. Keep separately pre-trained
    # warm starts for the other two variants, marked as such.
    name = "coherent" if args.seed == 1217 else "coherent17"
    if args.recipe == "tent_native":
        name = "push_joint" if args.seed == 1217 else "push17"
    if args.recipe == "single_native":
        name = "local_joint" if args.seed == 1217 else "local17"
    return dict(
        recipe=args.recipe,
        seed=args.seed,
        steps=args.steps,
        warm=name,
        project=method,
        input=source,
        hidden="merged",
        update=True,
        joint=True,
        lr=args.lr,
        retrieval=0.007,
        depth=0.0,
        match=0.00035,
        rgb=0.25 if photo else 0.0,
        coverage=0.04 if coverage else 0.0,
        area_rays=args.recipe in ("box_rays", "box_all", "box_color"),
        area_center=args.recipe in ("box_all", "box_color"),
        targeted_color=args.recipe in ("ray_color", "box_color", "ray_push", "ray_single", "reader_only"),
        extra_weight=0.10,
        rays=4,
        pupil=12,
        train=265,
    )


def losses(x, y, gauge, ctrl, base, pred, target, bank, batch, ids, disk, cfg, *, center=None):
    loss, terms = objective(pred, bank, base, target, batch, ids, disk, cfg)
    a, z, b, bound = y.unbind()
    scale = ctrl[0, 1]
    fg = pred.base.alpha[0, 0]
    near, far = pred.base.d[0]
    rear = (a > 0.98) & (b > 0) & (b < z * 0.97)
    w = (1 + 2 * bound) * (z > 0)

    def avg(v):
        return average(v[20:-20, 20:-20], w[20:-20, 20:-20])

    terms.update(
        front=avg(penalty((fg * near + (1 - fg) * far) * scale + gauge - z)),
        behind=avg(rear * penalty(far * scale + gauge - b)),
        alpha=avg(
            F.binary_cross_entropy(
                fg.clamp(1.0e-6, 1.0 - 1.0e-6), a if center is None else center, reduction="none"
            )
        ),
        geometry=pred.base.gs.square().mean(),
    )
    total = (
        loss
        + 0.004 * terms["front"]
        + 0.001 * terms["behind"]
        + 0.003 * terms["alpha"]
        + 0.0006 * terms["geometry"]
    )
    return total, terms


def selected(idx):
    # Same four opposite pairs as in angular_capture, checked once per video.
    gen = np.random.default_rng(122323 + idx)
    pos = [2 * j + int(gen.integers(2)) for j in range(4)]
    return pos + [k + 8 for k in pos]


def truth_batch(root, crop, name, slots, index, photo, device):
    y, x, n, aug = crop
    rays = [selected(index)[i] for i in slots]
    if photo:
        xy, images, labels = targets.load(root, name, crop, slots, rays)
        truth = torch.as_tensor(images, device=device).permute(0, 1, 4, 2, 3).float() / 255.0
    else:
        xy = targets.pupil_xy(rays, aug)
        labels = targets.label_crop(root, name, crop, rays)
        truth = None
    flags = torch.as_tensor(labels, device=device).float()
    return torch.as_tensor(xy, device=device), truth, flags


def visibility_error(alpha, fore, valid, relative):
    diff = alpha - fore
    if relative:
        # Match how the silhouette moves across the aperture. Supervision
        # on colors and the central alpha still constrains the mean.
        diff = diff - (diff * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1.0)
    return diff.square()


def angular(model_out, ctrl, edge, images, flags, xy, cfg, *, area=None):
    commands = ctrl[[0, 2]]
    pairs = [render_views(model_out, cfg["project"], cmd, xy) for cmd in commands]
    rgb, alpha = [torch.stack(v) for v in zip(*pairs, strict=True)]
    fore, valid, observed = flags.unbind(-1)
    keep = (..., slice(20, -20), slice(20, -20))

    def avg(x, w):
        return average(x[keep], w[keep])

    score = {}
    # Hold the hard evaluation groups and the geometry target constant.
    # Change only the target of the corresponding coverage loss.
    coverage = visibility_error(
        alpha, fore if area is None else area, valid, cfg["recipe"] in ("relative", "relative_rgb")
    )
    weight = valid * (1.0 + 4.0 * edge)
    # Background label 0 is not a reliable foreground-vs-background cue
    # on its own. Retain valid reference hits only, as in the label loader.
    score["vis"] = avg(coverage, weight)
    score["miss"] = avg(coverage, observed)
    score["leak"] = avg(coverage, valid * fore * edge)
    visibility = score["vis"] + cfg["extra_weight"] * (score["miss"] + score["leak"])
    value = cfg["coverage"] * visibility
    if images is not None:
        # Weight by the fixed central edge band and validity only. The
        # additional disocclusion labels enter only the coverage term.
        diff = display(rgb) - images
        err = (penalty(diff) + diff.square()).mean(2)
        score["ray"] = avg(err, valid * (1.0 + 2.0 * edge))
        value = value + cfg["rgb"] * score["ray"]
        if cfg.get("targeted_color"):
            score["color_rear"] = avg(err, observed)
            score["color_front"] = avg(err, valid * fore * edge)
            value = value + cfg["rgb"] * cfg["extra_weight"] * (score["color_rear"] + score["color_front"])
    return value, score


def load_initial(args, cfg):
    model = build_model()
    reader, info = queries.load_trained(cfg["warm"])
    if info["seed"] != args.seed or info["hidden"] != "merged":
        raise ValueError("Warm start drift")
    model.layers.load_state_dict(queries.load_base(info["seed"], info["base"]).state_dict())
    model.query.load_state_dict(reader.state_dict())
    return model.train()


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t = time.monotonic()
    cfg = profile(args)
    captures = getattr(args, "captures", None) or args.out
    all_names, _ = setup(args)
    indices = {n: i for i, n in enumerate(all_names)}
    names = all_names if not args.probe else all_names[: args.probe]
    if len(names) != len(set(names)) or not names:
        raise ValueError("Empty or duplicate list")
    if cfg["rgb"]:
        for k in names:
            meta = read(args.batch / f"batch/{k}/settings.json")
            if targets.validate_capture(captures, k, meta) != selected(indices[k]):
                raise ValueError("Directions changed")
            if cfg["area_rays"]:
                info = read(args.out / "train" / k / "stats.json")
                if info["stage"] != "train" or info["indices"] != selected(indices[k]) or info["grid"] != 8:
                    raise ValueError("Area labels and capture positions differ")
    model = load_initial(args, cfg)
    if args.recipe == "reader_only":
        model.layers.eval().requires_grad_(False)
        cfg["updated_parameters"] = sum(v.numel() for v in model.parameters() if v.requires_grad)
    queries.DEST = args.banks
    ema = [u.detach().clone() for u in model.parameters()]
    opt = torch.optim.AdamW(
        [
            dict(
                params=[v for k, v in model.named_parameters() if k.startswith("layers.shutter") == shutter],
                mult=0.45 if shutter else 1.0,
            )
            for shutter in (True, False)
        ],
        weight_decay=0.0001,
        lr=args.lr,
        fused=True,
    )
    data = {k: optics_train.Data(k) for k in names}
    rng = random.Random(args.seed)
    ray_rng = random.Random(args.seed + 2401)
    seq = []
    root = args.out / ("probes" if args.probe else "runs") / str(args.seed) / args.recipe
    root.mkdir(parents=True)
    cfg.update(params=sum(v.numel() for v in model.parameters()), train=len(names))
    dump(root / "config.json", cfg)
    unit = torch.as_tensor(paired_seed(12), device="cuda", dtype=torch.float32)
    plan = []
    print("training", cfg, flush=True)
    with (root / "loss.jsonl").open("x") as log:
        for i in range(1, args.steps + 1):
            if not seq:
                seq = list(names)
                rng.shuffle(seq)
            k = seq.pop()
            item = data[k]
            batch = item.get(rng, size=128)
            x, y = batch[0][:, :5].contiguous(), batch[1]
            focus = rng.randrange(2)
            a = rng.random() * math.pi
            c, s = math.cos(a), math.sin(a)
            unit_1 = unit @ unit.new_tensor([[c, -s], [s, c]])
            disk = torch.cat((unit_1, -unit_1))
            slots = ray_rng.sample(range(4), 2)
            slots = slots + [j + 4 for j in slots]
            plan.append([indices[k], *item.last_crop, focus, *slots, int(a * 1.0e6)])
            bank = queries.load_bank(k, item.last_crop, x, cfg["input"])
            plate = queries.targets(k, item.last_crop, x)
            for g in opt.param_groups:
                g["lr"] = (
                    args.lr
                    * g["mult"]
                    * min(i / 80.0, 1.0)
                    * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * i / args.steps)))
                )
            opt.zero_grad(set_to_none=True)
            base, pred = model(x, bank)
            center = area = None
            if cfg["area_rays"]:
                pin, views_area = targets.area_crop(args.out, k, item.last_crop, slots)
                if cfg["area_center"]:
                    center = torch.as_tensor(pin, device="cuda")
                area = torch.as_tensor(views_area, device="cuda")
            loss, details = losses(
                x,
                y,
                batch[4],
                batch[3],
                base,
                pred,
                plate,
                bank,
                batch,
                [focus, 3 - focus],
                disk,
                cfg,
                center=center,
            )
            if cfg["rgb"] or cfg["coverage"]:
                xy, views, flags = truth_batch(
                    captures, item.last_crop, k, slots, indices[k], cfg["rgb"], "cuda"
                )
                extra, stats = angular(pred, batch[3], y[3], views, flags, xy, cfg, area=area)
                loss = loss + extra
                details.update(stats)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema, list(model.parameters()), max(0.025, 1.0 / i))
            if i in (1, 10, 50, args.steps) or not i % 200:
                row = {k: round(float(v.detach()), 8) for k, v in dict(details, norm=norm, loss=loss).items()}
                row.update(step=i, seconds=round(time.monotonic() - t, 2))
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                print(
                    i, row["seconds"], row["loss"], row["optics"], row.get("ray"), row.get("miss"), flush=True
                )
    torch.save(dict(zip((k for k, _ in model.named_parameters()), ema, strict=True)), root / "ema.pt")
    plan = np.asarray(plan, dtype="i4")
    if captures != args.out and not args.probe:
        np.testing.assert_array_equal(plan, np.load(captures / "runs" / str(args.seed) / "both" / "plan.npy"))
    # Catch any inadvertent change of order, cropping or pupil augmentation
    # between independently scheduled controls.
    for other in root.parent.glob("*/plan.npy"):
        if not args.probe:
            np.testing.assert_array_equal(plan, np.load(other))
    with (root / "plan.npy").open("xb") as f:
        np.save(f, plan)
    dump(
        root / "complete.json",
        dict(
            seconds=time.monotonic() - t,
            steps=args.steps,
            device=torch.cuda.get_device_name(),
            gpu=os.environ["CUDA_VISIBLE_DEVICES"],
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        ),
    )


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--captures", type=Path)
    cli.add_argument("--seed", type=int, choices=SEEDS, default=1217)
    cli.add_argument("--recipe", choices=RECIPES, required=True)
    cli.add_argument("--steps", type=int, default=2650)
    cli.add_argument("--lr", type=float, default=0.00018)
    cli.add_argument("--probe", type=int, default=0)
    run(cli.parse_args())
