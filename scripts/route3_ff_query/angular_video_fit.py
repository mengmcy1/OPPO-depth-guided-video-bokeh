"""Fine-tune the actual, portable video Query with a mixture of exposure pairs and B clips.

Motion occluder, priors and flow stay fixed. The default also freezes
the video plate. Optionally let rendered losses train both. Use the original
exposure objective on A and the same predicted input conventions for B.
After training, the learned head has exactly the original inference API.
"""

import json
import math
import random
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.ff_exposure_query import ExposureQuery
from src.ff_optical_gs import display
from src.ff_query_inference import restore
from src.ff_query_surfaces import render
from src.ff_shutter import ShutterPlate, donor, feasible
from src.ff_video_io import dump

from . import data as queries
from .angular_motion import calibration, prepare
from .angular_targets import crop_tensor, validate_capture
from .angular_train import angular, selected, truth_batch
from .assets import PORTABLE
from .exposure import Samples, disk, objective
from .static_width import parser, setup, train
from .train import average, penalty

CONDITIONS = ("proxy", "mixed", "rgb", "paired")


def camera_loss(scene, raw, truth, ctrl, y, plate, nodes):
    value = display(render(scene, ctrl, nodes, base_mode="adaptive", chunk=32))
    delta = value - truth
    fg, depth, back, edge = y
    area = (1.0 + 3.0 * edge) * (depth > 0)
    region = (..., slice(20, -20), slice(20, -20))

    def mean(x, w):
        return average(x[region], w[region])

    rear = (fg > 0.98) & (back > 0) & (back < depth * 0.97)
    terms = dict(
        optics=mean((penalty(delta) + 2 * delta.square()).mean((0, 1)), area),
        grad=sum(mean(penalty(delta - delta.roll(1, j)).mean((0, 1)), area) for j in (-1, -2)),
        cover=mean((scene.alpha[0, 0] - fg).abs(), area),
        hidden=mean((display(scene.bg) - plate).abs().mean((0, 1)), rear * area),
        geometry=mean((scene.d - raw.d).abs().mean((0, 1)), area),
        shape=(scene.gs - raw.gs).square().mean(),
    )
    return terms["optics"] + 0.15 * terms["grad"] + 0.006 * terms["cover"] + 0.009 * terms[
        "hidden"
    ] + 0.001 * terms["geometry"] + 0.0001 * terms["shape"], terms


def misplaced(bank, limit, generator):
    """Retrieved backgrounds as an imperfect flow delivers them.

    Training pairs are aligned almost exactly, real clips are off by a pixel or
    more. Each candidate gets its own smooth displacement of up to limit pixels
    and a small gain. Availability moves along, half-covered pixels are dropped.
    """
    b, k, c, h, w = bank.shape
    flat = bank.flatten(0, 1).float()
    n = len(flat)

    def draw(*shape):
        return torch.rand(shape, device=flat.device, generator=generator) * 2 - 1

    size = limit * torch.rand(b, 1, 1, 1, device=flat.device, generator=generator).repeat_interleave(k, 0)
    move = F.interpolate(0.6 * draw(n, 2, 1, 1) + 0.6 * draw(n, 2, 4, 4), (h, w), mode="bicubic", align_corners=True) * size
    y, x = torch.meshgrid(torch.arange(h, device=flat.device), torch.arange(w, device=flat.device), indexing="ij")
    grid = torch.stack([(x + move[:, 0] + 0.5) * 2 / w - 1, (y + move[:, 1] + 0.5) * 2 / h - 1], -1)
    out = F.grid_sample(flat, grid, mode="bilinear", padding_mode="border", align_corners=False)
    seen = F.grid_sample((flat[:, 5:6] > 0).float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
    gain = 1 + 0.04 * draw(n, 3, 1, 1)
    out = torch.cat([(out[:, :3] * gain).clamp(0, 255), out[:, 3:5], torch.where(seen > 0.99, out[:, 5:6], 0.0), out[:, 6:]], 1)
    return out.reshape(b, k, c, h, w).to(bank.dtype if bank.is_floating_point() else torch.float32)


def haloed(base, x, strength, generator):
    """False opacity outside the mask, as the single-frame plate leaves it on real clips.

    Background that resembles the subject, such as dry grass next to an arm, comes
    out half opaque and carries its own texture. Other frames show what is really
    there. The picture through a closed aperture does not change.
    """
    distance = (x[:, 4:5].float() - 128) / 5
    raw = base.fg + (1 - base.alpha) * base.bg
    n, _, h, w = raw.shape

    def draw(*shape):
        return torch.rand(shape, device=raw.device, generator=generator)

    subject, seen = donor(raw, distance > 3, 25)
    ground, _ = donor(raw, distance < -3, 25)
    alike = torch.exp(-(display(raw) - display(subject)).square().mean(1, keepdim=True) / 0.03) * (seen > 0.02)
    patch = F.interpolate(draw(n, 1, 5, 5), (h, w), mode="bicubic", align_corners=True)
    patch = ((patch - 0.45) * 4).clamp(0, 1)
    ramp = (1 + distance / (4 + 10 * draw(n, 1, 1, 1))).clamp(0, 1) * (distance < 0)
    on = (draw(n, 1, 1, 1) < 0.6).float()
    extra = on * strength * draw(n, 1, 1, 1) * patch * ramp * (0.3 + 0.7 * alike)
    alpha = 1 - (1 - base.alpha) * (1 - extra)
    backing, front = feasible(raw, torch.lerp(base.bg, ground, 0.6 * draw(n, 1, 1, 1)), alpha)
    edit = extra > 1e-3
    return replace(base, alpha=torch.where(edit, alpha, base.alpha), bg=torch.where(edit, backing, base.bg), fg=torch.where(edit, front, base.fg))


def source_items(args, need_rgb):
    names, _ = setup(args)
    queries.DEST = args.banks
    valid = {}
    ignored = []
    for idx, k in enumerate(names[: args.probe] if args.probe else names):
        item = train.Data(k)
        try:
            profile, anchor = calibration(item.x)
        except ValueError as err:
            if str(err) != "Subject and background disparities are indistinguishable":
                raise
            ignored.append(k)
            continue
        if need_rgb and validate_capture(args.captures or args.out, k, item.meta) != selected(idx):
            raise ValueError(k)
        valid[k] = item, profile, anchor, idx
    if not args.probe and len(valid) != 264:
        raise ValueError(ignored)
    return valid, ignored


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    begin = time.monotonic()
    color = args.kind in ("rgb", "paired")
    data, ignored = source_items(args, color) if args.kind != "proxy" else ({}, [])
    if args.targeted_color and not color:
        raise ValueError("Targeted color needs off-axis photographs")
    plate = restore(ShutterPlate(), args.portable / "plate.pt").requires_grad_(args.update_plate)
    plate.train(args.update_plate)
    model = restore(ExposureQuery(), args.portable / "motion.pt").train()
    if args.clear:
        model.add_clear()
    root = args.out / ("motion-probe" if args.probe else "motion") / (args.kind + args.suffix)
    root.mkdir(parents=True)
    steps = args.steps
    cfg = dict(
        name=args.kind,
        steps=steps,
        seed=args.seed,
        params=sum(x.numel() for x in model.parameters()),
        alternation="A only" if args.kind == "proxy" else "odd A, even B",
        model="ExposureQuery",
        lr=args.lr,
        training_scenes=len(data),
        ignored=ignored,
        rgb=0.25 if color else 0.0,
        targeted_color=args.targeted_color,
        update_plate=args.update_plate,
        trainable_plate=sum(x.numel() for x in plate.parameters() if x.requires_grad),
        plate_multiplier=0.45 if args.update_plate else 0.0,
        coverage=0.04 if args.kind == "paired" else 0.0,
        extra_weight=0.10,
        recipe="relative_rgb",
        project="adaptive",
        misalign=args.misalign,
        halo=args.halo,
        cover_weight=args.cover_weight,
        clear=args.clear,
    )
    dump(root / "config.json", cfg)
    print(cfg, flush=True)
    # Holding odd A steps constant avoids a different crop stream when
    # the even steps use B. Only the A-only control consumes the second seed.
    normal = Samples(args.seed, 128, training_dir=args.banks / "proxy/train")
    if not data:
        from copy import copy

        extra = copy(normal)
        extra.rng = np.random.default_rng(args.seed + 2)
    fresh = list(model.clear.parameters()) if args.clear else []
    groups = [dict(params=[p for p in model.parameters() if all(p is not q for q in fresh)] + fresh)]
    if args.update_plate:
        groups.append(dict(params=list(plate.parameters())))
    params = [w for group in groups for w in group["params"]]
    ema = [v.detach().clone() for v in params]
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.0001, fused=True)
    lens = np.random.default_rng(args.seed + 17)
    rng = random.Random(args.seed + 401)
    view_rng = random.Random(args.seed + 402)
    noise = torch.Generator("cuda").manual_seed(args.seed + 403)
    todo = []
    plan = []
    # A crop outside all contours is fixed by the original layer split.
    # Check connectivity across crops, never require each crop to be active.
    grad_counts = {"A": [0, 0], "B": [0, 0]}
    with (root / "loss.jsonl").open("x") as log:
        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = (
                args.lr * min(1.0, step / 80.0) * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * step / steps)))
            )
            if args.update_plate:
                opt.param_groups[1]["lr"] = opt.param_groups[0]["lr"] * cfg["plate_multiplier"]
            nodes = disk(16, lens)
            do_b = bool(data) and step % 2 == 0
            if not do_b:
                with torch.set_grad_enabled(args.update_plate):
                    batch = (normal if step % 2 else extra).exposure(plate)
                x, base, bank = batch[:3]
                if args.misalign:
                    bank = misplaced(bank, args.misalign, noise)
                prediction = model(haloed(base, x, args.halo, noise) if args.halo else base, x, bank)
                loss, terms = objective(prediction, batch, "adaptive", nodes)
                loss = loss + args.cover_weight * terms["coverage"]
            else:
                if not todo:
                    todo = list(data)
                    rng.shuffle(todo)
                k = todo.pop()
                item, profile, anchor, idx = data[k]
                batch = item.get(rng, size=128)
                x = batch[0][:, :5].contiguous()
                y = batch[1]
                y0, x0, n, rot = item.last_crop
                q = crop_tensor(profile[..., None], x0, y0, n, rot)
                q = torch.as_tensor(q.copy(), device="cuda").permute(2, 0, 1)[None]
                base = prepare(plate, x, q, anchor)
                bank = queries.load_bank(k, item.last_crop, x, "long")
                target = queries.targets(k, item.last_crop, x)
                if args.misalign:
                    bank = misplaced(bank, args.misalign, noise)
                pred = model(haloed(base, x, args.halo, noise) if args.halo else base, x, bank)[0]
                choice = rng.randrange(2)
                indices = [choice, 3 - choice]
                loss, terms = camera_loss(pred, base, batch[2][indices], batch[3][indices], y, target, nodes)
                loss = loss + args.cover_weight * terms["cover"]
                slots = view_rng.sample(range(4), 2)
                slots = slots + [k0 + 4 for k0 in slots]
                plan.append([idx, *item.last_crop, choice, *slots])
                if color:
                    xy, views, flags = truth_batch(
                        args.captures or args.out, item.last_crop, k, slots, idx, True, "cuda"
                    )
                    add, detail = angular(pred, batch[3], y[3], views, flags, xy, cfg)
                    loss = loss + add
                    terms.update(detail)
            loss.backward()
            if args.update_plate:
                grads = [p.grad for p in plate.parameters() if p.grad is not None]
                if not grads:
                    raise ValueError("Detached shutter module")
                grad = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
                counts = grad_counts["B" if do_b else "A"]
                counts[0] += 1
                counts[1] += int(grad.detach() > 0)
                terms["plate_grad"] = grad
            norm = torch.nn.utils.clip_grad_norm_(params, 0.3, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema, params, max(0.025, 1.0 / step))
            if step <= 4 or step in (10, 50, steps) or step % 200 in (0, 1):
                info = {j: float(v.detach()) for j, v in dict(terms, loss=loss, norm=norm).items()}
                info.update(step=step, source="B" if do_b else "A", seconds=time.monotonic() - begin)
                log.write(json.dumps(info, allow_nan=False) + "\n")
                log.flush()
                print(step, info["source"], round(info["seconds"], 2), round(info["optics"], 6), flush=True)
    if args.update_plate and not args.probe and any(n > 0 and live == 0 for n, live in grad_counts.values()):
        raise ValueError("No gradient reached shutter across a whole data source")
    with (root / "plan.npy").open("xb") as f:
        np.save(f, np.asarray(plan, "i4"))
    total = len(groups[0]["params"])
    torch.save(dict(zip((k for k, _ in model.named_parameters()), ema[:total], strict=True)), root / "ema.pt")
    if args.update_plate:
        torch.save(
            dict(zip((k for k, _ in plate.named_parameters()), ema[total:], strict=True)), root / "plate.pt"
        )
    dump(
        root / "complete.json",
        dict(
            seconds=time.monotonic() - begin,
            device=torch.cuda.get_device_name(),
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            plate_batches=grad_counts if args.update_plate else None,
        ),
    )


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--kind", choices=CONDITIONS, required=True)
    cli.add_argument("--portable", type=Path, default=PORTABLE)
    cli.add_argument("--captures", type=Path)
    cli.add_argument("--update-plate", action="store_true")
    cli.add_argument("--targeted-color", action="store_true")
    cli.add_argument("--steps", type=int, default=2640)
    cli.add_argument("--lr", type=float, default=0.0001)
    cli.add_argument("--misalign", type=float, default=0.0, help="Largest displacement of the retrieved backgrounds in pixels")
    cli.add_argument("--halo", type=float, default=0.0, help="Largest false opacity added outside the mask of the input layers")
    cli.add_argument("--clear", action="store_true", help="Add the output that removes false opacity completely")
    cli.add_argument("--cover-weight", type=float, default=0.0, help="Extra weight on the opacity error")
    cli.add_argument("--suffix", default="")
    cli.add_argument("--probe", type=int, default=0)
    cli.add_argument("--seed", type=int, default=122326)
    run(cli.parse_args())
