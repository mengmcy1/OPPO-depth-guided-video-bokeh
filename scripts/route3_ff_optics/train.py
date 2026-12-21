"""Matched layer / inverse sampling / direct finite-aperture GS training on Cycles."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from route3_ff_optics.data import OUT, ROOT, dump, split
from src.ff_optical_gs import OpticalGS, display, render_one
from src.ff_quadrature import paired_seed

CHECKPOINT = ROOT / "outputs/route3-ff-motion-2026-12-17/shutter/plates/fit/net.pt"
MODES = {
    "emit": ("adaptive", "emit"),
    "select": ("adaptive", "select"),
    "attend": ("adaptive", "delta"),
    "adaptive": ("adaptive", "none"),
    "flat": ("flat", "none"),
    "delta": ("ray", "delta"),
    "axial": ("axial", "none"),
    "average": ("average", "none"),
    "push": ("push", "none"),
    "push_param": ("push_param", "none"),
    "ray": ("ray", "none"),
    "qray": ("ray", "joint"),
    "center": ("center", "none"),
    "layers": ("fixed", "none"),
    "pull": ("pull", "none"),
    "fixed": ("fixed", "none"),
    "gs": ("gs", "none"),
    "color": ("gs", "color"),
    "query": ("gs", "joint"),
    "qpull": ("pull", "joint"),
    "qfixed": ("fixed", "joint"),
}


def settings(meta):
    # Geometry never sees these quantities. Commands are fixed across methods.
    return np.array([[f, meta["strength"] * 1.4 / s] for f in [1, 0] for s in [1.4, 2.0]], "f")


class Data:
    def __init__(self, name, observations="short"):
        path = OUT / "batch" / name
        self.observations = observations
        self.wide = None
        if observations in ("long", "both"):
            self.wide = np.load(OUT / "context" / (name + ".npy"), mmap_mode="r")
        self.meta = json.loads((path / "settings.json").read_text())
        self.x, self.y, self.target = [
            np.load(path / (n + ".npy"), mmap_mode="r") for n in ("x", "labels", "optics")
        ]
        self.edge = np.flatnonzero(self.y[:, :, 3].astype("uint8"))
        self.commands = settings(self.meta)

    def get(self, rng, size=128):
        if rng.random() < 0.7 and len(self.edge):
            y, x = divmod(int(rng.choice(self.edge)), 512)
            y += rng.randrange(-size // 4, size // 4)
            x += rng.randrange(-size // 4, size // 4)
        else:
            y, x = [rng.randrange(512) for _ in range(2)]
        a, b = [max(0, min(512 - size, j - size // 2)) for j in (y, x)]
        self.last_crop = (a, b, size, rng.randrange(8))
        return self.crop(*self.last_crop)

    def crop(self, a=0, b=0, size=512, aug=0):
        def tensor(v):
            data = v[a : a + size, b : b + size]
            if aug & 1:
                data = data[::-1]
            if aug & 2:
                data = data[:, ::-1]
            if aug & 4:
                data = data.transpose(1, 0, 2)
            return torch.from_numpy(data.copy()).permute(2, 0, 1).cuda(non_blocking=True)

        x = tensor(self.x)[None]
        if self.observations != "short":
            from route3_ff_optics.context import candidates

            x = candidates(x, tensor(self.wide)[None] if self.wide is not None else None, self.observations)
        return (
            x,
            tensor(self.y).float(),
            tensor(self.target).reshape(4, 3, size, size).float() / 255.0,
            torch.from_numpy(self.commands).cuda(),
            self.meta["lens"] / self.meta["focus"][1],
        )


def js(v):
    return {k: round(float(x), 8) for k, x in v.items()}


def loss_fn(scene, batch, method, disk, ids, *, optical=True, pad=20, reg=1.0):
    x, y, truth, command, base = batch
    a, z, b, edge = y.unbind(0)
    span = command[0, 1]
    p = scene.alpha[0, 0]
    df, db = scene.d[0]
    sl = (..., slice(pad, -pad), slice(pad, -pad))
    # Supervision is native sensor space; near/far and both f-numbers
    # use the same scene. No focal target can alter how the net places points.
    weight = (1 + 2 * edge) * (z > 0)

    def avg(v):
        return (weight * v)[sl].mean() / weight[sl].mean().clamp_min(0.1)

    def smooth(v):
        return torch.sqrt(v * v + 1.0e-6) - 0.001

    need = (a > 0.98) & (b > 0) & (b < z * 0.97)
    terms = {}
    terms["depth"] = avg(smooth(((p * df + (1 - p) * db) * span + base) - z))
    terms["behind"] = avg(need * smooth(db * span + base - b))
    terms["mask"] = avg(F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), a, reduction="none"))
    terms["shape"] = scene.gs.square().mean()
    objective = (
        0.004 * terms["depth"] + 0.001 * terms["behind"] + 0.003 * terms["mask"] + 0.0006 * terms["shape"]
    )
    if optical:
        lens = torch.cat([command[ids], command.new_zeros(1, 2)], 0)
        # One centre ray, plus a pair of exposures with shared scene parameters.
        im = render_one(scene, lens[:-1], disk, method=method, chunk=32)
        original = x[0, :3].float() / 255
        diff = display(im) - truth[ids]
        terms["photo"] = avg(smooth(diff) + diff.square())
        # Residual gradients on the central valid crop, not on pad boundaries.
        terms["gradient"] = sum(avg(smooth(diff - torch.roll(diff, 1, axis))) for axis in (2, 3))
        if method != "pull":
            center = render_one(scene, lens[-1:], disk[:1], method=method)
            terms["center"] = avg(smooth(display(center) - original))
        else:
            terms["center"] = p.new_zeros(())
        total = objective * reg + terms["photo"] + 0.15 * terms["gradient"] + 0.25 * terms["center"]
    else:
        total = objective
    return total, terms


def init_model(query, seed, *, checkpoint=None):
    torch.manual_seed(seed)
    m = OpticalGS(query)
    m.shutter.load_state_dict(torch.load(CHECKPOINT if checkpoint is None else checkpoint, map_location="cpu", weights_only=True))
    return m.cuda().to(memory_format=torch.channels_last)


def train(args, *, dataset_class=Data, output_root=OUT):
    seed = args.seed
    rng = random.Random(seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    start = time.monotonic()
    output = output_root / args.dest
    output.mkdir(parents=True)
    method, query = MODES[args.arm]
    train_set, holdout = split()
    if args.observations != "short" and query not in ("delta", "select", "emit"):
        raise ValueError("Wide context variants expect residual queries")
    data = {n: dataset_class(n, args.observations) for n in train_set}
    if args.visibility:
        from route3_ff_optics.visibility import supervision

        visibility_rng = random.Random(seed + 2000)
    if args.motion:
        if query != "none" or args.arm == "layers":
            raise ValueError("Motion crops have no neighbour bank")
        from route3_ff_optics.mixed import Exposures, motion_regularizer

        motion = Exposures()
        video_rng = random.Random(seed + 1000)
    model = init_model(query, seed)
    if query in ("delta", "select", "emit"):
        # A read-only single-frame solution, with only the evidence branch trainable.
        base = json.loads((OUT / args.base / "config.json").read_text())
        if base["method"] != method or base["query"] != "none":
            raise ValueError("The frozen backbone must match the projection method")
        weights = torch.load(OUT / args.base / "ema.pt", map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(weights, strict=False)
        assert not unexpected and missing and all(k.startswith("reader.") for k in missing)
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith("reader."))
    disk = torch.as_tensor(paired_seed(args.samples), device="cuda", dtype=torch.float32)
    allparams = list(model.named_parameters())
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for n, p in allparams if n.startswith("shutter.") and p.requires_grad],
                "mult": 0.45,
            },
            {
                "params": [p for n, p in allparams if not n.startswith("shutter.") and p.requires_grad],
                "mult": 1.0,
            },
        ],
        lr=args.lr,
        weight_decay=1e-4,
        fused=True,
    )
    ema = {k: v.detach().clone() for k, v in model.named_parameters()}
    log = (output / "steps.jsonl").open("x")
    batchhash = hashlib.sha256()
    choices = []
    record = dict(
        **vars(args),
        method=method,
        query=query,
        n_train=len(train_set),
        n_holdout=len(holdout),
        params=sum(x.numel() for x in model.parameters()),
        updated=sum(x.numel() for x in model.parameters() if x.requires_grad),
        sensor="B frame 30, four Cycles settings",
    )
    dump(output / "config.json", record)
    t0 = time.monotonic()
    print(record, flush=True)
    for i in range(1, args.steps + 1):
        use_motion = args.motion and (i % 2 == 0)
        if use_motion:
            scene, im = motion.sample(video_rng, args.size)
            near = 0
            ids = [0, 1]
            angle = video_rng.random() * math.pi
        else:
            if not choices:
                choices = train_set.copy()
                rng.shuffle(choices)
            scene = choices.pop()
            im = data[scene].get(rng, size=args.size)
            near = rng.randrange(2)
            ids = [near, 3 - near]
            angle = rng.random() * math.pi
        c, s = math.cos(angle), math.sin(angle)
        nodes = disk @ disk.new_tensor([[c, -s], [s, c]])
        pts = torch.cat([nodes, -nodes])
        batchhash.update((scene + str(near) + str(angle)).encode("ascii"))
        k = min(1, i / 80) * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * i / args.steps)))
        for g in opt.param_groups:
            g["lr"] = args.lr * g["mult"] * k
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            pred = model(im[0])
        loss, terms = loss_fn(pred, im, method, pts, ids, optical=args.arm != "layers", reg=args.reg)
        if query in ("select", "emit"):
            from route3_ff_optics.retrieval import hidden_loss

            terms["retrieval"] = hidden_loss(scene, data[scene].last_crop, pred, im)
            loss = loss + 0.02 * terms["retrieval"]
        if args.visibility and not use_motion:
            terms["visibility"] = supervision(
                scene, data[scene].last_crop, pred, im, method, visibility_rng
            )
            loss = loss + args.visibility * terms["visibility"]
        if use_motion:
            terms["motion"] = motion_regularizer(pred, im)
            loss = loss + terms["motion"]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.values()), [p.detach() for _, p in allparams], max(0.025, 1 / i))
        if i in (1, 5, 25, args.steps) or i % 100 == 0:
            torch.cuda.synchronize()
            duration = time.monotonic() - start
            row = dict(
                i=i,
                seconds=round(duration, 3),
                scene=scene,
                loss=float(loss),
                norm=float(norm),
                use=[float(p) for p in pred.use.mean((0, 2, 3))],
                **js(terms),
            )
            print(json.dumps(row), file=log, flush=True)
            print(
                i,
                round(duration, 2),
                round(row["loss"], 5),
                round(row["depth"], 3),
                round(row.get("center", 0.0), 5),
                round(row["shape"], 4),
                flush=True,
            )
    torch.cuda.synchronize()
    dump(
        output / "time.json",
        {
            "seconds": time.monotonic() - start,
            "loop": time.monotonic() - t0,
            "peak_gib": torch.cuda.max_memory_reserved() / 2**30,
            "order": batchhash.hexdigest(),
        },
    )
    torch.save({k: v.cpu() for k, v in ema.items()}, output / "ema.pt")
    log.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=MODES)
    p.add_argument("dest", type=Path)
    p.add_argument("--steps", type=int, default=2650)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--lr", type=float, default=0.00045)
    p.add_argument("--base", default="v2/ray")
    p.add_argument("--seed", type=int, default=1217)
    p.add_argument("--reg", type=float, default=1.0)
    p.add_argument("--observations", choices=["short", "long", "both", "local"], default="short")
    p.add_argument("--visibility", type=float, default=0.0)
    p.add_argument("--motion", action="store_true")
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args()
    args.dest = str(args.dest)
    train(args)
