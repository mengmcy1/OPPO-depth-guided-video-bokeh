"""Joint camera-supervised learning through the virtual aperture, including both decoders."""

import argparse
import hashlib
import json
import math
import random
import time

import cv2
import torch
from route3_ff_optics.data import dump, split
from route3_ff_optics.train import CHECKPOINT, Data
from route3_ff_optics.visibility import rays
from torch import nn
from torch.nn import functional as F

from src.ff_optical_gs import OpticalGS
from src.ff_quadrature import paired_seed
from src.ff_query_surfaces import Witness, aperture_fields, render

from .angular import disparity_loss, ray_depth
from .data import DEST, load_bank, load_base, load_trained, targets
from .train import average, objective, penalty


class OpticalModel(nn.Module):
    """Frozen segmentation/relative-disparity inputs. All remaining weights are trainable."""

    def __init__(self):
        super().__init__()
        self.layers = OpticalGS()
        self.query = Witness(update=True)

    def forward(self, x, source):
        base = self.layers(x)
        return base, self.query(base, x, source)


def build_model():
    return OpticalModel().to("cuda", memory_format=torch.channels_last)


def restore_joint(name):
    root = DEST / "joint" / name
    net = build_model()
    net.load_state_dict(torch.load(root / "ema.pt", map_location="cpu", weights_only=True))
    return net.eval(), json.loads((root / "config.json").read_text())


def vis_loss(name, crop, scene, batch, operator, rng, lens, *, angular=False):
    j = rng.sample(range(8), 2)
    selected = j + [i + 8 for i in j]
    pts, fg, ok = rays(name, crop, indices=selected)
    settings = batch[3][[0, 2]]
    weights = ok * (1.0 + 4 * batch[1][3])
    if angular:
        field = aperture_fields(scene, settings, pts, base_mode=operator)
        predicted = field[:, :, 1]
        axial = disparity_loss(
            field[:, :, 0], ray_depth(name, crop, selected), weights, settings, batch[4], lens
        )
    else:
        _, field = render(scene, settings, pts, base_mode=operator, obs_mode="merged", rays=True)
        predicted = field[:, :, 0]
        axial = predicted.new_zeros(())
    diff = weights * (predicted - fg).square()
    return diff[:, :, 20:-20, 20:-20].sum() / weights[:, :, 20:-20, 20:-20].sum().clamp_min(1.0), axial


def fit(args):
    cfg = vars(args).copy()
    seed = args.seed
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    start = time.monotonic()
    model = build_model()
    if args.warm:
        reader, setup = load_trained(args.warm)
        if not (
            setup["update"]
            and setup["hidden"] == "merged"
            and setup["input"] == args.input
            and setup["base"]
            == setup["project"]
            == ("adaptive" if args.project == "slanted" else args.project)
            and setup.get("reducer", "learned") == "learned"
        ):
            raise ValueError("Use a warm start matched to the projection operator and source pool")
        model.layers.load_state_dict(load_base(setup["seed"], setup["base"]).state_dict())
        model.query.load_state_dict(reader.state_dict())
    else:
        model.layers.shutter.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    root = DEST / "joint" / args.name
    root.mkdir(parents=True)
    train, dev = split()
    data = {s: Data(s) for s in train}
    ema = {k: v.detach().clone() for k, v in model.named_parameters()}
    cfg.update(
        params=sum(x.numel() for x in model.parameters()),
        train=len(train),
        dev=len(dev),
        hidden="merged",
        update=True,
        joint=True,
    )
    print(cfg, flush=True)
    dump(root / "config.json", cfg)
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for k, p in model.named_parameters() if k.startswith("layers.shutter")],
                "mult": 0.45,
            },
            {
                "params": [p for k, p in model.named_parameters() if not k.startswith("layers.shutter")],
                "mult": 1.0,
            },
        ],
        lr=args.lr,
        weight_decay=0.0001,
        fused=True,
    )
    rng = random.Random(seed)
    ray_rng = random.Random(seed + 2000)
    order = []
    digest = hashlib.sha256()
    unit = torch.as_tensor(paired_seed(12), dtype=torch.float32, device="cuda")
    with (root / "train.jsonl").open("x") as log:
        for step in range(1, args.steps + 1):
            if not order:
                order = train.copy()
                rng.shuffle(order)
            name = order.pop()
            item = data[name]
            batch = item.get(rng, size=128)
            x = batch[0][:, :5].contiguous()
            y = batch[1]
            focus = rng.randrange(2)
            ids = [focus, 3 - focus]
            angle = rng.random() * math.pi
            digest.update((name + str(focus) + str(angle)).encode("ascii"))
            c, s = math.cos(angle), math.sin(angle)
            u = unit @ unit.new_tensor([[c, -s], [s, c]])
            disk = torch.cat([u, -u])
            gt = targets(name, item.last_crop, x)
            bank = load_bank(name, item.last_crop, x, args.input)
            for g in opt.param_groups:
                g["lr"] = (
                    args.lr
                    * g["mult"]
                    * min(1, step / 80)
                    * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
                )
            opt.zero_grad(set_to_none=True)
            base, pred = model(x, bank)
            loss, terms = objective(pred, bank, base, gt, batch, ids, disk, cfg)
            a, z, b, bound = y.unbind(0)
            span = batch[3][0, 1]
            p = pred.base.alpha[0, 0]
            near, far = pred.base.d[0]
            level = (a > 0.98) & (b > 0) & (b < z * 0.97)
            weight = (1 + 2 * bound) * (z > 0)

            def avg(v, weight=weight):
                return average(v[20:-20, 20:-20], weight[20:-20, 20:-20])

            terms["front"] = avg(penalty((p * near + (1 - p) * far) * span + batch[4] - z))
            terms["behind"] = avg(level * penalty(far * span + batch[4] - b))
            terms["alpha"] = avg(F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), a, reduction="none"))
            terms["geometry"] = pred.base.gs.square().mean()
            loss = (
                loss
                + 0.004 * terms["front"]
                + 0.001 * terms["behind"]
                + 0.003 * terms["alpha"]
                + 0.0006 * terms["geometry"]
            )
            if args.visibility or args.angular:
                terms["vis"], terms["angular"] = vis_loss(
                    name,
                    item.last_crop,
                    pred,
                    batch,
                    args.project,
                    ray_rng,
                    item.meta["lens"],
                    angular=args.angular > 0,
                )
                loss = loss + args.visibility * terms["vis"] + args.angular * terms["angular"]
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 0.3, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.values()), list(model.parameters()), max(0.025, 1 / step))
            if step in (1, 10, 40, args.steps) or step % 200 == 0:
                record = {
                    k: round(float(v.detach()), 7) for k, v in dict(terms, norm=norm, loss=loss).items()
                }
                record.update(step=step, name=name, seconds=round(time.monotonic() - start, 2))
                print(
                    step, record["seconds"], record["loss"], record["optics"], record["front"], flush=True
                )
                print(json.dumps(record), file=log, flush=True)
    torch.save({k: v.cpu() for k, v in ema.items()}, root / "ema.pt")
    dump(
        root / "time.json",
        {
            "seconds": time.monotonic() - start,
            "peak_gib": torch.cuda.max_memory_reserved() / 2**30,
            "order": digest.hexdigest(),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--steps", type=int, default=3975)
    p.add_argument("--seed", type=int, default=1217)
    p.add_argument("--warm", help="Pretrained two-stage reader with its matched optical encoder")
    p.add_argument("--lr", type=float, default=0.00045)
    p.add_argument(
        "--project",
        choices=["adaptive", "isotropic", "tangent", "push", "pull", "fixed", "slanted", "push_gated"],
        default="adaptive",
    )
    p.add_argument("--input", choices=["local", "long", "direct", "legacy"], default="long")
    p.add_argument("--visibility", type=float, default=0.01)
    p.add_argument("--angular", type=float, default=0.0, help="Supervise K16 inverse-depth moments")
    p.add_argument("--retrieval", type=float, default=0.007)
    p.add_argument("--depth", type=float, default=0.0)
    p.add_argument("--match", type=float, default=0.00035)
    fit(p.parse_args())
