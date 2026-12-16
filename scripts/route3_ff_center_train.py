"""Compare local versus global focus evidence with the same data and initialization."""

import argparse
import copy
import json
from time import monotonic

import numpy as np
import torch
from route3_ff_gate_train import OUT, cost, direct_loss, files, save_json, setup
from torch.utils.data import DataLoader, Dataset

from src.ff_radiance import CenterBlend, coefficient, scene_statistics

SEED = 2026121603


class DatasetView(Dataset):
    def __init__(self, samples, eligibility=False):
        self.eligibility = eligibility
        self.labels = []
        self.count = samples
        self.paths = files("train")
        self.context = []
        self.points = []
        for path in self.paths:
            a = np.load(path, mmap_mode="r")
            diff = abs(a[3:6, ::4, ::4].astype("f") - a[6:9, ::4, ::4]).mean(0)
            self.points.append(np.flatnonzero(diff > 0.02))
            # Use the original uncropped map for the scene statistics.
            data = torch.from_numpy(a[12:15].astype("f"))[None]
            self.context.append(scene_statistics(data)[0])
            if eligibility:
                pair = OUT / "pairs" / path.parent.name
                meta = json.loads((path.parent / "meta.json").read_text())
                control = next(m for m in meta if m["id"] == path.stem)
                fx = json.loads((pair / "meta.json").read_text())["fx"]
                self.labels.append(
                    (pair / "f030.npy", fx * 0.025 / control["stop"], 1.0 / control["target_focus"])
                )

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        rng = np.random.default_rng(SEED + index)
        i = rng.integers(len(self.paths))
        a = np.load(self.paths[i], mmap_mode="r")
        points = self.points[i]
        size = 112
        if len(points) and rng.random() < 0.7:
            y, x = np.clip(
                np.array(divmod(int(rng.choice(points)), 128)) * 4 - rng.integers(12, size - 12, 2),
                0,
                512 - size,
            )
        else:
            y, x = rng.integers(0, 513 - size, 2)
        crop = a[:, y : y + size, x : x + size]
        if self.eligibility:
            path, radius, inv_focus = self.labels[i]
            gt = np.load(path, mmap_mode="r")[20:23, y : y + size, x : x + size].astype("f")
            sharp = np.abs(gt[0] - inv_focus) * radius <= 1.0
            crop = np.concatenate((crop, np.stack([sharp, gt[2]]).astype("e")))
        return torch.from_numpy(np.rot90(crop, int(rng.integers(4)), (1, 2)).copy()), self.context[i]


@torch.no_grad()
def test(networks):
    stats = {}
    for path in files("validation"):
        data = torch.as_tensor(np.load(path), device="cuda", dtype=torch.float32)[None]
        x, y = data[:, :16], data[:, 16:]
        rear = cost(x[:, 3:6], y)
        pin = cost(x[:, 6:9], y)
        values = {"v3": rear, "pin": pin, "oracle": torch.minimum(rear, pin)}
        for name, model in networks.items():
            output, _ = model(x)
            values[name] = cost(output, y)
        group = stats.setdefault(path.stem.split("-", 1)[1], {"n": 0})
        group["n"] += 1
        for name, v in values.items():
            group[name] = group.get(name, 0.0) + float(v.mean())
    return {
        k: {m: float(-10 * np.log10(v / r["n"])) if m != "n" else v for m, v in r.items()}
        for k, r in stats.items()
    }


def supervised_sharpness(x, y, labels, logits, conditional):
    sharp = labels[:, :1]
    valid = labels[:, 1:]
    if conditional:
        sharp = sharp * coefficient(x[:, 3:6], x[:, 6:9], y)
    # Sharpness labels and RGB reconstruction targets never enter the network.
    w = valid * (0.01 + cost(x[:, 3:6], x[:, 6:9]).sqrt())
    error = torch.nn.functional.binary_cross_entropy_with_logits(logits, sharp, reduction="none")
    return (
        (w * error)[:, :, 10:-10, 10:-10].sum((1, 2, 3)) / w[:, :, 10:-10, 10:-10].sum((1, 2, 3)).clamp_min(1.0)
    ).mean()


def run(eligibility=False):
    setup(5)
    started = monotonic()
    steps = 2000
    batch = 12
    dest = OUT / ("sharp" if eligibility else "center")
    dest.mkdir(exist_ok=False)
    torch.manual_seed(SEED)
    train = DatasetView(steps * batch, eligibility)
    loader = DataLoader(train, batch_size=batch, num_workers=4, pin_memory=True)
    local = CenterBlend(eligibility).cuda().to(memory_format=torch.channels_last)
    global_model = copy.deepcopy(local)
    global_model.global_evidence = True
    models = (
        {"sharp": local, "conditional": global_model}
        if eligibility
        else {"local": local, "global": global_model}
    )
    ema = {k: copy.deepcopy(net).eval().requires_grad_(False) for k, net in models.items()}
    optimizer = torch.optim.AdamW([p for m in models.values() for p in m.parameters()], lr=0.001, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.0015, total_steps=steps, pct_start=0.07)
    history = []
    accum = torch.zeros(2, device="cuda")
    for step, (data, context) in enumerate(loader, 1):
        d = data.cuda(non_blocking=True).float()
        ctx = context.cuda(non_blocking=True)
        x, y = d[:, :16], d[:, 16:19]
        bases = torch.cat((x[:, 3:6], x[:, 6:9]), 1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = [m(x, ctx)[1] for m in models.values()]
        if eligibility:
            losses = torch.stack(
                [supervised_sharpness(x, y, d[:, 19:], l, j == 1) for j, l in enumerate(logits)]
            )
        else:
            losses = torch.stack([direct_loss(bases, l, y) for l in logits])
        losses.sum().backward()
        for m in models.values():
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            for key, m in models.items():
                torch._foreach_lerp_(
                    list(ema[key].parameters()), list(m.parameters()), max(0.02, 2 / (1 + step))
                )
            accum += losses.detach()
        if step % 100 == 0:
            row = {"step": step, "loss": (accum / 100).tolist(), "seconds": monotonic() - started}
            accum.zero_()
            if step == steps:
                for key, m in ema.items():
                    config = {
                        "objective": key,
                        "steps": steps,
                        "batch": batch,
                        "global_evidence": m.global_evidence,
                        "count": sum(p.numel() for p in m.parameters()),
                        "seed": SEED,
                    }
                    torch.save({"ema": m.state_dict(), "config": config}, dest / (key + ".pt"))
                row["validation"] = test(ema)
            history.append(row)
            print(row, flush=True)
            save_json(dest / "history.json", history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eligibility", action="store_true")
    run(parser.parse_args().eligibility)
