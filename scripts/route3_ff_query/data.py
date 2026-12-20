"""Shared split, crop and sensor conventions for the optical Query experiments."""

import json

import numpy as np
import torch
from route3_ff_optics.data import DATA, OUT, split, srgb
from route3_ff_optics.evaluate import load_model

from src.ff_query_surfaces import Witness

from .inputs import DEST, save


def target_cache():
    for i, name in enumerate(split()[0]):
        path = DEST / "teacher" / (name + ".npy")
        if path.exists():
            continue
        with np.load(DATA / "units/training" / name / "labels/f030-peeled-color.npz") as z:
            save(path, srgb(z["rgb_linear"]))
        if i % 40 == 0:
            print(i, name, flush=True)


def initial(seed, operator):
    if operator not in ("adaptive", "push", "fixed"):
        raise ValueError(operator)
    if seed == 1217:
        return {"adaptive": "balanced/adaptive", "push": "mild/push", "fixed": "mild/fixed"}[operator]
    if seed == 17 and operator != "fixed":
        return f"mild17/{operator}"
    raise ValueError((seed, operator))


def load_base(seed=1217, operator="adaptive"):
    root, arm = initial(seed, operator).split("/")
    return load_model(OUT / root, arm).requires_grad_(False)


def crop_numpy(a, crop):
    y, x, n, aug = crop
    a = a[..., y : y + n, x : x + n, :]
    if aug & 1:
        a = np.flip(a, -3)
    if aug & 2:
        a = np.flip(a, -2)
    if aug & 4:
        a = a.swapaxes(-3, -2)
    return a


def local(x):
    """Eight valid-only slots from the target, trained with identical capacity."""
    values = []
    for dy, dx in [(i * s, j * s) for i, j in [(0, 1), (0, -1), (1, 0), (-1, 0)] for s in [3, 9]]:
        t = x[:, :4].roll((dy, dx), (-2, -1))
        conf = torch.full_like(x[:, :1], 255)
        if dy:
            conf[:, :, slice(None, dy) if dy > 0 else slice(dy, None)] = 0
        if dx:
            conf[:, :, :, slice(None, dx) if dx > 0 else slice(dx, None)] = 0
        values.append(torch.cat([t, t[:, 3:4], conf, conf, conf, torch.zeros_like(conf), conf], 1))
    return torch.stack(values, 1)


def bank_view(bank, kind):
    """[n,views,types,fields,h,w] -> [n,slots,fields,h,w]."""
    if kind == "all":
        return bank.flatten(1, 2)
    v = [0, 1, 4, 5] if bank.shape[1] == 6 else list(range(bank.shape[1]))
    if kind == "direct":
        return bank[:, v, :1].expand(-1, -1, 2, -1, -1, -1).flatten(1, 2)
    if kind == "short":
        return bank[:, :, 1:][:, [1, 2, 3, 4]].flatten(1, 2)
    if kind == "long":
        return bank[:, v, 1:].flatten(1, 2)
    if kind == "full":
        return bank[:, :, 1:].flatten(1, 2)
    raise ValueError(kind)


def load_bank(name, crop, x, kind, *, folder="source"):
    if kind == "local":
        return local(x)
    if kind == "union":
        if folder != "source":
            raise ValueError("Only the VDA experiment has both measured source banks")
        # Test whether the new long-window reader and the earlier short/long
        # flow banks cover different parts of the same occluded surface.
        chunks = [load_bank(name, crop, x, k) for k in ("long", "legacy")]
        return torch.cat(chunks, dim=1)
    if kind == "legacy":
        short = np.load(OUT / "batch" / name / "x.npy", mmap_mode="r")[:, :, 5:]
        long = np.load(OUT / "context" / (name + ".npy"), mmap_mode="r")
        bank = np.concatenate([crop_numpy(a, crop) for a in (short, long)], -1)
        t = (
            torch.as_tensor(bank.copy(), device=x.device)
            .reshape(1, *bank.shape[:2], 8, 5)
            .permute(0, 3, 4, 1, 2)
        )
        z = t[:, :, 3:4]
        c = t[:, :, 4:5]
        return torch.cat([t[:, :, :4], z, c, c, c, 255 - c, c], 2)
    raw = np.load(DEST / folder / (name + ".npy"), mmap_mode="r")
    # Keep all branch bytes of the crop contiguous before uploading.
    u = crop_numpy(raw.reshape(len(raw), *raw.shape[1:3], -1), crop)
    t = torch.as_tensor(u.copy(), device=x.device).unflatten(-1, (3, 10)).permute(0, 3, 4, 1, 2)
    return bank_view(t[None], kind)


def ablate(bank, kind, x):
    if not kind:
        return bank
    if kind == "rolled":
        return bank.roll(x.shape[-1] // 2, -1)
    bank = bank.clone()
    if kind == "shuffle":
        bank[:, :, :3] = bank[:, :, :3].roll(x.shape[-1] // 2, -1)
    elif kind == "self":
        bank[:, :, :3] = x[:, None, :3]
    elif kind == "null":
        bank[:, :, 5] = 0
    else:
        raise ValueError(kind)
    return bank


def targets(name, crop, x):
    y = np.load(DEST / "teacher" / (name + ".npy"), mmap_mode="r")
    return torch.as_tensor(crop_numpy(y, crop).copy(), device=x.device).permute(2, 0, 1)[None].float() / 255


def load_trained(key):
    root = DEST / "weights" / key
    cfg = json.loads((root / "config.json").read_text())
    net = Witness(
        update=cfg["update"], allow_far=cfg["allow_far"], reducer=cfg.get("reducer", "learned")
    ).to("cuda", memory_format=torch.channels_last)
    net.load_state_dict(torch.load(root / "ema.pt", map_location="cpu", weights_only=True))
    return net.eval(), cfg


if __name__ == "__main__":
    target_cache()
