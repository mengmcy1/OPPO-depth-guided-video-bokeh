"""Evaluate actual candidate colours. Held-out labels never set a threshold in the decoder."""

import numpy as np

from route3_ff_optics.data import DATA, OUT, dump, split


def candidate_errors(obs, area, reference):
    choices = obs[area].reshape(len(reference), -1, 5)
    err = ((choices[:, :, :3].astype("f") / 255 - reference[:, None]) ** 2).mean(2)
    err[choices[:, :, -1] == 0] = 1.0
    return err.min(1)


def availability(name):
    path = OUT / "batch" / name
    x = np.load(path / "x.npy", mmap_mode="r")
    long = np.load(OUT / "context" / (name + ".npy"), mmap_mode="r")
    with np.load(DATA / "units/training" / name / "labels/f030-peeled-color.npz") as d:
        target = d["rgb_linear"].astype("f").clip(0, 1)
    alpha, z, b, band = np.load(path / "labels.npy").astype("f").transpose(2, 0, 1)
    area = (alpha > 0.98) & (b > 0) & (b < 0.97 * z) & (band > 0)
    truth = np.where(target > 0.0031308, 1.055 * target ** (1 / 2.4) - 0.055, target * 12.92)[area]
    if not area.any():
        raise ValueError(name)
    short = candidate_errors(x[:, :, 5:], area, truth)
    wide = candidate_errors(long, area, truth)
    arms = {"short": short, "long": wide, "both": np.minimum(short, wide)}
    return {
        "scene": name,
        "n": int(area.sum()),
        "sse": {k: float(v.sum(dtype="d")) for k, v in arms.items()},
        "close": {k: [int((v < r * r).sum()) for r in [0.02, 0.05, 0.10]] for k, v in arms.items()},
    }


if __name__ == "__main__":
    rows = [availability(n) for n in split()[1]]
    count = sum(r["n"] for r in rows)
    table = {}
    for key in ("short", "long", "both"):
        table[key] = {
            "pixel_fraction": (np.sum([r["close"][key] for r in rows], 0) / count).tolist(),
            "db": float(10 * np.log10(count / sum(r["sse"][key] for r in rows))),
        }
    print(count, table)
    dump(
        OUT / "context/availability.json",
        {"n": count, "rmse": [0.02, 0.05, 0.10], "summary": table, "rows": rows},
    )


def hidden_loss(name, crop, pred, batch):
    """Training-only target colour on the reliable peeled side of opaque anchors."""
    import torch

    from src.ff_optical_gs import display

    a, b, size, aug = crop
    with np.load(DATA / "units/training" / name / "labels/f030-peeled-color.npz") as z:
        color = z["rgb_linear"][a : a + size, b : b + size]
    if aug & 1:
        color = color[::-1]
    if aug & 2:
        color = color[:, ::-1]
    if aug & 4:
        color = color.transpose(1, 0, 2)
    truth = torch.as_tensor(color.copy(), device=pred.bg.device, dtype=torch.float32).permute(2, 0, 1)
    alpha, z0, z1, edge = batch[1]
    valid = ((alpha > 0.98) & (z0 > 0) & (z1 > 0) & (z1 < 0.97 * z0)).float()
    weight = valid * (0.1 + 0.9 * edge)
    diff = display(pred.background()[0]) - display(truth)
    penalty = (diff.abs() + diff.square()).mean(0)
    return (penalty * weight).sum() / weight.sum().clamp_min(64.0)
