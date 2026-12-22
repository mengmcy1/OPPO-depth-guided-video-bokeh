"""Isolated camera supervision, persistence and imperfect registration tests.

Three seeds, four foreground types, 25 time points. Explicitly supplies the
true layered geometry and translation, never the hidden RGB, to the main
controlled arms. Evaluate newly revealed colors with an independent pupil.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_hidden_transport import (
    backward_inputs,
    carry,
    fill_from_history,
    hidden_rgb,
    translate,
)
from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_sparse_pupil import assemble, compose, directions
from src.ff_video_io import dump

from .stats import db, paired, read
from .visibility_cards import SEEDS, H, W, geometry, reference, tensor, texture

N = 25
SHAPES = (0, 1, 2, 3)


def translate_map(x, delta):
    return torch.roll(x, (int(delta[1]), int(delta[0])), (-2, -1))


def movie(seed, k):
    rng = np.random.default_rng(seed * 100 + k)
    alpha = tensor(geometry(rng, k)[0]).float()
    fg = tensor(texture(rng, k)).permute(2, 0, 1)
    bg = tensor(texture(rng, k + 1)).permute(2, 0, 1)
    seq = []
    for i in range(N):
        # A static scene with lateral camera motion. Near travel has twice
        # the amplitude of far travel. Common stabilization is irrelevant.
        angle = i / (N - 1) * np.pi * 2 + 0.45
        far = np.rint([5 * np.sin(angle), 2 * np.cos(2 * angle)]).astype(int)
        near = 2 * far
        a = translate_map(alpha, near)
        f, b = translate_map(fg, near), translate_map(bg, far)
        raw = a * f + (1.0 - a) * b
        seq.append((raw, a, near, far, b))
    return seq


def local_plate(raw, alpha):
    # No hidden colors. Use the closest visible far-side support averaged
    # over a five-pixel sensor neighborhood.
    clean = alpha < 0.01
    mass = F_pool(clean.float()[None])
    color = F_pool(raw * clean) / mass.clamp_min(1.0e-5)
    _, labels = cv2.distanceTransformWithLabels(
        (~clean).cpu().numpy().astype("uint8"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    lookup = np.zeros(int(labels.max()) + 1, dtype="int64")
    lookup[labels[clean.cpu().numpy()]] = np.flatnonzero(clean.cpu().numpy())
    return color.flatten(1)[:, tensor(lookup[labels])]


def F_pool(x):
    return torch.nn.functional.avg_pool2d(x, 5, 1, 2, count_include_pad=False)


def update(seq, j, bank, plate, ids, offset_noise):
    row = seq[j]
    dn = tensor(np.stack([seq[i][2] - row[2] for i in ids])).float()
    df = tensor(np.stack([seq[i][3] - row[3] for i in ids])).float()
    if offset_noise:
        # Deterministic wrong registration, identical RGB observations.
        phase = torch.arange(len(ids), device=dn.device, dtype=dn.dtype) + j
        df = df + torch.stack((phase.cos(), phase.sin()), 1) * offset_noise
    points, offsets = translate(dn, df, 1.0, 0.0)
    views = torch.stack([seq[k][0].permute(1, 2, 0) for k in ids])
    reliable = views.new_zeros(views.shape[:3])
    reliable[:, 12:-12, 12:-12] = 1.0
    adjusted, mass, check = backward_inputs(bank, points, offsets, views, reliable)
    return hidden_rgb(bank, plate, adjusted, mass), mass, check


def direct(seq, j, ids, plate):
    # Equal-input non-gradient control, using the two apparent motions.
    ref = seq[j]
    acc = plate.new_zeros(plate.shape)
    count = plate.new_zeros(plate.shape[1:])
    for i in ids:
        shift = ref[3] - seq[i][3]
        visible = translate_map(1.0 - seq[i][1], shift)
        acc += translate_map(seq[i][0], shift) * visible
        count += visible
    return (acc + 0.15 * plate) / (count + 0.15), count


def stats(im, ref, mask):
    return [
        float(mask.sum()),
        float((((display(im) - display(ref)) ** 2).mean(-1) * mask).sum(dtype=torch.float64)),
    ]


@torch.no_grad()
def evaluate(seed, k, unit, samples):
    seq = movie(seed, k)
    amp = 8.0
    table = []
    prev = None
    history = None
    for t, (raw, a, near, far, truth) in enumerate(seq):
        use = [i for i in (t - 7, t - 3, t + 3, t + 7) if 0 <= i < N]
        plate = local_plate(raw, a)
        top, bottom = torch.ones_like(a), torch.zeros_like(a)
        bank = assemble(top, bottom, a, raw, plate, a, 10.0, directions(unit))
        active = bank.second & (a > 0)
        backflow = tensor(seq[max(0, t - 1)][3] - far).float()
        history = carry(history, raw, bottom, a < 0.01, active, backflow)
        prior, w = fill_from_history(history, plate, a)
        short, _ = fill_from_history(history, plate, a, maximum_age=1.01)
        refined, mass, report = update(seq, t, bank, plate, use, 0.0)
        wrong, _, _ = update(seq, t, bank, plate, use, 2.0)
        sample, count = direct(seq, t, use, plate)
        # Use memory only when the instantaneous measured cameras could
        # not reveal the far Gaussian.
        combined = torch.where(mass[None] > 0, refined, prior)
        direct_memory = torch.where(count[None] > 0, sample, prior)
        alternatives = dict(
            local=plate,
            previous=short,
            memory=prior,
            gradient=refined,
            direct=sample,
            offset2=wrong,
            both=combined,
            direct_memory=direct_memory,
            known=truth,
        )
        # Evaluate only an aperture never used for the residual update.
        views = compose(bank, alternatives, unit, amp, 0.55, compare=False)
        layers = [torch.cat((raw * a, a[None])), torch.cat((truth, top[None]))]
        expected = reference(layers, (1.0, 0.0), samples * amp, 0.55)
        # Fraction seen through the lens, exactly on the same far material
        # points. Exclude the out-of-frame area and all wrap boundaries.
        valid = top.new_zeros(a.shape)
        valid[22:-22, 22:-22] = 1.0
        uv = samples * amp
        from src.ff_optical_gs import pull_views

        visible = 1.0 - pull_views(a[None], top, uv, uv.new_zeros(len(uv)))[:, 0].mean(0)
        weight = visible * a * valid
        band = (
            torch.nn.functional.max_pool2d(a[None, None], 17, 1, 8)[0, 0]
            - (-torch.nn.functional.max_pool2d(-a[None, None], 17, 1, 8)[0, 0])
        ) * valid
        row = dict(
            j=t,
            gradient=report,
            n=float(weight.sum()),
            observed=float((weight * (mass > 0)).sum()),
            history=float((weight * (w > 0)).sum()),
            additional=float((weight * ((mass == 0) & (w > 0))).sum()),
            extra=int(bank.allocated),
            arms={},
        )
        err = {name: display(x) - display(expected) for name, x in views.items()}
        for name, out in views.items():
            alpha = alternatives[name].permute(1, 2, 0)
            rm = (
                [0.0, 0.0]
                if prev is None
                else [float(band.sum()), float(((err[name] - prev[name]).abs().mean(-1) * band).sum())]
            )
            row["arms"][name] = dict(
                edge=stats(out, expected, band),
                all=stats(out, expected, valid),
                hidden=stats(alpha, truth.permute(1, 2, 0), weight),
                rm=rm,
            )
        prev = err
        table.append(row)
    return table


def summary(rows):
    def total(key):
        return sum(r[key] for r in rows)

    result = {k: total(k) / total("n") for k in ("observed", "history", "additional")}
    result["active_points_ratio"] = total("extra") / (len(rows) * H * W)
    result["input_loss"] = {
        m: sum(s["gradient"][m] * s["gradient"]["valid"] for s in rows)
        / sum(s["gradient"]["valid"] for s in rows)
        for m in ("initial", "updated")
    }
    for method in rows[0]["arms"]:
        result[method] = {}
        for field in ("edge", "all", "hidden", "rm"):
            n, e = np.sum([r["arms"][method][field] for r in rows], axis=0)
            result[method][field] = db(n, e) if field != "rm" else float(e / n)
    return result


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    unit = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    truth = pupil(128, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    rows = []
    per = []
    start = time.monotonic()
    for seed in SEEDS:
        for k in SHAPES:
            path = args.out / f"{seed}-{k}.json"
            if not path.exists():
                dump(path, evaluate(seed, k, unit, truth))
            data = read(path)
            if "direct_memory" not in data[0]["arms"]:
                raise ValueError("Use a new output directory for the additional control")
            rows += data
            per.append(summary(data))
            print(seed, k, round(time.monotonic() - start, 1), flush=True)
    result = summary(rows)
    result["edge_gain_vs_local"] = {
        m: paired([s[m]["edge"] for s in per], [s["local"]["edge"] for s in per], bootstrap=True)
        for m in rows[0]["arms"]
    }
    dump(args.out / "summary.json", result)
    print(result["local"], result["gradient"], result["memory"], result["both"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
