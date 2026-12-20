"""Post-hoc diagnostics on three failures of the original frozen stack.

Reconstruct on CPU using the same estimated layer parameters, but replace
the expensive splat by a matched reverse interpolation. Two true-layer
interventions below are upper diagnostics only and must not be reported as
ordinary model outputs. All labels are opened *after* the network passes.
"""

import json
import time

import cv2
import numpy as np
import torch
from route3_ff_optics.data import dump

from src.ff_ordered_query import LayerQuery, render_stack, transmittance, witnesses
from src.ff_quadrature import pupil

from .planes import ARCHIVE, WORK, inputs, ranks
from .project import register

# 1-based frame numbers are shown in the report. Here frame indices are 0-based.
DIAGNOSTICS = ((54, 15), (68, 24), (106, 15))


def truth(root, t):
    meta = json.loads((root / "metadata.json").read_text())["frames"][t]
    targets = [cv2.imread(str(root / p), -1) for p in meta["foreground_files"]]
    back = cv2.imread(str(root / "layers/background.png"))[64:-64, 64:-64]
    targets.append(cv2.cvtColor(back, cv2.COLOR_BGR2BGRA))
    layers = torch.tensor(np.stack(targets)).permute(0, 3, 1, 2).float() / 255.0
    image = cv2.imread(str(root / "gt_mpib_public_srgb" / f"{t:05}.png"))
    return layers[:, [2, 1, 0]], layers[:, 3:], torch.tensor(image).permute(2, 0, 1).flip(0).float() / 255.0


@torch.inference_mode()
def evaluate(model, n, t):
    from dataclasses import replace

    name = f"repro_{n:03d}"
    dest = WORK / "diagnosis" / f"{name}-{t:02d}.json"
    if dest.is_file():
        return
    x, q, focus, strength = inputs(name)
    which, d = ranks(q)
    visible = torch.tensor(which[t], dtype=torch.long)
    levels = torch.tensor(d[t])
    flow = np.asarray(json.loads((WORK / "tracks" / (name + ".json")).read_text())["translation"], "f")
    ids, m = register(t, len(which), flow)
    bank = witnesses(
        torch.tensor(x[ids]).permute(0, 3, 1, 2).float() / 255, torch.tensor(which[ids]), torch.tensor(m)
    )
    raw = torch.tensor(x[t]).permute(2, 0, 1).float() / 255.0
    original = model(raw, visible, levels, bank)
    protected = model(raw, visible, levels, bank, preserve=True)
    disk = pupil(32, 1.0, device="cpu", dtype=torch.float32, scheme="split")

    def simulate(scene):
        return render_stack(
            scene,
            levels,
            levels.new_tensor(focus[t]),
            levels.new_tensor(strength),
            disk,
            method="pull",
            chunk=4,
        )

    primary = simulate(original)
    safe = simulate(protected)
    color, alpha, gt = truth(ARCHIVE / name, t)
    behind = visible[None, None] < torch.arange(len(levels))[:, None, None, None]
    hidden_color = torch.where(behind, color, protected.colors)
    hidden_alpha = torch.where(behind, alpha, protected.alpha)
    outputs = {
        "original": primary,
        "protected": safe,
        "hidden_color": simulate(replace(protected, colors=hidden_color)),
        "hidden_occupancy": simulate(replace(protected, alpha=hidden_alpha)),
        "hidden_all": simulate(replace(protected, colors=hidden_color, alpha=hidden_alpha)),
        "all_truth": simulate(replace(protected, colors=color, alpha=alpha)),
    }

    def psnr(y):
        return float(-10 * torch.log10((y - gt).square().mean()))

    behind_weights = transmittance(behind * alpha) * behind * alpha

    # Reconstruct the 2D appearance just behind the measured layer on the
    # central ray. Use only the near 24 px boundary of opaque foreground.
    def appearance(scene):
        weight = transmittance(scene.alpha * behind) * behind * scene.alpha
        return (weight * scene.colors).sum(0)

    estimated = appearance(original)
    changed = appearance(protected)
    reference = (behind_weights * color).sum(0)
    top = which[t] == 0
    edge = cv2.erode(top.astype("uint8"), np.ones((49, 49), "uint8")) == 0
    edge[:24] = edge[-24:] = True
    edge[:, :24] = edge[:, -24:] = True
    area = torch.from_numpy(top & edge) & (alpha[0, 0] >= 0.98)
    saturation = ((raw == 0) | (raw == 1)).any(0)

    def info(mask):
        count = int(mask.sum())
        if not count:
            return None
        w = behind_weights[:, :, mask]
        correct = (bank[:, :, :3][:, :, :, mask] - color[:, None, :, mask]).square().mean(
            2, keepdim=True
        ) < 0.05**2
        covered = ((bank[:, :, 3:4, :][:, :, :, mask] > 0.98) & correct).any(1)
        return {
            "n": count,
            "original_mae": float(abs(estimated - reference)[:, mask].mean()),
            "revised_mae": float(abs(changed - reference)[:, mask].mean()),
            "opacity_change": float((protected.alpha - original.alpha).sum(0)[:, mask].mean()),
            "good_source": float((w * covered).sum() / w.sum().clamp_min(1.0)),
        }

    log = {
        "code": name,
        "frame": t + 1,
        "arm": "reverse bilinear CPU diagnostic",
        "sources": [i + 1 for i in ids],
        "full": {k: psnr(v) for k, v in outputs.items()},
        "saturated": info(area & saturation),
        "unsaturated": info(area & ~saturation),
    }
    dump(dest, log)
    print(log, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    start = time.monotonic()
    model = LayerQuery().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(
        torch.load(WORK / "weights/ordered/ema.pt", map_location="cpu", weights_only=True)
    )
    for n, j in DIAGNOSTICS:
        evaluate(model, n, j)
    print(time.monotonic() - start)
