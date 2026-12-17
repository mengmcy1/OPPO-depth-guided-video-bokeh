"""Independent reference for a moving occluding strip and a moving subject.

At a fixed pupil location the back is static. Shutter-averaging the subject
is exact outside the swept post. Inside the post's support, retain the
covariance between instantaneous transmittance and what is behind it.
"""

import math

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from torch.nn import functional as F

from route3_ff_motion.moving_source import CODES, DEST, expose_frame, planes
from route3_ff_motion.rack_probe import colors, ground_truth, resize
from route3_ff_motion.rack_stress import assets


def shutter(scene, j, t, *, samples=256, substeps=1, native=False):
    raw, (fg, post, motion, visibility, cx) = expose_frame(scene, j, components=True, substeps=substeps)
    row, (_, plate, _), _, _ = scene
    h, w = plate.shape[:2]
    strip = slice(cx - 48, cx + 48)
    n = len(motion)
    assert samples % 2 == 0 and 0 <= t <= 1
    k = row["k"]
    focus = k * t
    near = focus + row["ro"]
    # Ensure that both the shifted strip and all subject samples it covers fit.
    amplitude = np.max(abs(np.nonzero(post[..., 3] > 0)[1] - cx))
    assert amplitude + near + focus + 2 < 48

    def chw(v):
        return torch.as_tensor(v, device="cuda").permute(2, 0, 1).contiguous()

    subject = chw(fg)
    bg = chw(plate)
    middle = chw(np.concatenate(motion, -1))
    top = chw(np.dstack([post[:, cx - 64 : cx + 64, :3], visibility.transpose(1, 2, 0)]))
    y, x = torch.meshgrid(torch.arange(h, device="cuda"), torch.arange(w, device="cuda"), indexing="ij")
    sensor = torch.stack((x, y), -1).float()
    crop = sensor[:, 16:112]
    q = torch.arange(samples // 2, dtype=torch.float64, device="cuda")
    theta = q * (math.pi * (3 - math.sqrt(5)))
    r = ((q + 0.5) / (samples // 2)).sqrt()
    vectors = torch.stack((r * theta.cos(), r * theta.sin()), -1).float()
    pupil = torch.stack((vectors, -vectors), dim=1).reshape(-1, 1, 1, 2)
    total = torch.zeros_like(bg)
    worst = bg.new_zeros(())
    covariance = torch.zeros_like(bg[:, :, strip])

    def lookup(a, site, delta, u):
        if delta == 0 and a.shape[2] == site.shape[1]:
            return a[None].expand(len(u), -1, -1, -1)
        uv = (site + u * delta) * a.new_tensor([2 / (a.shape[2] - 1), 2 / (a.shape[1] - 1)]) - 1
        return F.grid_sample(a[None].expand(len(u), -1, -1, -1), uv, align_corners=True, padding_mode="border")

    for u in pupil.split(8):
        front = lookup(subject, sensor, focus, u)
        last = lookup(bg, sensor, focus - k, u)
        image = front[:, :3] + (1 - front[:, 3:]) * last
        f = lookup(middle, crop, focus, u).unflatten(1, (n, 4))
        z = lookup(top, crop, near, u)
        current = f[:, :, :3] + (1 - f[:, :, 3:]) * last[:, None, :, :, strip]
        wide = image[:, :, :, strip]
        worst = torch.maximum(worst, (current.mean(1) - wide).abs().max())
        exact = z[:, :3] + ((1 - z[:, 3:, None]) * current).mean(1)
        independent = z[:, :3] + (1 - z[:, 3:].mean(1, keepdim=True)) * wide
        covariance += (exact - independent).sum(0)
        image[:, :, :, strip] = exact
        total += image.sum(0)
    if float(worst) > 0.0002:
        raise ValueError(f"Mismatch in exposure coordinates: {float(worst)}")
    correlated = total / samples
    gold = colors(correlated.permute(1, 2, 0))
    if not native:
        gold = resize(gold)
    correlated[:, :, strip] -= covariance / samples
    uncoupled = colors(correlated.permute(1, 2, 0))
    if not native:
        uncoupled = resize(uncoupled)
    return raw, gold, fg[..., 3], post, uncoupled, float(worst)


@torch.inference_mode()
def validate():
    case = CODES[0]
    static = planes(case, stationary=True)
    row, old = assets("thin-" + case[-2:])
    checks = []
    for j, t in ((0, 0.0), (5, 0.5), (10, 1.0)):
        a, b, _, _, _, error = shutter(static, j, t)
        original, y, _ = ground_truth(row, old, j, t)
        diffs = []
        for im, test in ((a, original), (b, y)):
            v = abs(im.astype("f") - test)
            assert v.max() <= 1 and np.sqrt((v * v).mean()) < 0.05
            diffs.append([float(np.sqrt((v * v).mean())), int(v.max())])
        checks.append(dict(frame=j + 1, rmse_max=diffs, internal=error))
    scene = planes(case)
    _, coarse, _, _, _, _ = shutter(scene, 5, 0.5)
    _, normal, _, _, _, _ = shutter(scene, 5, 0.5, samples=512, substeps=3)
    delta = abs(coarse.astype("f") - normal)
    rms = float(np.sqrt((delta**2).mean()))
    assert rms < 1.0
    result = dict(
        still=checks,
        refinement=dict(rms=rms, p999=float(np.quantile(delta, 0.999)), maximum=float(delta.max())),
    )
    put(DEST / "reference.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    validate()
