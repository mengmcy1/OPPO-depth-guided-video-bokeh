"""Off-axis disparity labels for training and diagnosis only.

Use only the original K16 rays of the B training partition at f030, with
the same crop and sensor-plane transforms as the optical loss. Process
each training example independently. No label enters an inference feature.
"""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from route3_ff_optics.data import DATA, split

from src.aperture_renderer import aperture_disk

from .inputs import DEST, save


def cache(name):
    output = DEST / "ray-depth" / (name + ".npy")
    if output.exists():
        return
    root = DATA / "units/training" / name / "labels"
    items = []
    targets = aperture_disk(16, 0.025 / 1.4, device="cpu", dtype=torch.float64).numpy()
    for k in range(2):
        with np.load(root / f"f030-focus{k}-K16.npz") as z:
            np.testing.assert_allclose(z["aperture_xy"], targets, atol=1.0e-7)
            depth = z["depth_axial_m"]
            valid = z["known"] & ~z["dynamic_occlusion"] & np.isfinite(depth) & (depth > 0.05)
            items.append(np.where(valid, depth, 0.0).astype("f2"))
    result = np.stack(items)
    if result.shape != (2, 16, 512, 512) or not (result > 0).any():
        raise ValueError(name)
    save(output, result)


def ray_depth(name, crop=None, indices=None, device="cuda"):
    src = np.load(DEST / "ray-depth" / (name + ".npy"), mmap_mode="r")
    y, x, size, aug = crop or (0, 0, 512, 0)
    a = src[:, :, y : y + size, x : x + size]
    if indices is not None:
        a = a[:, indices]
    if aug & 1:
        a = a[:, :, ::-1]
    if aug & 2:
        a = a[:, :, :, ::-1]
    if aug & 4:
        a = a.swapaxes(2, 3)
    return torch.as_tensor(a.copy(), device=device).float()


def disparity_loss(pred, depth, importance, settings, bias, lens):
    """Compare CoCs in sensor pixels, including pairs across the aperture.

    For the same requested focus, signed CoC error is lens * (rho - rho_gt).
    The error of a diametrically opposed difference also cancels a common
    additive bias. The first half of the K samples must oppose the second.
    """
    if pred.shape != depth.shape or len(pred) != 2 or pred.shape[1] % 2:
        raise ValueError(pred.shape)
    error = pred * settings[0, 1] + bias - float(lens) / depth.clamp_min(0.05)
    w = importance * (depth > 0)

    def robust(v, weight):
        # Ignore the training crop border only. Evaluation uses the full image.
        sl = (..., slice(20, -20), slice(20, -20))
        a = v[sl]
        u = weight[sl]
        return ((torch.sqrt(0.01 + a.square()) - 0.1) * u).sum() / u.sum().clamp_min(1.0)

    left, right = error.chunk(2, 1)
    a, b = w.chunk(2, 1)
    return robust(error, w) + 0.5 * robust(left - right, torch.minimum(a, b))


def angular_score(scene, mode, name, batch, lens):
    """Score calibrated moment errors, foreground coverage and signed changes.

    Do not count a ray whose hit identity or depth was unknown. The two
    halves of the aperture pattern are ordered antipodal pairs.
    """
    from route3_ff_optics.visibility import rays

    from src.ff_query_surfaces import aperture_fields

    points, front, labels = rays(name)
    settings = batch[3][[0, 2]]
    depth = ray_depth(name)
    valid = labels.bool() & (depth > 0)
    truth = float(lens) / depth.clamp_min(0.05)
    pred = aperture_fields(scene, settings, points, base_mode=mode)
    estimate = pred[:, :, 0] * settings[0, 1] + batch[4]
    if not torch.isfinite(pred).all():
        raise ValueError(("Nonfinite field", name))
    edge = batch[1][3] > 0

    def err(predicted, real, region):
        residual = predicted - real
        return {
            "n": int(region.sum()),
            "abs": float((residual.abs() * region).sum(dtype=torch.float64)),
            "signed": float((residual * region).sum(dtype=torch.float64)),
        }

    result = []
    for i in range(2):
        truth_diff = truth[i, :8] - truth[i, 8:]
        pred_diff = estimate[i, :8] - estimate[i, 8:]
        matched = valid[i, :8] & valid[i, 8:]
        switched = matched & (truth_diff.abs() > 1.0)
        active = valid[i] & edge
        result.append(
            {
                "all": err(estimate[i], truth[i], valid[i]),
                "edge": err(estimate[i], truth[i], active),
                "edge_coverage": err(pred[i, :, 1], front[i], active),
                "opposed": err(pred_diff, truth_diff, matched & edge),
                "switched": err(pred_diff, truth_diff, switched),
                "wrong_order": int(((pred_diff * truth_diff <= 0) & switched).sum()),
                "sign_control": err(-pred_diff, truth_diff, switched),
            }
        )
    return result


def aggregate(rows, key):
    # Compute separately for the two focus settings, never sum ray counts
    # with the RGB pixel count.
    scores = {}
    for focus, k in enumerate(("near", "far")):
        terms = [r["results"][key]["directions"][focus] for r in rows]
        s = {}
        for zone in ("all", "edge", "edge_coverage", "opposed", "switched", "sign_control"):
            n = sum(v[zone]["n"] for v in terms)
            s[zone] = {
                "n": n,
                **{op: sum(v[zone][op] for v in terms) / n if n else None for op in ("abs", "signed")},
            }
        n = s["switched"]["n"]
        s["wrong_order"] = sum(row["wrong_order"] for row in terms) / n if n else None
        scores[k] = s
    return scores


if __name__ == "__main__":
    t = time.monotonic()
    train, dev = split()
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(cache, train + dev)):
            if (i + 1) % 25 == 0:
                print(i + 1, round(time.monotonic() - t, 2), flush=True)
    print(len(train), len(dev), time.monotonic() - t)
