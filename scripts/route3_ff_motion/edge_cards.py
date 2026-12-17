"""Focused untracked steps with analytical fractional sensor coverage.

Do not feed reference coverage to the renderer. A displaced, quantized
depth transition is the only geometric hint; the tracked subject occupies
a separate corner. All pinhole and reference images are in linear light
until their final sRGB quantization.
"""

import argparse
import itertools
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from torch.nn import functional as F

from route3_ff_motion.full_review import DEST
from route3_ff_motion.post_factors import simulator
from src.ff_disparity import RADIUS
from src.ff_edge_step import StepFilter, compact_proposals, isolated, proposals
from src.ff_motion import byte, srgb

POLICIES = (
    "points",
    "limited",
    "consensus",
    "conflict",
    "compact",
    "linked",
    "supported",
    "contour",
    "guarded",
)


class Ablation(StepFilter):
    """Include deliberately weaker policies only in the offline audit."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.integrate = mode in ("contour", "guarded")
        self.respect_coverage = mode == "guarded"

    def selection(self, alpha, prior, edited, nr, fr, coc):
        # Include original near geometry in the connectivity graph even at
        # pixels reassigned to the far side by the original colour rule.
        supported = prior > 0.5
        promoted = edited & (alpha > 0.5)
        eligible = promoted & (prior <= 0.1)
        front = supported | promoted
        if self.mode in {"points", "limited"}:
            pair = torch.stack((front, eligible)).cpu().numpy()
            drop = torch.as_tensor(isolated(*pair), device=alpha.device)
        elif self.mode == "consensus":
            # Vote on layer membership, not colour. Keep depth-supported fine
            # structure and coherent silhouette shifts even when only one side
            # is the near layer. The 7 px window matches the donor search band.
            votes = F.avg_pool2d(front.float()[None, None], 7, 1, 3, count_include_pad=False)
            drop = eligible & (votes[0, 0] < 0.5)
        elif self.mode == "compact":
            unstable = promoted & (prior <= 0.25)
            drop = torch.as_tensor(compact_proposals(unstable.cpu().numpy()), device=alpha.device)
        elif self.mode == "conflict":
            drop = eligible
        else:
            return proposals(alpha, prior, edited, nr, fr, coc, self.mode)
        if self.mode == "limited":
            # Diagnostic only. Depth errors can displace a true silhouette.
            nearby = F.max_pool2d(supported.float()[None, None], 3, 1, 1)[0, 0] > 0
            drop |= eligible & ~nearby & (nr.abs() <= 1.25) & (fr < -2)
        return drop


def card(slope, shift, material, phase):
    h, w = 160, 256
    y, x = np.mgrid[:h, :w].astype("f")
    offset = x - (104 + phase + slope * (y - 80))
    norm = np.hypot(1, slope)
    edge = offset / norm
    # The subpixel boundary in each pixel is integrated in the vertical
    # direction. Horizontal box coverage is an exact clipped linear ramp.
    grid = (np.arange(16) + 0.5) / 16 - 0.5
    a = np.mean([(0.5 - offset + slope * t).clip(0, 1) for t in grid], axis=0).astype("f")
    near = np.broadcast_to(np.array([0.65, 0.56, 0.51], "f"), (h, w, 3)).copy()
    back = np.broadcast_to(np.array([0.16, 0.12, 0.08], "f"), (h, w, 3)).copy()
    prior = (0.5 - (edge - shift) / 1.8).clip(0, 1)
    body = a.copy()
    if material == "texture":
        near += 0.04 * np.cos(0.57 * x + 1.2 * y)[..., None]
        back += 0.06 * np.sin(0.61 * x + 0.41 * y)[..., None]
    if material == "light":
        for p in (33, 80, 127):
            back += 0.56 * np.exp(-0.5 * ((edge - 3.25) ** 2 + (y - p) ** 2) / 1.35**2)[..., None]
    if material == "dark":
        back, near = near, back
    if material in ("wire", "missed"):
        # A real foreground wire and a detached speck are negative controls.
        wire = (1.25 - abs(edge - 3.25)).clip(0, 1) * (y < 102)
        wire = np.maximum(wire, ((abs(edge - 3) < 0.7) & (abs(y - 118) < 1)).astype("f"))
        a = np.maximum(a, wire)
        if material == "wire":
            prior = np.maximum(prior, (wire > 0.35).astype("f"))
    mask = (x - 228) ** 2 + (y - 84) ** 2 < 15**2
    a[mask] = 1
    prior[mask] = 1
    q = byte(0.56 - (8 / RADIUS) * (1 - prior)).astype("f") / 255
    # Independent area-integrated disk, fixed at 8 px. Quantize both
    # input control endpoints to the same 8-bit convention as the camera.
    r = RADIUS * (float(q[0, 0]) - float(q[0, -1]))
    ar = np.arange(-9, 10, dtype="f")
    t = (np.arange(16) + 0.5) / 16 - 0.5
    v = (ar[:, None] + t) ** 2
    kernel = ((v[:, None, :, None] + v[None, :, None, :]) <= r * r).mean((2, 3))
    blurred = cv2.filter2D(back, -1, kernel / kernel.sum())

    def assemble(bg):
        return byte(srgb(near * a[..., None] + (1 - a[..., None]) * bg))

    gt = assemble(blurred)
    valid = (y >= 16) & (y < h - 16)
    zones = dict(
        narrow=(abs(edge) <= 1.25) & valid,
        band=(abs(edge) <= 7) & valid,
        outer=(edge >= 2) & (edge < 7) & valid,
    )
    if material in ("wire", "missed"):
        zones["wire"] = (a > body) & valid
    return assemble(back), q, float(q[0, 0]), mask, gt, zones


def encoded(x):
    return (x.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()


def refine(net, inputs, conf, policy):
    record = Ablation(policy)
    outputs, x = net(*inputs, **conf, keep_input=True, keep_float=True, step_refiner=record)
    current = outputs["adaptive"][0].movedim(0, 2)
    proposal = record.composite(current, x[0, 9:12].movedim(0, 2))
    return encoded(current), encoded(proposal), record


def cards(net, root, policies):
    tests = []
    for slope, shift, material, phase in itertools.product(
        (0.28, 0.63, -0.74),
        (-2, -1, 0, 1, 2),
        ("flat", "dark", "texture", "light", "wire", "missed"),
        (0.1, 0.6),
    ):
        raw, q, focus, mask, truth, zones = card(slope, shift, material, phase)
        args = raw[:, :, ::-1].copy(), None, None, mask, q, focus
        kw = dict(strength=RADIUS, samples=32, scheme="split")
        outputs = {"current": net(*args, **kw)["adaptive"]}
        for method in policies:
            left, right, _ = refine(net, args, kw, method)
            outputs.update({method: left, method + "_mixed": right})

        def metric(region, outputs=outputs, truth=truth):
            return dict(
                pixels=int(region.sum()),
                sse={k: int(((y[region].astype("i") - truth[region]) ** 2).sum()) for k, y in outputs.items()},
            )

        tests.append(
            dict(
                slope=slope,
                shift=shift,
                material=material,
                phase=phase,
                scores={k: metric(r) for k, r in zones.items()},
            )
        )
        if slope == 0.63 and phase == 0.1 and shift in (-2, 0, 2):
            crop = np.s_[48:112, 67:143]
            path = root / f"{material}-{shift}.npz"
            with path.open("xb") as fp:
                np.savez_compressed(
                    fp, raw=raw[crop], truth=truth[crop], **{k: y[crop] for k, y in outputs.items()}
                )
        if len(tests) % 30 == 0:
            print("cards", len(tests), flush=True)
    return tests


def combine(tests, zone):
    values = [t["scores"][zone] for t in tests]
    n = sum(a["pixels"] for a in values)
    out = {}
    for method in values[0]["sse"]:
        amount = sum(a["sse"][method] for a in values)
        out[method] = 10 * np.log10(255**2 * n * 3 / amount) if amount else None
    return out


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policies", nargs="+", choices=POLICIES)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    start = time.monotonic()
    root = DEST / ("cards-" + "-".join(args.policies))
    root.mkdir()
    values = cards(simulator(("adaptive",)), root, args.policies)
    result = {}
    for item in ("all", "flat", "dark", "texture", "light", "wire", "missed"):
        tests = [t for t in values if item == "all" or t["material"] == item]
        result[item] = {z: combine(tests, z) for z in tests[0]["scores"]}
        if item == "all":
            result[item]["by_shift"] = {
                str(k): combine([v for v in tests if v["shift"] == k], "band") for k in (-2, -1, 0, 1, 2)
            }
        print(item, {k: round(v, 2) for k, v in result[item]["band"].items()})
    put(
        root / "scores.json",
        dict(seconds=time.monotonic() - start, count=len(values), summary=result, details=values),
    )


if __name__ == "__main__":
    main()
