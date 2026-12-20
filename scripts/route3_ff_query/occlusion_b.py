"""B f/1.4 internal hold-out. Keep the image metric separate from ray attribution."""

import argparse
import time
from itertools import combinations
from math import factorial

import cv2
import numpy as np
import torch
from route3_ff_optics.data import DATA, dump, split
from route3_ff_optics.train import Data

from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_query_surfaces import render

from .inputs import DEST
from .occlusion import ROOT, breaks, measurements, regions, spread
from .pupil_capture import FRAMES
from .pupil_eval import labels, render_views
from .static import Arms
from .stats import read

HERE = ROOT / "B"
METHODS = {
    1217: {
        "off": "base",
        "on": "coherent",
        "local": "local_joint",
        "mute": "coherent:color",
        "shuffle": "coherent:shuffle",
        "push": "push_joint",
    },
    17: {
        "off": "base17",
        "on": "coherent17",
        "local": "local17",
        "mute": "coherent17:color",
        "shuffle": "coherent17:shuffle",
        "push": "push17",
    },
}
LIGHTS = ("recover", "foreground", "rest")


def partition(change, protected):
    if change.dtype != torch.bool or protected.dtype != torch.bool or change.shape != protected.shape:
        raise ValueError("Use matched Boolean aperture masks")
    if (change & protected).any():
        raise ValueError("Overlapping groups")
    return change, protected, ~(change | protected)


def attribute(before, after, gt, groups, support):
    """Symmetric allocation of the *integrated* SSE difference over three ray groups.

    Replace complete linear RGB rays, always using the original normalization.
    Only the scores of hybrids require the reference masks. The actual rendered
    images at the two endpoints are never subject to a GT-dependent replacement.
    """
    if before.shape != after.shape or before.shape != gt.shape or before.ndim != 4:
        raise ValueError("Expected [rays,RGB,H,W] under a shared camera")
    start = before.mean(0)
    target = display(gt.mean(0))
    residual = after - before
    parts = [(residual * v[:, None]).mean(0) for v in groups]
    n = len(parts)
    masks = torch.stack([x.float() for x in support.values()])

    def measure(linear):
        loss = (display(linear) - target).square().mean(0)
        return (loss[None] * masks).sum((1, 2), dtype=torch.float64)

    scores = {}
    for mask in range(1 << n):
        exposure = start
        for j, val in enumerate(parts):
            if mask & (1 << j):
                exposure = exposure + val
        scores[mask] = measure(exposure)
    terminal = (1 << n) - 1
    torch.testing.assert_close(scores[terminal], measure(after.mean(0)), rtol=2e-5, atol=1e-5)
    values = []
    for j in range(n):
        total = 0.0
        for count in range(n):
            wt = factorial(count) * factorial(n - count - 1) / factorial(n)
            for subset in combinations([k for k in range(n) if k != j], count):
                code = sum(1 << k for k in subset)
                total += wt * (scores[code] - scores[code | (1 << j)])
        values.append(total)
    torch.testing.assert_close(sum(values), scores[0] - scores[terminal], rtol=1e-8, atol=1e-8)
    scores = torch.stack([scores[0], scores[terminal], *values], 1).cpu().tolist()
    keys = ["before", "after", *LIGHTS]
    return {k: dict(zip(keys, v, strict=True)) for k, v in zip(support, scores, strict=True)}


def truth(item, i, foreground, valid):
    folder = DATA / "units/training" / item.meta["scene"] / "labels"
    with np.load(folder / f"f030-focus{i}-K16.npz") as z:
        known = z["known"]
        hidden = z["hidden"] & known
        ok = hidden & z["recoverable"]
    with np.load(folder / "f030-pinhole.npz") as z:
        depth = z["depth_axial_m"].astype("d")
        good = z["valid"] & z["center_visible"] & np.isfinite(depth) & (depth > 0)
    inv = np.divide(1, depth, out=np.zeros_like(depth), where=good)
    coc = np.where(good, item.meta["lens"] * abs(inv - 1 / item.meta["focus"][i]), 0)
    ob = {k: spread(breaks(inv, good, r), coc) for k, r in [("ob1", 0.01), ("ob", 0.03), ("ob5", 0.05)]}
    flag = torch.as_tensor(ok, device=foreground.device)
    hid = torch.as_tensor(hidden, device=foreground.device)
    fg = (foreground > 0.5) & valid & ~hid
    bg_ok = flag & valid & (foreground < 0.5)
    groups = partition(flag, fg)
    count = ok.sum(0).astype("uint8")
    fixed = known.all(0)
    hard = fg.all(0).cpu().numpy() & ob["ob"]
    masks = regions(
        count / 16,
        fixed,
        ob["ob"],
        {
            "ob1": ob["ob1"],
            "ob5": ob["ob5"],
            "blocked": hard,
            "weighted_known_only": count / 16 * fixed,
            "weighted_rear": bg_ok.float().mean(0).cpu().numpy(),
            "unobserved": (hidden & ~ok).mean(0),
            "hidden": hidden.mean(0),
            "uncertain": ~fixed,
        },
    )
    rr = {
        "recover": flag,
        "observed_rear": bg_ok,
        "foreground_ob": fg & torch.as_tensor(ob["ob"], device=fg.device),
        "blocked": fg & torch.as_tensor(hard, device=fg.device),
        "unobserved": hid & ~flag,
    }
    return masks, count, groups, rr


def byte(x):
    return np.rint(x * 255).clip(0, 255).astype("uint8")


@torch.inference_mode()
def run(limit):
    start = time.monotonic()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    unit = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    kit = Arms([code for v in METHODS.values() for code in v.values()])
    legacy = {}
    for seed, folder in [(1217, "links"), (17, "links17")]:
        for r in read(DEST / "static" / folder / "scores.json")["rows"]:
            for mode in ("off", "on"):
                legacy[r["name"], seed, mode] = r["results"][METHODS[seed][mode]]["observed"]
    reverse = {a: (s, k) for s, v in METHODS.items() for k, a in v.items()}
    for index, name in enumerate(split()[1][:limit], 1):
        folder = HERE / name
        file = folder / "scores.json"
        if file.exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        item = Data(name)
        batch = item.crop()
        x = batch[0][:, :5].contiguous()
        optics = batch[3][[0, 2]]
        ground = batch[2][[0, 2]].permute(0, 2, 3, 1).cpu().numpy()
        disk, labels16 = labels(name, "cuda")
        predictions = {s: {} for s in METHODS}
        for code, scene, opt in kit.predict(name, x):
            seed, key = reverse[code]
            rgb = display(render(scene, optics, unit, chunk=8, **opt)).permute(0, 2, 3, 1).cpu().numpy()
            predictions[seed][key] = (scene, opt, rgb)
        row = {"name": name, "category": item.meta["category"], "scores": {}}
        for i, tag in enumerate(("near", "far")):
            masks, count, groups, rr = truth(item, i, *labels16[i][:2])
            reference = (
                torch.as_tensor(np.load(FRAMES / name / (tag + ".npy"), mmap_mode="c"), device="cuda")
                .permute(0, 3, 1, 2)
                .float()
            )
            fields = {
                "input": x[0, :3].permute(1, 2, 0).cpu().numpy(),
                "target": byte(ground[i]),
                "count": count,
                "ob": masks["ob"],
                "blocked": masks["blocked"],
            }
            focus = {"seeds": {}, "hist": np.bincount(count.ravel(), minlength=17).tolist()}
            maskset = {"full": torch.ones_like(groups[0][0]), "any": groups[0].any(0)}
            for seed, variants in predictions.items():
                frames = {k: v[-1][i] for k, v in variants.items()}
                if seed == 1217:
                    fields.update({k: byte(v) for k, v in frames.items()})
                else:
                    fields["repeat"] = byte(frames["on"])
                result = measurements(ground[i], frames, masks)
                for mode in ("off", "on"):
                    old = legacy[name, seed, mode]
                    np.testing.assert_allclose(
                        np.array(result[mode]["any"][:2]) * 3,
                        [old["n"][i], old["sse"][i]],
                        rtol=3e-5,
                        atol=0.00001,
                    )
                radiance = {}
                terms = {}
                for mode in ("off", "on", "mute", "local"):
                    scene, opt, _ = variants[mode]
                    rgb, cov = render_views(scene, opt["base_mode"], optics[i], disk)
                    radiance[mode] = rgb
                    err = (display(rgb) - display(reference)).square().mean(1)
                    validity = {}
                    for group, mask in rr.items():
                        discrepancy = 1 - cov if group in ("blocked", "foreground_ob") else cov
                        validity[group] = [
                            int(mask.sum()),
                            float((err * mask).sum(dtype=torch.float64)),
                            float((discrepancy * mask).sum(dtype=torch.float64)),
                        ]
                    terms[mode] = validity
                attribution = {
                    m: attribute(radiance[m], radiance["on"], reference, groups, maskset)
                    for m in ("off", "mute", "local")
                }
                focus["seeds"][str(seed)] = {"images": result, "ray": terms, "decomposition": attribution}
            row["scores"][tag] = focus
            target = folder / (tag + ".npz")
            if not target.exists():
                with target.open("xb") as fp:
                    np.savez_compressed(fp, **fields)
            else:
                with np.load(target) as old:
                    for key, value in fields.items():
                        np.testing.assert_array_equal(old[key], value)
        dump(file, row)
        print("B", index, name, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--limit", type=int)
    run(cli.parse_args().limit)
