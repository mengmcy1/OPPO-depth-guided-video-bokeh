"""Off-axis colour, edge and occlusion checks on previously held-out B scenes.

The camera commands are shared by all methods. The two f/1.4 endpoints
also have original K16 identity labels. The midpoint uses a new f/1.0
aperture and is scored only against the independently rendered colours.
"""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_optics.data import DATA, dump, split
from route3_ff_optics.train import Data
from route3_ff_optics.visibility import rays

from src.ff_optical_gs import Layers, display, project, pull_views
from src.ff_query_surfaces import (
    axial_variants,
    disk_average_sheet,
    render,
    sheet,
    splat,
    split_variance,
)

from .data import load_bank
from .joint import restore_joint
from .pupil_capture import FRAMES, HERE
from .static import Arms
from .stats import read

CASES = ("near", "far", "middle")
ARMS = (
    "base",
    "coherent",
    "local_joint",
    "push_joint",
    "base17",
    "coherent17",
    "local17",
    "push17",
    "coherent:set_plane",
    "coherent:trust_two",
    "coherent:color",
)
JOINT = ("spatial", "planar", "polar")
RETAIN = ("061", "091", "224", "255", "285")


def camera(batch):
    original = batch[3]
    middle = original.new_tensor([[0.5, 1.4 * float(original[0, 1])]])
    return torch.cat([original[[0, 2]], middle])


def reconstruct(kit, joint, name, inputs):
    for arm, out, options in kit.predict(name, inputs):
        if not isinstance(out, Layers) and options["obs_mode"] != "merged":
            raise ValueError("Expect the two-layer ablations")
        yield arm, out, options["base_mode"]
        if arm in ("coherent", "coherent17"):
            yield arm + "-round", out, "round"
            yield arm + "-push", out, "push"
            yield arm + "-perp", out, "perpendicular"
    banks = {}
    for key, (net, cfg) in joint.items():
        if cfg["input"] not in ("long", "local") or cfg["project"] not in ("push", "adaptive"):
            raise ValueError(cfg)
        if cfg["input"] not in banks:
            banks[cfg["input"]] = load_bank(name, (0, 0, 512, 0), inputs, cfg["input"])
        _, out = net(inputs, banks[cfg["input"]])
        yield "joint-" + key, out, cfg["project"]


def contrast(pictures, disk):
    """The balanced horizontal split is defined in aperture, not sensor coordinates."""
    positive = disk[:, 0] > 0
    if (
        len(disk) % 2
        or positive.sum() * 2 != len(disk)
        or (positive[: len(disk) // 2] == positive[len(disk) // 2 :]).any()
    ):
        raise ValueError("Each sampled ray must have an opposite counterpart")
    halves = torch.stack([pictures[~positive].mean(0), pictures[positive].mean(0)])
    return halves, halves[1] - halves[0]


def render_views(scene, method, command, disk):
    """Match a control to the same fixed scene at each individual pupil point."""
    layers = scene if isinstance(scene, Layers) else scene.merged()
    fg = torch.cat([layers.fg, layers.alpha], dim=1)[0]
    textures = (fg, layers.bg[0])
    z = layers.d[0]
    params = layers.gs[0].chunk(2)
    points = disk * command[1]
    count = len(disk) // 2
    if count < 1 or not torch.equal(disk[:count], -disk[count:]):
        raise ValueError("Expected paired aperture positions")
    t = command[0].expand(len(disk))
    outputs = []
    for dep, tex, attr in zip(z, textures, params, strict=True):
        if method in ("perpendicular", "round"):
            native, xy, power = split_variance(dep, attr)
            offset = 1 if method == "perpendicular" else 2
            opposite = []
            for idx in range(count):
                selected = [idx, idx + count]
                addition = axial_variants(points[idx])[offset].reshape(2, 2)
                new = xy.clone()
                new[:, :2, :2].add_(power[:, None, None] * addition[None])
                pair = points[selected]
                holes = pull_views(tex, dep, pair, t[selected])
                opposite.append(project((*native[:4], new), tex, pair, t[selected], holes))
            outputs.append(torch.stack(opposite, 1).flatten(0, 1))
        else:
            representation = (
                disk_average_sheet(dep, attr, command[1])
                if method == "isotropic"
                else sheet(dep, attr, method)
            )
            outputs.append(
                torch.cat(
                    [
                        splat(dep, tex, attr, representation, method, p, f)
                        for p, f in zip(points.split(8), t.split(8), strict=True)
                    ]
                )
            )
    front, back = outputs
    coverage = front[:, 3:4]
    color = front[:, :3] + (1 - coverage) * back
    if not torch.isfinite(color).all() or not torch.isfinite(coverage).all():
        raise ValueError("Non-finite projection")
    return color, coverage[:, 0]


def labels(name, device):
    pupil, foreground, valid = rays(name, device=device)
    matched = []
    for j in range(2):
        with np.load(DATA / "units/training" / name / f"labels/f030-focus{j}-K16.npz") as archive:
            matched.append(archive["hidden"] & archive["recoverable"])
    recover = torch.as_tensor(np.stack(matched), device=device)
    return pupil, [
        (f, v.bool(), h & v.bool()) for f, v, h in zip(foreground, valid, recover, strict=True)
    ] + [None]


def score_setting(rgb, cov, reference, edge, disk, label):
    """Per-pixel counts use channel-mean SSE. Report absolute and relative metrics separately."""
    halves, residual = contrast(rgb, disk)
    target, truth = contrast(reference, disk)
    all_pixels = torch.ones_like(edge, dtype=torch.bool)
    table = {}

    def metric(key, delta, mask):
        if delta.ndim == mask.ndim + 1:
            err = delta.square().mean(-3)
        elif delta.ndim == mask.ndim:
            err = delta.square()
        else:
            raise ValueError((key, delta.shape, mask.shape))
        region = mask.expand_as(err)
        table[key] = (region.sum(), (err * region).sum(dtype=torch.float64))

    integrated = display(rgb.mean(0)) - display(reference.mean(0))
    halfdiff = display(halves) - display(target)
    photo = display(rgb) - display(reference)
    metric("integrated", integrated, all_pixels)
    metric("integrated_edge", integrated, edge)
    metric("halves", halfdiff, all_pixels.expand(2, -1, -1))
    metric("halves_edge", halfdiff, edge.expand(2, -1, -1))
    metric("individual", photo, all_pixels.expand(16, -1, -1))
    metric("individual_edge", photo, edge.expand(16, -1, -1))
    # Signed signal in linear light, normalized separately from image PSNR.
    metric("response", residual - truth, edge)
    metric("null_response", truth, edge)
    metric("flip_response", residual + truth, edge)
    if label is not None:
        on, valid, recover = label
        metric("visible_ownership", cov - on, valid & edge[None])
        metric("recoverable", photo, recover)
        first, second = on.chunk(2)
        both = valid[:8] & valid[8:]
        switches = both & (first != second)
        metric("switch_pair", cov[:8] - cov[8:] - (first - second), switches)
        metric("switch_order_error", (((cov[:8] - cov[8:]) * (first - second)) <= 0).float(), switches)
        metric("disoccluded", photo, torch.cat([switches & (first == 0), switches & (second == 0)]))
    values = torch.stack([torch.stack([a.double(), b]) for a, b in table.values()]).cpu().tolist()
    return {key: [int(x), v] for key, (x, v) in zip(table, values, strict=True)}


def read_targets(name, metadata, camera_settings, disk):
    file = FRAMES / name
    capture = read(file / "ready.json")
    if capture["category"] != metadata["category"] or capture["name"] != name:
        raise ValueError(name)
    np.testing.assert_allclose(disk.cpu().numpy(), capture["pupil"], atol=2e-6)
    near, far = metadata["focus"]
    output = []
    for tag, row, ctrl in zip(CASES, capture["methods"], camera_settings.cpu().numpy(), strict=True):
        value = (1 / row["focus_m"] - 1 / far) / (1 / near - 1 / far)
        np.testing.assert_allclose(
            [value, metadata["strength"] * 1.4 / row["stop"]], ctrl, rtol=1e-5, atol=1e-6
        )
        pixels = np.load(file / (tag + ".npy"), mmap_mode="c")
        if pixels.shape != (16, 512, 512, 3) or row["setting"] != tag:
            raise ValueError((name, tag))
        output.append(torch.as_tensor(pixels, device=disk.device).permute(0, 3, 1, 2).float())
    return output


def preview(rgb, disk):
    halves, _ = contrast(rgb, disk)
    return (255 * display(torch.cat([rgb.mean(0, keepdim=True), halves]))).round().byte().cpu().numpy()


@torch.inference_mode()
def evaluate(names):
    start = time.monotonic()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    folder = HERE
    joint = JOINT
    kit = Arms(ARMS)
    joints = {k: restore_joint(k) for k in joint}
    for i, name in enumerate(names, 1):
        out = folder / "scores" / (name + ".json")
        if out.exists():
            continue
        datum = Data(name)
        batch = datum.crop()
        x = batch[0][:, :5].contiguous()
        settings = camera(batch)
        edge = batch[1][3] > 0
        # Inference uses only the stored RGB and estimated inputs.
        # Poses, labels and Cycles reference imagery are confined to scoring.
        disk, truth = labels(name, x.device)
        torch.testing.assert_close(disk[:8], -disk[8:])
        reference = read_targets(name, datum.meta, settings, disk)
        kept = {}
        if name[9:12] in RETAIN:
            kept["truth"] = np.stack([preview(y, disk) for y in reference])
            kept["input"] = x[0, :3].cpu().numpy()
        scores = {}
        for k, scene, method in reconstruct(kit, joints, name, x):
            terms = {}
            examples = []
            pin, _ = render_views(scene, method, settings[0], disk[:2] * 0)
            difference = float(abs((255 * display(pin[0])).round() - x[0, :3].float()).max())
            if difference != 0:
                raise ValueError((name, k, difference))
            for j, tag in enumerate(CASES):
                rgb, alpha = render_views(scene, method, settings[j], disk)
                if i == 1 and j == 0 and method in ("adaptive", "push"):
                    exact = render(
                        scene,
                        settings[:1],
                        disk,
                        base_mode=method,
                        obs_mode="merged",
                        per_ray=True,
                        chunk=8,
                    )[0]
                    torch.testing.assert_close(rgb, exact, rtol=2e-5, atol=2e-6)
                terms[tag] = score_setting(rgb, alpha, reference[j], edge, disk, truth[j])
                if kept and (
                    k
                    in (
                        "coherent",
                        "coherent-round",
                        "coherent-push",
                        "base",
                        "push_joint",
                        "local_joint",
                        "coherent:set_plane",
                        "coherent:trust_two",
                        "joint-spatial",
                        "joint-planar",
                    )
                ):
                    examples.append(preview(rgb, disk))
            if examples:
                kept[k] = np.stack(examples)
            scores[k] = {"metrics": terms, "mode": method, "zero": difference}
        if kept:
            file = folder / "examples" / (name + ".npz")
            file.parent.mkdir(exist_ok=True)
            if file.exists():
                with np.load(file) as old:
                    for k, v in kept.items():
                        np.testing.assert_allclose(v, old[k], rtol=0, atol=1)
            else:
                with file.open("xb") as f:
                    np.savez(f, **kept)
        dump(out, {"name": name, "category": datum.meta["category"], "results": scores})
        print(
            "SCORE",
            i,
            name,
            round(time.monotonic() - start, 2),
            round(torch.cuda.max_memory_reserved() / 2**30, 2),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    indices = sorted(split()[1], key=lambda n: not n.startswith("training-091-"))
    evaluate(indices[: a.limit])
