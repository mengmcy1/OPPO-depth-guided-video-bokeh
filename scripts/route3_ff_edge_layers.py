"""Evaluate projected fractional coverage on a local pair of depth layers."""

import argparse
import time
from dataclasses import replace

import cv2
import numpy as np
import torch
from route3_ff_expand_render import (
    ARCHIVE,
    DEFAULT,
    MIDDLE,
    PILOT,
    RUN,
    SCENES,
    N,
    inputs,
    load_frozen,
    load_layers,
    project,
    read,
    schedule,
    write,
)

from src.aperture_renderer import linear_to_srgb
from src.ff_coverage_splat import assign, split
from src.ff_pupil import prefilter, step_backing
from src.ff_small_splat import SmallSplat
from src.ff_splat import build_frame

OUT = RUN / "edges"


def display(x):
    return linear_to_srgb(torch.as_tensor(x)).clamp(0, 1).numpy()


def truth_fraction(name, index, surface, radius):
    # Diagnosis only. Change the fractional label on the same available support.
    src = ARCHIVE / name
    meta = read(src / "metadata.json")
    row = meta["frames"][index]
    focus = float(next((src / "disparity").glob(f"{index:05d}_zf_*.png")).stem.split("_zf_")[1])
    a = np.zeros_like(radius)
    valid = np.zeros_like(radius, dtype=bool)
    for file, z in zip(row["foreground_files"], row["foreground_depths_m"], strict=True):
        r = (np.rint(255 / z) / 255 - focus) * meta["config"]["K"]
        same = abs(surface.nearer - r) < 1.0e-3
        alpha = cv2.imread(str(src / file), -1)[:, :, 3].astype("f") / 255
        a[same] += alpha[same] * (1 - a[same])
        valid |= same
    return replace(surface, coverage=np.where(valid, a, surface.coverage))


def simulate(color, f, focus, alpha, fast):
    z, z2, c, b, k = [torch.as_tensor(x, device="cuda") for x in (f["z"], f["z2"], color, f["rear"], f["K"])]
    lens = float(f["K"][0, 0]) * 0.025 / 1.4
    c = prefilter(c, lens * (1 / z - 1 / focus), N, 1.35)
    b = prefilter(b, lens * (1 / z2 - 1 / focus), N, 1.35)
    gs = build_frame(c, k, z, z2, b, f["tears"])
    if alpha is not None:
        op = torch.as_tensor(alpha, device="cuda").repeat_interleave(5, 0).repeat_interleave(5, 1)
        gs.front = replace(gs.front, opacities=op.flatten())
    out = project(gs, focus, fast)
    return (out.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()


def process(net, fast, name, index, diagnostic, folder):
    dest = folder / name
    dest.mkdir(parents=True, exist_ok=True)
    rgb, _, initial, focus = inputs(net, name, index, closed=True)
    lens = float(initial["K"][0, 0]) * 0.025 / 1.4
    r = (1 / initial["z"] - 1 / focus) * lens
    img = display(rgb)
    base, layer, _ = step_backing(rgb, initial, np.zeros_like(r, dtype=bool), focus, lens, resolve=True)
    base = display(base)
    layer = dict(layer, rear=display(layer["rear"]))
    surface = split(img, r)
    results = {}
    for arm in ["split"] + (["oracle_alpha", "unmodified", "without_backing"] if diagnostic else []):
        if arm == "unmodified":
            pred = simulate(base, layer, focus, None, fast)
        elif arm == "without_backing":
            pred = simulate(img, dict(initial, rear=display(initial["rear"])), focus, None, fast)
        else:
            s = surface if arm == "split" else truth_fraction(name, index, surface, r)
            fg, l, alpha, _edit = assign(s, img, base, layer, focus, lens)
            pred = simulate(fg, l, focus, alpha, fast)
        results[arm] = pred
    src = ARCHIVE / name
    file = f"{index:05d}.png"
    ref = cv2.imread(str(src / "gt_mpib_public_srgb" / file))[:, :, ::-1].astype("f")
    original = PILOT / name / "pred_srgb" if name in SCENES else RUN / name / "srgb"
    results["current"] = cv2.imread(str(original / file))[:, :, ::-1]
    results["atb"] = cv2.imread(str(src / "pred_any2bokeh" / file))[:, :, ::-1]
    q = cv2.imread(str(next((src / "disparity").glob(f"{index:05d}_zf_*.png"))), 0)
    edge = cv2.morphologyEx(q, cv2.MORPH_GRADIENT, np.ones((5, 5), "uint8")) > 0
    scores = {}
    for a, picture in results.items():
        error = np.square((picture - ref) / 255)
        mean = float(error.mean())
        rim = float(error[edge].mean())
        scores[a] = {"full": -10 * np.log10(mean), "edge": -10 * np.log10(rim), "mse": mean, "edge_mse": rim}
        if a not in ["current", "atb"]:
            path = dest / f"{index:05d}-{a}.png"
            if path.exists() or not cv2.imwrite(
                str(path), picture[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2]
            ):
                raise OSError(path)
    if diagnostic:
        diff = abs(results["unmodified"].astype("f") - results["current"])
        assert diff.mean() < 0.001
    info = {"scores": scores, "edge_pixels": int(edge.sum()), "valid": int(surface.use.sum())}
    write(dest / f"{index:05d}.json", info)
    return info


def ablate(net, fast):
    """Hold separated colours, tear field, depth planes and pixel set fixed.

    Change just the fractional foreground coverage at edited pixels.
    Verify the accelerated inference against a full gsplat integration as
    a separate comparison on the four original pilot frames.
    """
    folder = OUT / "control"
    folder.mkdir()
    names = list(SCENES) + [r["name"] for r in schedule() if r["video"]]
    records = []
    for name in names:
        rgb, _, f, focus = inputs(net, name, MIDDLE, closed=True)
        lens = float(f["K"][0, 0]) * 0.025 / 1.4
        radius = lens * (1 / f["z"] - 1 / focus)
        base, layer, _ = step_backing(rgb, f, np.zeros_like(radius, bool), focus, lens, resolve=True)
        layer = dict(layer, rear=display(layer["rear"]))
        proposal = split(display(rgb), radius)
        fg, l, alpha, edit = assign(proposal, display(rgb), display(base), layer, focus, lens)
        hard = np.where(edit & (proposal.coverage < 0.5), 0.0, 0.999).astype("f")
        binary = simulate(fg, l, focus, hard, fast)
        path = OUT / ("pilot" if name in SCENES else "all") / name
        soft = cv2.imread(str(path / f"{MIDDLE:05d}-split.png"))[:, :, ::-1]
        row = {"name": name, "pilot": name in SCENES, "changed": int(edit.sum())}
        if name in SCENES:
            gsplat = simulate(fg, l, focus, alpha, None)
            diff = abs(gsplat.astype("f") - soft)
            row["replay"] = {
                "mean": float(diff.mean()),
                "max": float(diff.max()),
                "over_one": int((diff > 1).sum()),
            }
        ref = cv2.imread(str(ARCHIVE / name / f"gt_mpib_public_srgb/{MIDDLE:05d}.png"))[:, :, ::-1].astype("f")
        disparity = cv2.imread(str(next((ARCHIVE / name / "disparity").glob(f"{MIDDLE:05d}_zf_*.png"))), 0)
        edge = cv2.morphologyEx(disparity, cv2.MORPH_GRADIENT, np.ones((5, 5), "uint8")) > 0
        for label, im in [("fraction", soft), ("hard", binary)]:
            err = np.square((im - ref) / 255.0)
            row[label] = {
                "PSNR": float(-10 * np.log10(err.mean())),
                "edge": float(-10 * np.log10(err[edge].mean())),
            }
        if not cv2.imwrite(str(folder / (name + ".png")), binary[:, :, ::-1]):
            raise OSError(name)
        print(row, flush=True)
        write(folder / (name + ".json"), row)
        records.append(row)
    write(folder / "scores.json", records)


@torch.inference_mode()
def main(mode):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    net = (*load_frozen(), load_layers(DEFAULT / "layers-v3/step-2400.pt"))
    fast = SmallSplat(RUN / "kernel")
    if mode == "ablate":
        return ablate(net, fast)
    folder = OUT / mode
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "stats.json").exists():
        raise FileExistsError(folder)
    reused = 0
    names = SCENES if mode == "pilot" else [t["name"] for t in schedule() if mode == "all" or t["video"]]
    start = time.monotonic()
    for i, name in enumerate(names):
        if mode == "clips":
            # Completed f013 frames belong to both evaluations. Render once.
            from route3_ff_expand_score import wait_frame

            for j in range(25):
                if j == MIDDLE:
                    continue
                meta = folder / name / f"{j:05d}.json"
                if meta.exists():
                    read(meta)
                    path = folder / name / f"{j:05d}-split.png"
                    assert cv2.imread(str(path)).shape == (576, 1024, 3)
                    reused += 1
                    continue
                wait_frame(name, j)
                process(net, fast, name, j, False, folder)
            print(name, round(time.monotonic() - start, 1), "complete", flush=True)
            continue
        if (folder / name / f"{MIDDLE:05d}.json").exists():
            if mode == "pilot":
                raise FileExistsError(folder / name)
            read(folder / name / f"{MIDDLE:05d}.json")
            assert cv2.imread(str(folder / name / f"{MIDDLE:05d}-split.png")).shape == (576, 1024, 3)
            reused += 1
            continue
        d = process(net, fast, name, MIDDLE, mode == "pilot", folder)
        if mode == "pilot" or i % 10 == 0:
            print(
                name,
                round(time.monotonic() - start, 1),
                {k: [round(r["full"], 3), round(r["edge"], 3)] for k, r in d["scores"].items()},
                flush=True,
            )
    write(
        folder / "stats.json",
        {
            "seconds": time.monotonic() - start,
            "fallbacks": fast.fallbacks,
            "calls": fast.calls,
            "reused": reused,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot", "all", "clips", "ablate"])
    main(parser.parse_args().mode)
