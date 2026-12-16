"""Prepare only the H2 development views. No optical targets enter mask extraction."""

import argparse
import inspect
from pathlib import Path
from time import monotonic

import numpy as np
import route3_v2data_hidden_h1 as old
import route3_v2data_hidden_h1g as hg
import torch
from route3_ovg_subpixel import save_json, save_npz

OUT = old.ROOT / "outputs/route3-v2data-h2-layered-2026-12-16"
PREV = old.ROOT.parent / "route3-hidden-h1g-20261215/outputs/route3-v2data-hidden-h1g-2026-12-15"
HARD = ("002", "004", "005")
SAM_REV = "2b90b9f5ceec907a1c18123530e92e794ad901a4"


def tag(name):
    return name.split("-")[1]


def jobs():
    return sorted(old.dev_jobs(), key=lambda j: (not (j[2] == 30 and tag(j[1]) in HARD), j[1], j[2]))


def views():
    for _, name, frame, unit, *_ in jobs():
        yield name, frame, unit
        if tag(name) in HARD and frame == 30:
            for f in old.SOURCE_FRAMES:
                if f not in (1, 60):
                    yield name, f, unit


def source(name, frame, arm):
    path = Path("geometry") / name / arm / f"f{frame:03d}.npz"
    return hg.FIRST / path if (hg.FIRST / path).is_file() else OUT / path


def sam_file(name, frame):
    return OUT / "sam" / name / f"f{frame:03d}.npz"


def sam_rgb(rgb):
    return np.rint(old.display(rgb).clip(0, 1) * 255).astype(np.uint8)


@torch.inference_mode()
def geometry():
    old.setup(18)
    net, tear = old.frozen(), old.head().requires_grad_(False)
    t = monotonic()
    for name, frame, _ in views():
        for arm in ("E0", "E1"):
            path = source(name, frame, arm)
            if path.exists():
                z = hg.array(path)["depth"]
            else:
                x = old.source_input(name, frame, arm)
                y = net(x, protect_residual=True, render_heads=False, return_features=True)
                pred = y["depth1"]
                f = old.tear_features(y["features"], x["rgb"], pred.reciprocal()).half().float()
                z = old.cpu(pred[0])
                save_npz(
                    path,
                    depth=z,
                    tear=old.cpu(tear(f).sigmoid()[0] > 0.5),
                    rgb=old.cpu(x["rgb"][0].permute(1, 2, 0)),
                    K=old.cpu(x["K"][0]),
                    pose=old.cpu(x["pose"][0]),
                )
            if frame in (1, 30, 60):
                archive = old.DA3_ARCHIVE / "evaluate" / name / f"f{frame:03d}" / "strength-inputs.npz"
                with np.load(archive) as saved:
                    np.testing.assert_allclose(z, saved[arm + "/A"], rtol=1e-6, atol=2e-6)
        print(name, frame, round(monotonic() - t, 2), flush=True)


@torch.inference_mode()
def segment(weights):
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    net = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", str(weights), device="cuda")
    generator = SAM2AutomaticMaskGenerator(net)
    save_json(
        OUT / "sam/config.json",
        {
            "revision": SAM_REV,
            "model": weights.name,
            "arguments": str(inspect.signature(SAM2AutomaticMaskGenerator)),
            "precision": "bf16",
        },
    )
    start = monotonic()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for name, frame, _ in views():
            dest = sam_file(name, frame)
            if dest.exists():
                continue
            with np.load(source(name, frame, "E1")) as a:
                rgb = sam_rgb(a["rgb"])
            results = generator.generate(rgb)
            masks = np.asarray([m["segmentation"] for m in results], bool).reshape(-1, *rgb.shape[:2])
            area = masks.sum((1, 2))
            labels = np.zeros(rgb.shape[:2], np.int32)
            for index in np.argsort(area, kind="stable")[::-1]:
                labels[masks[index]] = index + 1
            save_npz(dest, raw=np.packbits(masks, axis=-1), labels=labels, area=area)
            print(name, frame, len(results), round(monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam", type=Path)
    args = parser.parse_args()
    if args.sam:
        segment(args.sam)
    else:
        geometry()
