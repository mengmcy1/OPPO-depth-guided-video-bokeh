"""Post-hoc sensor support probe. Assess the worst case separately from the fixed subset."""

import cv2
import numpy as np
import torch
from route3_ff_edge_layers import (
    ARCHIVE,
    DEFAULT,
    MIDDLE,
    OUT,
    RUN,
    assign,
    display,
    inputs,
    load_frozen,
    load_layers,
    schedule,
    simulate,
    split,
    step_backing,
    write,
)
from route3_ff_visuals import grid

from src.ff_small_splat import SmallSplat


def extend(fg, layer, alpha, pad):
    def border(x):
        return cv2.copyMakeBorder(x, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

    K = layer["K"].copy()
    K[:2, 2] += pad
    tear = np.pad(layer["tears"], ((0, 0), (pad, pad), (pad, pad)), mode="edge")
    return (
        border(fg),
        dict(layer, K=K, z=border(layer["z"]), z2=border(layer["z2"]), rear=border(layer["rear"]), tears=tear),
        border(alpha),
    )


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    folder = OUT / "border"
    folder.mkdir()
    net = (*load_frozen(), load_layers(DEFAULT / "layers-v3/step-2400.pt"))
    fast = SmallSplat(RUN / "kernel")
    results = []
    for task in sorted(
        [t for t in schedule() if t["video"] or t["name"] == "repro_197"], key=lambda r: r["video"]
    ):
        name = task["name"]
        pad = int(task["strength"]) + 2
        rgb, _, f, focus = inputs(net, name, MIDDLE, closed=True)
        lens = float(f["K"][0, 0]) * 0.025 / 1.4
        radius = lens * (1 / f["z"] - 1 / focus)
        base, layer, _ = step_backing(rgb, f, np.zeros_like(radius, bool), focus, lens, resolve=True)
        layer = dict(layer, rear=display(layer["rear"]))
        image = display(rgb)
        fg, fields, alpha, _ = assign(split(image, radius), image, display(base), layer, focus, lens)
        c, l, a = extend(fg, fields, alpha, pad)
        pred = simulate(c, l, focus, a, fast)[pad:-pad, pad:-pad]
        if not cv2.imwrite(str(folder / (name + ".png")), pred[:, :, ::-1]):
            raise OSError(name)
        src = ARCHIVE / name
        truth = cv2.imread(str(src / f"gt_mpib_public_srgb/{MIDDLE:05d}.png"))[:, :, ::-1]
        original = cv2.imread(str(OUT / "all" / name / f"{MIDDLE:05d}-split.png"))[:, :, ::-1]
        rim = np.ones(truth.shape[:2], bool)
        rim[pad:-pad, pad:-pad] = False
        row = {"name": name, "K": task["strength"], "rim": int(rim.sum())}
        for key, picture in [("base", original), ("pad", pred)]:
            err = np.square((picture.astype("f") - truth) / 255.0).sum(2)
            row[key] = {
                "psnr": float(-10 * np.log10(err.mean() / 3)),
                "sse": float(err.sum()),
                "rim": float(err[rim].sum()),
            }
        results.append(row)
        print(name, round(row["pad"]["psnr"] - row["base"]["psnr"], 4), flush=True)
        if name == "repro_197":
            raw = cv2.imread(str(src / f"rgb/{MIDDLE:05d}.png"))[:, :, ::-1]
            atb = cv2.imread(str(src / f"pred_any2bokeh/{MIDDLE:05d}.png"))[:, :, ::-1]
            grid(
                "画幅边缘   /   repro_197    ·   第 13 帧    ·   K = 32",
                ["输入", "ATB", "双层高斯", "双层高斯 + 画外延伸", "合成参考"],
                [[x[432:, 392:608] for x in (raw, atb, original, pred, truth)]],
                336,
                "按原有额外误差最大的区域取图，检查底部灰带。此例用于提出假设，与额外 16 段分开计分。",
            ).save(folder / "failure.png")
    write(folder / "scores.json", results)


if __name__ == "__main__":
    run()
