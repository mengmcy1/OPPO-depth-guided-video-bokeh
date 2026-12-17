"""Estimate apparent defocus from held-fixed background texture, for diagnosis only.

Use a single common set of background coordinates across every frame and method.
For a stationary template D the identity E||Y_t-D||² = ||mean(Y)-D||² + Var(Y)
applies both to the colour and the spatial differences. No video is modified.
"""

import json

import cv2
import numpy as np

from .data import dump
from .flow_cases import CASES, NAMES, ROOT


def static_interior(alpha, x, guard=32):
    dist = cv2.distanceTransform((alpha.max(0) <= 1e-4).astype("uint8"), cv2.DIST_L2, 5)
    ok = dist > guard
    ok[:guard] = ok[-guard:] = False
    ok[:, :guard] = ok[:, -guard:] = False
    # Raw and reference only: do not remove varying pixels of either method.
    for j in (0, 1):
        ok &= (x[:, j] == x[:1, j]).all((0, 3))
    return ok


def scores(frame, targets, mask):
    """MSE of colour and of 3-pixel horizontal/vertical contrast at shared samples."""
    diff = targets - frame
    pixel = np.mean(np.square(diff[:, mask]), axis=(1, 2), dtype="d")
    contrasts = []
    for axis in (1, 2):
        valid = mask & np.roll(mask, -3, axis=axis - 1)
        d = (diff - np.roll(diff, -3, axis=axis))[:, valid]
        contrasts.append(np.mean(d**2, axis=(1, 2), dtype="d"))
    return np.stack((pixel, np.mean(contrasts, axis=0)))


def scan(code):
    from route3_ff_motion.movies import H, W, load_assets
    from route3_ff_motion.rack_probe import resize
    from route3_ff_motion.scene import disk_kernel

    from src.ff_motion import byte, srgb

    loc = ROOT / code
    m = json.loads((loc / "meta.json").read_text())["scene"]
    assert not any(m.get("bg_velocity", (0, 0))) and not m["ro"]
    _, canvas, _ = load_assets(m)
    bg = canvas[80 : 80 + H, 192 : 192 + W].copy()
    x = np.load(loc / "raw.npy", mmap_mode="r")
    alpha = np.load(loc / "alpha.npy", mmap_mode="r")
    mask = static_interior(alpha, x)
    if not mask.any():
        raise ValueError("No always-static background")
    pred = x.mean(0, dtype="f")
    # Use the native 720p pitch, with the same resize/quantization as the reference.
    radii = np.arange(0, 32.5, 0.5)
    measurements = []
    for r in radii:
        val = cv2.filter2D(bg, -1, disk_kernel(float(r)), borderType=cv2.BORDER_REPLICATE)
        template = resize(byte(srgb(val)))
        measurements.append(scores(template, pred, mask))
    data = np.stack(measurements, axis=0)
    best = 0.8 * radii[data.argmin(axis=0)]
    if np.any(best[:, 0] != 0) or np.max(abs(best[:, 1] - 0.8 * m["k"])) > 0.41:
        raise ValueError(("Reference optical scale inconsistent", best))
    summary = {"pixels": int(mask.sum()), "true_576": float(m["k"]) * 0.8}
    for j, n in enumerate(NAMES):
        summary[n] = {
            "rgb_576": float(best[0, j]),
            "contrast_576": float(best[1, j]),
            "temporal_8bit_mae": float(np.abs(np.diff(x[:, j][:, mask].astype("f"), axis=0)).mean()),
            "rmse_at_rgb_best": float(np.sqrt(data[:, 0, j].min())),
            "rmse_at_gt": float(np.sqrt(data[int(m["k"] * 2), 0, j])),
        }
    return {
        "summary": summary,
        "radii_576": (radii * 0.8).tolist(),
        "mse_colour": data[:, 0].tolist(),
        "mse_contrast": data[:, 1].tolist(),
        "columns": list(NAMES),
    }


def comparison():
    """Show static detail and independent contour error without modifying the videos."""
    from PIL import Image, ImageDraw
    from route3_ff_motion.edge_validate import source

    from .horn_review import label

    profiles = json.loads((ROOT / "effective_radius.json").read_text())
    evidence = json.loads((ROOT / "distribution.json").read_text())
    pane = Image.new("RGB", (1704, 1200), "#ffffff")
    draw = ImageDraw.Draw(pane)
    dark, slate = "#132e40", "#44596b"
    label(pane, (28, 44), "背景虚化强度与骆驼跟踪", 34, strong=True, color=dark)
    label(
        pane,
        (28, 90),
        "同一帧同一区域放大 2 倍。半径由 11 帧共同的静止背景拟合，单位为 576p 画面的像素。",
        22,
        color=slate,
    )
    for j, code in enumerate(CASES):
        item = profiles[code]["summary"]
        x = np.load(ROOT / code / "raw.npy", mmap_mode="r")
        a = np.load(ROOT / code / "alpha.npy", mmap_mode="r")
        ok = static_interior(a, x)
        assert int(ok.sum()) == item["pixels"]
        # Use only original luminance variance to pick a textured 200 by 80 crop.
        y = cv2.cvtColor(x[0, 0], cv2.COLOR_RGB2GRAY).astype("f")
        var = cv2.blur(y * y, (200, 80)) - cv2.blur(y, (200, 80)) ** 2
        valid = cv2.erode(ok.astype("uint8"), np.ones((80, 200), "uint8")) > 0
        assert valid.any()
        cy, cx = np.unravel_index(np.where(valid, var, -1).argmax(), y.shape)
        rect = np.s_[cy - 40 : cy + 40, cx - 100 : cx + 100]
        assert ok[rect].all()
        row = 134 + 310 * j
        f = evidence[code]["patch"]["frame"]
        title = ("山羊与雾林", "骆驼与城市")[j]
        label(pane, (28, row), f"{title}　{code}   /   第 {f} 帧", 25, strong=True)
        label(
            pane,
            (965, row),
            f"拟合样本 {item['pixels']:,} 像素　　框选原图坐标 ({cx - 100}, {cy - 40})",
            20,
            color=slate,
        )
        for k, (key, name) in enumerate(zip(NAMES, ("输入", "光学参考", "ATB", "前馈高斯"), strict=True)):
            left = 28 + k * 416
            col = item[key]
            label(pane, (left, row + 43), f"{name}　{col['rgb_576']:.1f} px", 22, strong=True)
            crop = Image.fromarray(x[f - 1, k][rect]).resize((400, 160), Image.Resampling.NEAREST)
            pane.paste(crop, (left, row + 67))
            label(
                pane,
                (left, row + 253),
                f"背景帧间平均绝对变化　{col['temporal_8bit_mae']:.3f}",
                19,
                color=slate,
            )
        draw.line([(28, row + 282), (1676, row + 282)], fill="#d4e0e7", width=2)
    label(pane, (28, 760), "骆驼背部的载物　/　按已知运动对齐裁块", 25, strong=True)
    folder, _, _, pred = source(CASES[1])
    meta = json.loads((ROOT / CASES[1] / "meta.json").read_text())
    label(pane, (900, 760), "红色为跟踪漏掉的主体，蓝色为误纳入的背景。", 21, color=slate)
    for k, j in enumerate((0, 1, 3, 4)):
        left = 28 + k * 416
        with np.load(folder / f"frames/{j:03}.npz") as sample:
            truth = sample["subject"] > 0.5
            rgba = sample["raw"].astype("f")
        mask = pred[j].astype(bool)
        for keep, colour in [(truth & ~mask, (255, 42, 42)), (mask & ~truth, (14, 137, 255))]:
            rgba[keep] = rgba[keep] * 0.25 + np.array(colour) * 0.75
        top = round(103 + j * meta["scene"]["velocity"][1])
        x0 = round(469 + j * meta["scene"]["velocity"][0])
        crop = cv2.resize(rgba[top : top + 290, x0 : x0 + 500], (400, 232), interpolation=cv2.INTER_AREA)
        pane.paste(Image.fromarray(crop.round().astype("uint8")), (left, 840))
        label(
            pane,
            (left, 809),
            f"第 {j + 1} 帧　掩码重叠率 {meta['controls'][j]['iou']:.3f}",
            21,
            strong=True,
        )
    label(
        pane, (28, 1112), "首帧漏跟最明显，光流差峰值出现在第 4 → 5 帧。两者没有同时发生。", 23, strong=True
    )
    label(
        pane,
        (28, 1161),
        "半径取线性光圆盘卷积与成片 RGB 均方差最小值，步长 0.4 px。帧间变化按同一区域的 0–255 像素值计算，图示裁块取原片高方差区。",
        19,
        color=slate,
    )
    with (ROOT / "OPPO-flow-optics.png").open("xb") as out:
        pane.save(out, format="PNG")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    profiles = {}
    for code in CASES:
        profiles[code] = scan(code)
        print(code, profiles[code]["summary"], flush=True)
    dump(ROOT / "effective_radius.json", profiles)
    comparison()
