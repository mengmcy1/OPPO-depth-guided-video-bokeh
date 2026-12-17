"""Measured RGB and coverage panels, using the same sensor crop in every column."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from route3_ff_motion.full_movies import encoder

from route3_ff_optics.data import OUT, dump

FONTS = Path("/usr/share/fonts/opentype/noto")


def font(size, strong=False):
    kind = "Bold" if strong else "Regular"
    return ImageFont.truetype(str(FONTS / f"NotoSansCJK-{kind}.ttc"), size, index=2)


def label(panel, xy, text, size, *, color="#162c39", strong=False):
    ImageDraw.Draw(panel).text(xy, text, font=font(size, strong), fill=color, anchor="lm")


def trace():
    with np.load(OUT / "exterior/goat/12.npz") as z:
        crop = np.s_[32:143, 208:368]
        pane = Image.new("RGB", (1524, 918), "#f8faf9")
        label(pane, (26, 36), "羊角边缘的背景残留", 33, strong=True)
        label(pane, (1068, 36), "DAVIS  ·  山羊 第 12 帧  /  固定跟焦", 22, color="#506574")
        for j, (k, name) in enumerate(
            [
                ("raw", "输入原片"),
                ("single", "PPT 版本 · 视频编码前"),
                ("narrow", "局部修正 · 候选"),
                ("mask", "主体掩码"),
                ("alpha", "分解网络的前景覆盖率"),
                ("low", "启用分解前的光学结果"),
            ]
        ):
            x = 24 + 498 * (j % 3)
            y = 99 + 394 * (j // 3)
            label(pane, (x, y), name, 24, strong=True, color="#087766" if k == "narrow" else "#1b3548")
            v = z[k][crop]
            if v.ndim == 2:
                v = np.rint(255 * v.astype("f")).astype("uint8")
            im = Image.fromarray(v).convert("RGB").resize((480, 333), Image.Resampling.NEAREST)
            if k in ("mask", "alpha"):
                px, py = (820 - 534 - 208) * 3 + 1, (190 - 114 - 32) * 3 + 1
                ImageDraw.Draw(im).ellipse((px - 11, py - 11, px + 11, py + 11), outline="#fd704a", width=3)
            pane.paste(im, (x, y + 25))
        label(
            pane,
            (25, 887),
            "两个圆圈标记同一背景点。它在掩码外约 6.6 像素，分解网络给出的前景覆盖率为 75.8%。",
            22,
            color="#374f5a",
        )
        with (OUT / "OPPO-horn.png").open("xb") as f:
            pane.save(f, format="PNG")
        side = np.s_[36:276, 66:426]
        with (OUT / "OPPO-horn-candidate.png").open("xb") as f:
            Image.fromarray(z["narrow"][side]).save(f, format="PNG")


@torch.inference_mode()
def movie(variant="exterior"):
    from route3_ff_motion.camera_review import check_mp4
    from route3_ff_motion.full_review import (
        RADIUS,
        camera,
        distance_at,
        pair,
        read_input,
        simulator,
        source,
    )
    from route3_ff_motion.validation import check_annotation

    from route3_ff_optics.protrusion import forward

    name = "goat"
    folder, q, f, m = source(name)
    dist = distance_at(m)
    used, radius = camera(name)
    net = simulator(("adaptive", "low"))
    tag = {"exterior": "motion", "extended": "extended", "travel": "travel"}[variant]
    dest = OUT / f"OPPO-horn-{tag}.mp4"
    opt = {"exterior": False, "extended": True, "travel": "travel"}[variant]
    results = []
    with encoder(dest, (868, 1200), fps=6, crf=13) as append:
        for i, mask in enumerate(m):
            j = i + 1
            src = read_input(folder, i)
            frames, _ = forward(
                net,
                src,
                mask,
                q[i].astype("f") / 255.0,
                float(f[i]),
                pair(m, i, dist),
                RADIUS,
                radius,
                used,
                extended=opt,
            )
            atb = cv2.imread(str(folder / f"atb/{j:05d}.png"))
            imgs = [
                src[:, :, ::-1],
                cv2.resize(atb, (1280, 720), interpolation=cv2.INTER_CUBIC)[:, :, ::-1],
                frames["single"],
                frames["narrow"],
            ]
            # Move only the review window; all four methods have identical crop coordinates.
            y, x = np.nonzero(mask)
            top = int(y.min())
            right = int(np.max(x[y < top + 60]))
            l = min(980, max(0, right - 212))
            b = max(0, top - 44)
            cut = np.s_[b : b + 190, l : l + 300]
            tile = Image.new("RGB", (1200, 868), "#10232a")
            for idx, (im, text) in enumerate(
                zip(
                    imgs,
                    [
                        f"山羊  ·  原片      {j:02} / {len(m)}",
                        "ATB",
                        "PPT 版本 · 编码前",
                        "候选 · 限制角外的错误覆盖",
                    ],
                )
            ):
                a, h = (idx % 2) * 600, (idx // 2) * 434
                label(
                    tile,
                    (a + 18, h + 25),
                    text,
                    23,
                    color="#7cf2bf" if idx == 3 else "#f4f9fa",
                    strong=True,
                )
                tile.paste(
                    Image.fromarray(im[cut]).resize((600, 380), Image.Resampling.NEAREST), (a, h + 50)
                )
            append(np.asarray(tile))
            with np.load(OUT / variant / "goat" / f"{j:02}.npz") as cached:
                for k in ["single", "narrow"]:
                    np.testing.assert_array_equal(cached[k], frames[k][114:396, 534:990])
            changes = np.max(np.abs(frames["single"].astype("f") - frames["narrow"]), axis=2)
            annotation, _ = check_annotation(name, j)
            region = np.zeros_like(mask)
            region[b : b + 142, l + 34 : l + 225] = True
            interior = cv2.erode(annotation.astype("uint8"), np.ones((5, 5), "uint8")) > 0
            results.append(
                {
                    "j": j,
                    "left": l,
                    "top": b,
                    "peak": int(changes.max()),
                    "altered": int((region & (changes > 5)).sum()),
                    "altered_inside": int((interior & region & (changes > 5)).sum()),
                    "on_track": int((mask & (changes > 0)).sum()),
                }
            )
            print(j, l, b, results[-1]["altered"], flush=True)
    check_mp4(dest, len(m), size=(1200, 868))
    dump(OUT / variant / "goat/windows.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie", action="store_true")
    parser.add_argument("--variant", choices=["exterior", "extended", "travel"], default="exterior")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    args = parser.parse_args()
    if args.movie:
        movie(args.variant)
    else:
        trace()
