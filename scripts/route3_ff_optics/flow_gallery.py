"""Synchronized lossless-source, reference and optical-flow evidence for the two outliers."""

import json

import cv2
import numpy as np
from PIL import Image, ImageDraw
from route3_ff_motion.camera_review import check_mp4
from route3_ff_motion.full_movies import encoder

from route3_ff_optics.flow_cases import CASES, ROOT
from route3_ff_optics.horn_review import label

W, H = 544, 306
TITLES = {"tilt-10": "山羊与雾林", "sequence-13": "骆驼与城市"}


def heat(d):
    a = np.clip(d / 12, 0, 1)
    return cv2.applyColorMap((a * 255 + 0.5).astype("uint8"), cv2.COLORMAP_INFERNO)[:, :, ::-1]


def tile(pane, image, left, top, width=W, height=H):
    t = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    pane.paste(Image.fromarray(t), (left, top))


def scale(pane, x, y):
    ramp = np.broadcast_to(np.linspace(0, 12, 192, dtype="f"), (14, 192))
    tile(pane, heat(ramp), x, y - 7, 192, 14)
    label(pane, (x - 22, y), "0", 17, color="#455769")
    label(pane, (x + 202, y), "12 px", 17, color="#455769")


def movie():
    path = ROOT / "OPPO-flow-cases.mp4"
    totals = json.loads((ROOT / "distribution.json").read_text())
    with encoder(path, (844, 1704), fps=3, crf=14) as append:
        for code in CASES:
            base = ROOT / code
            x = np.load(base / "raw.npy", mmap_mode="r")
            ra = np.load(base / "raft.npy", mmap_mode="r")
            for j in range(11):
                i = min(j, 9)
                gap = np.abs(ra[i, [2, 3]] - ra[i, 1]).mean(1)
                pane = Image.new("RGB", (1704, 844), "#f3f6f7")
                label(pane, (24, 34), f"{TITLES[code]}  /  {code}", 30, strong=True)
                label(
                    pane,
                    (577, 34),
                    f"画面  {j + 1:02} / 11        光流差  {i + 1:02} → {i + 2:02}",
                    23,
                    color="#465d6d",
                )
                scale(pane, 1438, 34)
                for k, (im, text) in enumerate(
                    [
                        (x[j, 1], "合成参考"),
                        (x[j, 2], "ATB"),
                        (x[j, 3], "前馈高斯 · 汇报版"),
                        (x[j, 0], "输入原片"),
                        (heat(gap[0]), f"ATB 光流差    {gap[0].mean():.3f}"),
                        (heat(gap[1]), f"前馈高斯光流差    {gap[1].mean():.3f}"),
                    ]
                ):
                    left = 24 + 556 * (k % 3)
                    top = 96 + 356 * (k // 3)
                    label(
                        pane,
                        (left, top),
                        text,
                        22,
                        strong=True,
                        color="#097760" if k in (2, 5) else "#243b4c",
                    )
                    tile(pane, im, left, top + 23)
                label(
                    pane,
                    (24, 813),
                    "热图亮处表示与合成参考的估计光流差异大。两段的真实背景都静止。",
                    22,
                    color="#394f62",
                )
                label(pane, (1376, 813), "3 帧 / 秒慢放", 21, color="#394f62")
                append(np.asarray(pane))
                if j + 1 == totals[code]["track"]["peak_1based"]:
                    pane.save(base / "peak.png")
    check_mp4(path, len(CASES) * 11, size=(1704, 844))


def figure():
    results = json.loads((ROOT / "distribution.json").read_text())
    pane = Image.new("RGB", (1704, 1060), "#ffffff")
    label(pane, (24, 45), "静止背景中的光流误判", 35, strong=True)
    label(
        pane,
        (24, 90),
        "方框内相邻两帧的 RGB 逐像素相同。热图表示与参考成片的光流差，色标两段共用。",
        22,
        color="#455769",
    )
    scale(pane, 1438, 88)
    for i, code in enumerate(CASES):
        base = ROOT / code
        data = results[code]
        patch = data["patch"]
        j = patch["frame"] - 1
        x = np.load(base / "raw.npy", mmap_mode="r")
        flows = np.load(base / "raft.npy", mmap_mode="r")
        fd = np.abs(flows[j, [2, 3]] - flows[j, 1]).mean(1)
        y = 141 + i * 453
        label(pane, (24, y), f"{code}    {j + 1} → {j + 2} 帧   /   前馈高斯", 23, strong=True)
        for k, (im, text) in enumerate([(x[j, 3], None), (heat(fd[0]), "ATB"), (heat(fd[1]), "前馈高斯")]):
            start = 24 + k * 556
            tile(pane, im, start, y + 24)
            if k:
                label(pane, (start, y), f"{text} 光流差   {fd[k - 1].mean():.3f}", 23, strong=True)
            u, v, w = [round(patch[m] * W / 1024.0) for m in ("x", "y", "size")]
            dr = ImageDraw.Draw(pane)
            for thick, colour, grow in [(4, "#0c2933", 2), (2, "#4cffe2", 1)]:
                dr.rectangle(
                    [start + u - grow, y + 24 + v - grow, start + u + w + grow, y + 24 + v + w + grow],
                    outline=colour,
                    width=thick,
                )
        dx = patch["values"]["single"]["flow"][0]
        true = data["track"]["velocity"][0]
        side = "右" if dx > 0 else "左"
        label(
            pane,
            (24, y + 363),
            f"框内 {patch['size']} × {patch['size']} 像素静止，RAFT 却估计背景向{side}移动 {abs(dx):.2f} 像素。主体实际向{side}移动 {abs(true):.1f} 像素。",
            24,
            color="#075d50",
            strong=True,
        )
        r = data["regions"]["static8"]["gap_share"]
        label(
            pane,
            (24, y + 402),
            f"整段新增光流差中，{r:.1%} 来自离两帧主体都超过 8 像素、原片与参考图均未变化的背景。",
            21,
            color="#43576d",
        )
    with (ROOT / "OPPO-flow-evidence.png").open("xb") as f:
        pane.save(f, "PNG")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    movie()
    figure()
