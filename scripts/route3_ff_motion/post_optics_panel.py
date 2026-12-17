"""Render the measured crop and aperture geometry as an offline research figure."""

import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from route3_ff_visuals import FONT

from route3_ff_motion.input_aperture_strength import key
from route3_ff_motion.post_optics import BAND, CENTER, DEST, PATCH
from src.ff_strip_optics import disk_cdf

DARK = "#101b24"
SUB = "#486176"
GOLD = "#f2a73a"
TEAL = "#086e75"
SKY = "#e1edf3"


def panel():
    def read(k):
        return json.loads((DEST / f"summary-{k}.json").read_text())

    a, b = read(16), read(32)
    out = Image.new("RGB", (1520, 1050), "#f8fbfc")
    draw = ImageDraw.Draw(out)

    def label(x, y, s, n=22, color=DARK, anchor="lm"):
        font = ImageFont.truetype(str(FONT), n, index=2)
        extent = draw.textbbox((x, y), s, font=font, anchor=anchor)
        assert extent[0] >= 0 and extent[2] <= out.width and extent[3] <= out.height
        draw.text((x, y), s, font=font, fill=color, anchor=anchor)

    label(42, 47, "隔栏第 27 帧    测量区离柱边有多近？", 35)
    label(44, 101, "强档 K32。橙框是之前测亮跳的 5 × 25 像素，青线是按颜色估计的两侧边缘。", 22, SUB)
    limits = b["limits"]["0.5"][1]
    with np.load(key("libby", 32, 27)) as images:
        for i, (tag, name) in enumerate(
            [("raw", "原片和测量区"), ("ATB", "ATB"), ("S32", "原固定跟焦"), ("single", "局部调视差＋内外采样")]
        ):
            left = 44 + 365 * i
            label(left, 160, name, 22)
            x0 = CENTER - 43
            y0 = 22
            top = 186
            zoom = 4
            w, h = 84, 78
            pic = Image.fromarray(images[tag][y0 : y0 + h, x0 : x0 + w])
            out.paste(pic.resize((w * zoom, h * zoom), Image.Resampling.BICUBIC), (left, top))
            if i == 0:
                for v in limits:
                    u = left + int((v + CENTER - x0 + 0.5) * zoom)
                    draw.line((u, top + 60, u, top + 254), fill="#93fff0", width=2)
                draw.rectangle(
                    (
                        left + (PATCH.start - x0) * zoom - 2,
                        top + (BAND.start - y0) * zoom - 2,
                        left + (PATCH.stop - x0) * zoom + 1,
                        top + (BAND.stop - y0) * zoom + 1,
                    ),
                    outline=GOLD,
                    width=3,
                )
            row = b["methods"][tag]
            pulse = row["observed"]["delta"]
            width = row["other"]["width"]["levels"][1]
            label(left, 531, f"亮跳 {pulse:+.2f}     左边缘 {width:.2f} px", 21, TEAL)
    draw.line((44, 572, 1470, 572), fill="#c7d6df", width=2)
    label(44, 609, "从测量区中点看光圈", 26)
    label(44, 656, "橙色区域的光线可以绕过假设的直柱。", 20, SUB)
    d = -5 - limits[0]
    for i, group in enumerate([a, b]):
        cx, cy = 194 + i * 360, 801
        r = group["source_radius"]["levels"][1]
        sz = int(round(r * 10))
        box = (cx - sz, cy - sz, cx + sz, cy + sz)
        draw.ellipse(box, fill=SKY)
        t = np.degrees(np.arccos(min(1, d / r)))
        draw.chord(box, start=180 - t, end=180 + t, fill=GOLD)
        draw.ellipse(box, outline=TEAL, width=2)
        line = cx - round(10 * d)
        draw.line((line, cy - 115, line, cy + 116), fill=TEAL, width=2)
        draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=TEAL)
        portion = 100 * disk_cdf(-d, r)
        label(cx, 949, f"K{group['k']}   半径 {r:.2f} px", 20, DARK, "mm")
        label(cx, 985, f"中点露出 {portion:.1f}%", 22, TEAL, "mm")
    draw.line((737, 612, 737, 999), fill="#c7d6df", width=2)
    label(782, 609, "同一原片下的两种假设", 26)
    label(782, 656, "仅替换柱后不可见的颜色，计算测量区亮跳。", 20, SUB)
    for i, g in enumerate([a, b]):
        y = 750 + 116 * i
        dark = g["independent"]["right"]["delta"]
        light = g["independent"]["left"]["delta"]
        label(785, y, f"K{g['k']}", 24)
        start = 894
        x1 = start + round(dark * 15)
        x2 = start + round(light * 15)
        draw.line((start, y, start + 510, y), fill=SKY, width=4)
        draw.line((x1, y, x2, y), fill="#519ba2", width=4)
        for x, level, color, shift, desc in [
            (x1, dark, TEAL, -34, "右侧延伸"),
            (x2, light, "#914406", 34, "左侧延伸"),
        ]:
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color)
            label(x, y + shift, f"{desc}  {level:.2f}", 19, color, "mm")
    label(782, 949, "两点代表示例场景，均无实拍真值。", 21, SUB)
    label(782, 985, "亮跳取第 27 帧减去 26、28 帧平均亮度。", 20, SUB)
    with (DEST / "OPPO-pillar-optics.png").open("xb") as stream:
        out.save(stream, format="PNG")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    panel()
