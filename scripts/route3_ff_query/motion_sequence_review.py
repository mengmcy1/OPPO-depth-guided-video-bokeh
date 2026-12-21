"""Encode synchronized 25-frame review panels, including failures. For display only."""

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as io
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .motion_consistency import with_change
from .motion_replay import COUNT
from .motion_sequence import unpack
from .motion_variants import frame_path, read_frames

CLIPS = [
    ("take-02", "dpL", "雪山与细杆", "观察杆后的雪山纹理", (558, 211)),
    ("take-26", "vda", "树影与栏杆", "留意右杆的残余边线", (556, 298)),
    ("take-18", "dpL", "狮子与瀑布", "第 7 帧左杆短暂漏检", (540, 273)),
    ("take-34", "vda", "花丛与小狗", "第 20 帧右杆覆盖骤减", (542, 260)),
    ("take-32", "vda", "长颈鹿与木柱", "留意左侧背景柱被误判为前挡", (395, 337)),
    ("libby", "vda", "隔栏奔跑", "实拍没有真值，注意柱子经过主体时的变化", (578, 306)),
]


def inputs(args, code, prior, j):
    if code == "libby":
        clips = read_frames(args.root / "real-motion" / code / f"{j:05}.npz")
        a = args.source / "eval" / code / "rgb" / f"{j:05}.jpg"
        b = args.data / "davis/renders/autoATB" / code / f"{j:05}.png"

        def load(path):
            return cv2.resize(cv2.imread(str(path)), (1024, 576), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]

        base = [load(a), clips["off"], load(b), clips["on"], clips["recovered"]]
    else:
        path = args.data / "more" / code
        clips, _ = unpack(frame_path(args.root / "sequence", code, prior, j))
        rgb = cv2.imread(str(path / f"input/{j+1:05}.png"))
        base = [
            cv2.resize(rgb, (1024, 576), interpolation=cv2.INTER_AREA)[:, :, ::-1],
            np.load(path / "target.npy", "r")[j],
            np.load(path / f"ATB-cluster-{prior}.npy", "r")[j],
            clips["on"], clips["motion_gs"],
        ]
    return base + [with_change(args.root / "time-cover", code, prior, j, base[-1])]


def build(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    large = ImageFont.truetype(str(args.font), 27, index=args.index)
    small = ImageFont.truetype(str(args.font), 21, index=args.index)
    fg, hint = "#eef2f7", "#8fe6ce"
    with io.get_writer(
        str(args.out), codec="libx264", fps=6.25, macro_block_size=None, pixelformat="yuv420p",
        quality=9, output_params=["-threads", "3", "-movflags", "+faststart"],
    ) as movie:
        for i, (code, prior, title, detail, (x, y)) in enumerate(CLIPS):
            real = code == "libby"
            cards = ["输入原片", "关闭 Query" if real else "光学参考", "Any-to-Bokeh",
                     "原版 Query", "前挡层 + 跨帧补色", "前挡层 + 跨帧补色 + 时序约束"]
            label = "VDA" if prior == "vda" else "Depth Pro 2 L"
            if not real:
                ctrl = json.loads((args.data / "more" / code / f"cluster-{prior}.json").read_text())
            page = Image.new("RGB", (1920, 864), "#0b141e")
            draw = ImageDraw.Draw(page)
            draw.text((20, 10), f"{i+1:02}　{title}　/　{label}", font=large, fill=fg)
            draw.text((735, 14), detail, font=small, fill=hint)
            for k, name in enumerate(cards):
                pos = ((k % 3) * 640 + 16, 58 + (k // 3) * 400)
                draw.text(pos, name, font=small, fill=hint if k >= 4 else fg)
            a, b = np.clip(x - 320, 0, 384), np.clip(y - 180, 0, 216)
            for j in range(COUNT):
                stage = page.copy()
                draw = ImageDraw.Draw(stage)
                amount = "主体跟焦" if real else f"拉焦 {ctrl['step'][j]*100:.0f}%"
                draw.text((1482, 14), amount, font=small, fill=fg)
                draw.text((1697, 14), f"帧 {j+1:02} / 25", font=small, fill=fg)
                draw.rectangle((0, 49, (j + 1) * 1920 // COUNT, 51), fill=hint)
                for k, rgb in enumerate(inputs(args, code, prior, j)):
                    if args.detail:
                        tile = rgb[b:b+360, a:a+640]
                    else:
                        tile = cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_AREA)
                    stage.paste(Image.fromarray(tile), ((k % 3)*640, 96 + (k // 3)*400))
                movie.append_data(np.asarray(stage))
            print(code, flush=True)
    check = cv2.VideoCapture(str(args.out))
    count = 0
    while True:
        ret, frame = check.read()
        if not ret:
            break
        if frame.shape[:2] != (864, 1920):
            raise ValueError(frame.shape)
        count += 1
    check.release()
    if count != len(CLIPS) * COUNT:
        raise ValueError("Incomplete review")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "source", "font", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--index", type=int, default=0, help="Face index for TTC fonts")
    p.add_argument("--detail", action="store_true")
    cv2.setNumThreads(1)
    build(p.parse_args())
