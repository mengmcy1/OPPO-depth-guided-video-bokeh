"""Reproducible review panels from rendered RGB arrays; no retouching."""

from argparse import ArgumentParser
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FF = ROOT / "outputs/route3-feedforward-2026-12-16"
OUT = ROOT / "outputs/route3-v2data-h2-layered-2026-12-16"
PAIR = ROOT / "outputs/route3-v2data-stage1-da3-farhyp-2026-11-30-01/optical-support"
CLIP = ROOT / "outputs/route3-v2data-A-video-2026-12-08/films"
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
PALETTE = (15, 23, 33)
ACCENT = (107, 227, 198)


def text(canvas, xy, label, size=21, color=(235, 242, 250)):
    font = ImageFont.truetype(str(FONT), size, index=2)
    ImageDraw.Draw(canvas).text(xy, label, font=font, fill=color, anchor="lm")


def u8(img):
    return np.rint(img.clip(0, 1) * 255).astype("uint8") if img.dtype != np.uint8 else img


def grid(title, labels, rows, w=360, sub="", line_height=42):
    h = round(rows[0][0].shape[0] / rows[0][0].shape[1] * w)
    pad = 12
    top = 114 if sub else 82
    canvas = Image.new("RGB", ((w + pad) * len(labels) + pad, top + (h + pad) * len(rows)), PALETTE)
    text(canvas, (pad, 23), title, 23, ACCENT)
    if sub:
        text(canvas, (pad, 56), sub, 17)
    for j, label in enumerate(labels):
        text(canvas, (pad + j * (w + pad), top - line_height // 2), label, 18)
    for i, row in enumerate(rows):
        for j, img in enumerate(row):
            a = Image.fromarray(u8(img)).convert("RGB")
            a = a.resize((w, h), Image.Resampling.LANCZOS)
            canvas.paste(a, (pad + j * (w + pad), top + i * (h + pad)))
    return canvas


def video_frames(path, count):
    v = cv2.VideoCapture(str(path))
    frames = []
    for i in range(count):
        ok, x = v.read()
        if not ok:
            raise ValueError(f"Incomplete preview at {i}")
        frames.append(x[:, :, ::-1].copy())
    v.release()
    return frames


def writer(path, fps):
    return imageio.get_writer(
        str(path), fps=fps, codec="libx264", quality=9, macro_block_size=None, output_params=["-threads", "3"]
    )


def real():
    near, far, raw = [video_frames(FF / f / "bokeh.mp4", 22) for f in ("swan-near", "swan-far", "swan")]
    side = FF / "panels"
    side.mkdir(exist_ok=True)
    rows = []
    with writer(side / "refocus.mp4", 8) as out:
        for i in range(22):
            rgb = np.load(FF / "swan/inputs" / f"{i:06}.npy")[112:-112]
            panel = grid(
                "同一段视频重新对焦    /    DAVIS  ·  blackswan     f/1.4",
                ["输入画面", "跟焦天鹅", "对焦远处"],
                [[rgb, near[i], far[i]]],
                512,
                f"第 {i + 1:02d} 帧   ·   22 帧按每秒 8 帧慢放   ·   两种焦点共用同一份三维表示   ·   预测相机参数",
            )
            out.append_data(np.asarray(panel))
            if i == 10:
                panel.save(side / "refocus.png")
            if i in (0, 10, 11, 21):
                rows.append([x[10:134, 175:361] for x in (rgb, raw[i], near[i], far[i])])
    grid(
        "主体轮廓检查    /    第 1、11、12、22 帧",
        ["输入画面", "点对焦", "跟踪主体并压缩深度范围", "对焦远处"],
        rows,
        310,
        "两列近焦均来自第一版预测头。跟踪使用首帧一个点，未读取视频标注。",
    ).save(side / "subject.png")


def case_image(name, key, method):
    if method == "truth":
        with np.load(PAIR / name / "f030.npz") as a:
            return a[key + "/truth"]
    if method == "E1":
        p = OUT / "scores" / name / "f030/E1/A" / (key + "-P.npy")
    else:
        folder, branch = method.split("/")
        p = FF / folder / name / "f030" / (key + "-" + branch + ".npy")
    return np.load(p)


def compare_frames():
    side = FF / "panels"
    side.mkdir(exist_ok=True)
    for code in range(15):
        name = next((FF / "evaluation").glob(f"development-{code:03d}-*")).name
        rows = []
        for i in [1] if code == 10 else [0, 1]:
            key = f"f030-focus{i}-N1.4"
            variants = ["E1", "evaluation/layers", "evaluation-v3/layers", "gate-v3/gated", "truth"]
            row = [case_image(name, key, v) for v in variants]
            rows.append(row)
            if code in (2, 4, 5, 14):
                y, x = {2: (370, 130), 4: (155, 40), 5: (175, 120), 14: (265, 80)}[code]
                rows.append([v[y : y + 140, x : x + 140] for v in row])
        grid(
            f"dev{code:03d}   /   f030    f/1.4    按各自深度对焦",
            ["原 E1 与 F2", "前馈第一版", "前馈颜色增强版", "颜色增强版与离焦门控", "Cycles 参考"],
            rows,
            300,
            "近焦主体无效，只评远焦" if code == 10 else "上组为近焦，下组为远焦。局部图使用相同裁剪。",
        ).save(side / f"dev{code:03d}.png")
    rows = []
    for code in (2, 4, 5, 14):
        name = next((FF / "evaluation").glob(f"development-{code:03d}-*")).name
        rows.append(
            [
                case_image(name, "f030-focus1-N1.4", m)
                for m in ["E1", "evaluation-v3/layers", "gate-v3/gated", "truth"]
            ]
        )
    grid(
        "远焦对照   /   同一焦点主体    f/1.4",
        ["原 E1 与 F2", "颜色增强版", "颜色增强版与离焦门控", "Cycles 参考"],
        rows,
        350,
        "从上到下依次为 dev002、004、005、014。末行保留退化案例。",
    ).save(side / "hard.png")


def revisions():
    side = FF / "panels"
    side.mkdir(exist_ok=True)
    for focus in (0, 1):
        imgs = []
        for code in ("002", "004", "005", "011", "014"):
            name = next((FF / "evaluation-v4").glob(f"development-{code}-*")).name
            key = f"f030-focus{focus}-N1.4"
            row = [
                case_image(name, key, m)
                for m in ("E1", "evaluation-v3/layers", "evaluation-v4/layers", "truth")
            ]
            imgs.append(row)
        grid(
            ("远焦" if focus else "近焦") + "   /   开发集   f030   f/1.4",
            ["原 E1 与 F2", "前馈 2,400 步", "前馈 7,200 步", "Cycles 参考"],
            imgs,
            336,
            "从上到下依次为 dev002、004、005、011、014。后两行保留远焦退化案例。",
        ).save(side / f"trained-{focus}.png")
    with writer(side / "networks.mp4", 6) as out:
        for code in ("004", "005", "010"):
            name = next((FF / "sequences-v4").glob(f"development-{code}-*")).name
            for i in range(25, 36):
                file = f"f{i:03d}.npz"
                with (
                    np.load(FF / "sequences" / name / file) as a,
                    np.load(FF / "sequences-v3" / name / file) as b,
                    np.load(FF / "sequences-v4" / name / file) as c,
                    np.load(CLIP / name / file) as t,
                ):
                    imgs = [a["P-layers"], b["P-layers"], c["P-layers"], t["GT_tracking"]]
                frame = grid(
                    f"连续帧   /   dev{code}    f{i:03d}    远焦    f/1.4",
                    ["原始训练", "颜色增强 2,400 步", "颜色增强 7,200 步", "Cycles 参考"],
                    [imgs],
                    352,
                    "每段 11 帧，按每秒 6 帧慢放。三列预测使用同一主体和各自的预测对焦距离。",
                )
                out.append_data(np.asarray(frame))


def sequence():
    side = FF / "panels"
    side.mkdir(exist_ok=True)
    with writer(side / "temporal.mp4", 6) as out:
        for code in ("004", "005", "010"):
            name = next((FF / "sequences-v3").glob(f"development-{code}-*")).name
            for i in range(25, 36):
                file = f"f{i:03d}.npz"
                with (
                    np.load(FF / "sequences" / name / file) as a,
                    np.load(FF / "sequences-v3" / name / file) as b,
                    np.load(CLIP / name / file) as t,
                ):
                    imgs = [a["P-layers"], b["P-layers"], b["P-gated"], t["GT_tracking"]]
                frame = grid(
                    f"连续帧   /   dev{code}    f{i:03d}    远焦    f/1.4",
                    ["第一版", "颜色增强版", "颜色增强版与离焦门控", "Cycles 参考"],
                    [imgs],
                    352,
                    "每段 11 帧，按每秒 6 帧慢放。三列预测使用同一主体和各自的预测对焦距离。",
                )
                out.append_data(np.asarray(frame))


def automatic():
    near, far = [video_frames(FF / f / "bokeh.mp4", 22) for f in ("auto-near", "auto-far")]
    side = FF / "panels"
    side.mkdir(exist_ok=True)
    with writer(side / "automatic.mp4", 8) as out:
        for i in range(22):
            rgb = np.load(FF / "auto-near/inputs" / f"{i:06}.npy")[112:-112]
            frame = grid(
                "前馈视频虚化   /   DAVIS  ·  blackswan     f/1.4",
                ["输入画面", "对焦天鹅", "对焦岸边"],
                [[rgb, near[i], far[i]]],
                512,
                f"第 {i + 1:02d} 帧   ·   原型默认权重 v3   ·   共用同一份三维表示   ·   两个固定画面坐标选焦   ·   未使用分割模型   ·   慢放",
            )
            out.append_data(np.asarray(frame))
            if i == 10:
                frame.save(side / "automatic.png")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("task", choices=["real", "sequence", "frames", "revisions", "automatic"])
    {
        "real": real,
        "sequence": sequence,
        "frames": compare_frames,
        "revisions": revisions,
        "automatic": automatic,
    }[p.parse_args().task]()
