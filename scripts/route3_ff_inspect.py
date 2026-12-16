"""Offline synchronized comparison of rendered observations, with no server or telemetry."""

import base64
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from route3_ff_visuals import grid

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/route3-ff-optical-2026-12-16"
PREV = ROOT / "outputs/route3-feedforward-2026-12-16"
ARCHIVE = ROOT / "outputs/route3-v2data-A-video-2026-12-08/films"


def frames(key):
    v = cv2.VideoCapture(str(OUT / key / "bokeh.mp4"))
    data = []
    for _ in range(22):
        ok, im = v.read()
        if not ok or im.shape != (720, 1280, 3):
            raise ValueError("Expected 22 complete 720p frames")
        data.append(im[:, :, ::-1].copy())
    v.release()
    return data


def raw(code, count=22):
    folder = (
        ROOT
        / "data/raw/DAVIS-2017/DAVIS/JPEGImages/Full-Resolution"
        / ("blackswan" if code == "swan" else "dog")
    )
    return [
        cv2.resize(cv2.imread(str(p)), (1280, 720), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        for p in sorted(folder.glob("*.jpg"))[:count]
    ]


def webp(img):
    pixels = img if img.dtype == np.uint8 else np.rint(img.clip(0, 1) * 255).astype("uint8")
    ok, encoded = cv2.imencode(".webp", pixels[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 87])
    assert ok
    return base64.b64encode(encoded).decode("ascii")


def label_real(code):
    views = [frames(v + "-" + code) for v in ("natural", "extend", "lock", "hd")] + [raw(code)]
    tracks = [
        json.loads((OUT / (name + "-" + code) / "render.json").read_text()) for name in ("natural", "extend")
    ]
    assert [v["focus"] for v in tracks[0]["frames"]] == [v["focus"] for v in tracks[1]["frames"]]
    return views


def payload():
    data = []
    for name, code, location, note in [
        ("黑天鹅", "swan", [0.55, 0.27], "看眼睛、喙尖和脖子边缘，再看水面和叶子是否跟着变清楚。"),
        ("跑犬", "dog", [0.48, 0.52], "看鼻尖、胸前的长毛和四肢。留意头部靠近镜头时，身体是否显得过平。"),
    ]:
        data.append(
            {
                "title": name,
                "origin": 1,
                "zoom": location,
                "labels": ["A · 自然跟焦", "B · 主体清晰保护", "保护但未修补背景", "固定点对焦", "原始画面"],
                "note": note
                + "  A、B 共用跟踪掩码、焦点和外侧背景修补规则。B 将主体相对中位深度的弥散半径限制在 0.5 px 以内。",
                "meta": "DAVIS   /   1280 × 720   /   f/1.4   /   32 个光圈采样点",
                "images": [[webp(img) for img in track] for track in label_real(code)],
            }
        )
    for code, label, point in [
        ("004", "细网格", [0.23, 0.44]),
        ("005", "绿杆", [0.31, 0.40]),
        ("010", "标牌", [0.21, 0.45]),
    ]:
        scene = next((OUT / "seam").glob("development-" + code + "-*"))
        arrays = [[], [], []]
        for f in range(25, 36):
            with np.load(scene / f"f{f:03d}.npz") as z, np.load(ARCHIVE / scene.name / f"f{f:03d}.npz") as gt:
                for arr, im in zip(arrays, [z["P-hard"], z["P-bridge"], gt["GT_tracking"]], strict=True):
                    arr.append(webp(im))
        data.append(
            {
                "title": label,
                "origin": 25,
                "zoom": point,
                "labels": ["A · 分窗直切", "B · 跨窗融合", "Cycles 参考"],
                "note": "观察第 30 至 31 帧过渡。两组共用 v3，在相同主体上各自选焦。B 增加一个重叠窗口，仅融合相同时间的预测。",
                "meta": f"dev{code}   /   512 × 512   /   f/1.4   /   64 个光圈采样点",
                "images": arrays,
            }
        )
    return data


def contact_sheet():
    crops = []
    for key in ("swan", "dog"):
        frames_ab = label_real(key)
        for i in [1, 11, 20]:
            if key == "swan":
                left = 548 if i < 6 else 598
                top = 60
            else:
                left = 552 if i < 6 else 392 if i < 16 else 421
                top = 193 if i < 6 else 278 if i < 16 else 314
            crops.append(
                [
                    track[i][top : top + 220, left : left + 332]
                    for track in [frames_ab[-1], frames_ab[0], frames_ab[1]]
                ]
            )
    grid(
        "主体清晰度复核     /     同一追踪掩码和焦点",
        ["原始画面", "A   自然跟焦", "B   主体清晰保护"],
        crops,
        364,
        "黑天鹅与跑犬各取第 2、12、21 帧。相同区域裁剪，B 压缩主体内部的深度范围。",
    ).save(OUT / "subject.png")


def film():
    with imageio.get_writer(
        str(OUT / "tracking.mp4"),
        fps=8,
        codec="libx264",
        quality=9,
        macro_block_size=None,
        output_params=["-threads", "2"],
    ) as writer:
        for name, key in [("黑天鹅", "swan"), ("跑犬", "dog")]:
            tracks = label_real(key)
            for i in range(22):
                x = 520 if key == "swan" else round(np.interp(i, [0, 11, 21], [478, 321, 356]))
                y = 35 if key == "swan" else round(np.interp(i, [0, 11, 21], [163, 253, 298]))
                row = [track[i] for track in tracks[:2]]
                local = []
                for im in row:
                    crop = im[y : y + 270, x : x + 480]
                    local.append(crop)
                panel = grid(
                    f"同焦点对照    /    {name}     第 {i + 1:02d} 帧    ·    f/1.4",
                    ["A    自然跟焦", "B    主体清晰保护"],
                    [row, local],
                    720,
                    "上排为整幅画面，下排为同位置局部放大。以每秒 8 帧慢放。",
                )
                writer.append_data(np.asarray(panel))


def build():
    cv2.setNumThreads(1)
    contact_sheet()
    film()
    html = Path(__file__).with_name("route3_ff_inspect.html").read_text()
    rendered = html.replace("__CLIPS__", json.dumps(payload(), ensure_ascii=False, separators=(",", ":")))
    with (OUT / "review.html").open("x") as f:
        f.write(rendered)


if __name__ == "__main__":
    build()
