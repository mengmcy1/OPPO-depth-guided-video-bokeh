"""Offline native-pixel inspection of the rack-focus and fixed-focus controls."""

import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from route3_ff_motion.camera_review import url
from route3_ff_motion.rack_atb import OUT, source
from route3_ff_motion.rack_scene import DEST, FOCUS, LEAVES
from route3_ff_motion.rack_stress import inputs
from route3_ff_motion.stability import PREVIOUS, read

FILE = DEST / "OPPO-focus-layers.html"


def rgb(filename):
    data = cv2.imread(str(filename))
    if data is None:
        raise OSError(filename)
    return data[:, :, ::-1].copy()


def pack(n, raw, views, box):
    x, y, w, h = box
    rows, cols = raw.shape[:2]
    assert all(v.shape == (h, w, 3) for v in views.values())
    np.testing.assert_array_equal(raw[y : y + h, x : x + w], views["raw"])
    return dict(
        n=n,
        box=[x / cols, y / rows, w / cols, h / rows],
        context=url(cv2.resize(raw, (384, 216), interpolation=cv2.INTER_AREA), ".jpg"),
        images={k: url(v) for k, v in views.items()},
    )


def fixed():
    strips = np.vsplit(rgb(OUT / "fixed/post.png"), 3)
    frames = []
    for n, strip in enumerate(strips, 26):
        exposure = rgb(source("libby") / f"input/{n:05d}.png")
        with np.load(PREVIOUS / f"show/libby-{n:03d}.npz") as z:
            y, x, h, w = map(int, z["box"])
        versions = dict(
            zip(("raw", "ATB", "S32", "two", "threshold", "three"), np.hsplit(strip, 6), strict=True)
        )
        frames.append(pack(n, exposure, versions, (x, y, w, h)))
    return dict(
        key="hold",
        short="原跟焦 · 绿柱",
        title="始终对焦奔跑的狗",
        kind="实拍 · 原强度 · 720p",
        frames=frames,
        left="S32",
        modes=["three", "two", "threshold", "S32"],
        note="绿柱上原本就有斜纹。第 27 帧附近，三层版的柱内变化高于旧版。两层版的柱子偏清晰，变化量低也可能是虚化不足。",
    )


def libby(kind):
    names = read(DEST / "libby.json")["keys"]
    frames = []
    for n in (26, 27, 28):
        exposure = cv2.resize(
            rgb(source("libby") / f"input/{n:05d}.png"), (1024, 576), interpolation=cv2.INTER_AREA
        )
        views = dict(zip(names, np.vsplit(rgb(DEST / f"{kind}-{n:02d}.png"), len(names)), strict=True))
        frames.append(pack(n, exposure, views, FOCUS if kind == "post" else LEAVES))
    first = kind == "post"
    return dict(
        key=kind,
        short="拉焦 · 绿柱" if first else "拉焦 · 叶缘",
        title="焦点正在由狗移向背景" if first else "画面上方未点选的枝叶",
        kind="实拍 · 拉焦末段 · 576p",
        frames=frames,
        left="two",
        modes=["three", "free", "gap", "component", "uncertain", "two"],
        note="看绿柱遮住后腿时的颜色和透光。第 28 帧镜头到达背景焦点。"
        if first
        else "看叶片尖端是否还像剪纸。第三层的任务是让叶片自然失焦，保留它们在墙前的遮挡。",
    )


def wide(code, label, note):
    cx = round(read(source(code) / "scene.json")["pole_x"] * 0.8)
    frames = []
    for n in (1, 6, 11):
        img = rgb(OUT / f"quality/{code}-{n:02d}.png")
        raw = cv2.resize(rgb(source(code) / f"input/{n:05d}.png"), (1024, 576), interpolation=cv2.INTER_AREA)
        v = dict(zip(("raw", "ref", "ATB", "two", "three", "pull"), np.hsplit(img, 6), strict=True))
        frames.append(pack(n, raw, v, (cx - 89, 108, 178, 360)))
    return dict(
        key=code,
        short=label,
        title=f"{label} · 主体、中间焦点、背景",
        kind="合成 · 三阶段 · 576p",
        frames=frames,
        left="two",
        modes=["three", "pull", "two"],
        note=note,
    )


def change(code, label, note):
    cx = round(read(source("sequence-" + code[-2:]) / "scene.json")["pole_x"] * 0.8)
    raw = cv2.resize(next(itertools.islice(inputs(code), 5, 6)), (1024, 576), interpolation=cv2.INTER_AREA)
    z = rgb(OUT / f"stress/{code}-06.png")
    x = dict(
        zip(
            ("raw", "ref", "ATB", "two", "threshold", "three"),
            [v for row in np.vsplit(z, 2) for v in np.hsplit(row, 3)],
            strict=True,
        )
    )
    if code.startswith("behind"):
        dims = (cx - 172, 96, 344, 384)
        modes = ["three", "threshold", "two"]
    else:
        dims = (cx - 140, 124, 280, 328)
        x = {k: v[28:356, 32:312] for k, v in x.items()}
        y = rgb(OUT / f"weak-study/{code}.png")
        u = rgb(OUT / f"local-study/{code}.png")
        for grid, names in (
            (y, ("raw", "ref", "three", "", "free", "")),
            (u, ("raw", "ref", "three", "gap", "component", "uncertain")),
        ):
            for name, im in zip(
                names, [v for row in np.vsplit(grid, 2) for v in np.hsplit(row, 3)], strict=True
            ):
                if name in x:
                    np.testing.assert_array_equal(x[name], im)
                elif name:
                    x[name] = im
        modes = ["component", "gap", "uncertain", "free", "three", "threshold", "two"]
    return dict(
        key=code,
        short=label,
        title=label + " · 中间焦点",
        kind="合成改动 · 576p",
        frames=[pack(6, raw, x, dims)],
        left="two" if code.startswith("behind") else "three",
        modes=modes,
        note=note,
    )


def main():
    cv2.setNumThreads(1)
    entries = [
        fixed(),
        libby("post"),
        libby("leaves"),
        wide(
            "sequence-07", "绿杆", "杆始终在主体前方。第 6 帧比较杆的宽度与两侧颜色，右栏可切换相同分层的反查。"
        ),
        wide("sequence-15", "红杆", "原四段中第三层的杆边得分最低。注意右侧岩壁的清晰程度。"),
        change("thin-03", "细绿杆", "原分层只恢复了部分遮挡。观察更细的杆是否仍有一条过亮的实线。"),
        change("thin-11", "细紫杆", "将原杆从 28 像素缩到 6 像素。检查主体前和背景前的两段是否一起散开。"),
        change("slant-11", "斜杆", "只改变杆的角度和宽度。检查沿预测区域扩展后颜色是否越出斜杆。"),
        change(
            "behind-07", "杆在后方", "同色杆改到主体和背景之间。自动版保留两层，右栏展示强制使用近层的实验。"
        ),
    ]
    write_review(FILE, entries)


def write_review(file, entries, *, extra=None, caption=None):
    template = Path(__file__).with_suffix(".html").read_text()
    style = (
        Path(__file__).with_name("near_review.html").read_text().split("<style>", 1)[1].split("</style>", 1)[0]
    )
    html = template.replace("__BASE_STYLE__", style).replace(
        "__DATA__", json.dumps(entries, ensure_ascii=False, separators=(",", ":"))
    )
    html = html.replace("__ADDITIONS__", json.dumps(extra or {}, ensure_ascii=False))
    if caption is not None:
        start = html.index("实拍没有真值。固定跟焦")
        end = html.index("</footer>", start)
        html = html[:start] + caption + html[end:]
    with file.open("x", encoding="utf-8") as out:
        out.write(html)
    print(file.stat().st_size, len(entries), sum(len(r["frames"]) for r in entries))


if __name__ == "__main__":
    main()
