"""Synchronized real crops at native strengths. No dynamic media downloads."""

import cv2
import numpy as np
from route3_ff_atb import OUT
from route3_ff_visuals import grid, writer

from route3_ff_motion.camera_review import check_mp4
from route3_ff_motion.input_aperture_equal import DEST
from route3_ff_motion.input_aperture_strength import SAVE, SHOTS, key, locations, rect
from route3_ff_motion.post_review import frame
from route3_ff_motion.rack_gallery import rgb, write_review
from route3_ff_motion.stability import read

PAGE = DEST / "OPPO-input-strength.html"
MOVIE = DEST / "OPPO-post-strong.mp4"
TAGS = {
    "selected": ["内外采样", "补偿前", "原高斯加近物颜色响应，未加本轮的已有虚化补偿。"],
    "uniform": ["统一调光圈", "一次渲染", "全片缩小同一个比例。运动模糊会影响估计。"],
    "dual": ["交界融合", "两次渲染", "按预测的离焦跨度在两份光圈成片和原片之间融合。"],
    "single": ["局部调视差", "一次渲染", "局部调整离焦强度，再混回部分原片。与两次渲染的遮挡顺序可能不同。"],
}
NOTES = {
    "dog": ("跑犬", "看浅色小腿伸到草地前时有没有白线，原片也有明显拖影。"),
    "goat": ("山羊", "看石头边缘有没有一圈半透明的亮边。"),
    "swan": ("天鹅", "看颈部外轮廓和绿色背景的颗粒。"),
    "libby": ("隔栏", "注意第 27 帧靠近浅色后腿的柱心颜色。画面按柱子对齐，真实环境还包含倾斜的网纹。"),
}


def pack(name, k):
    rec = read(SAVE / f"{name}-{k}.json")
    label, caption = NOTES[name]
    names = [j for j, *_ in locations()] if name == "libby" else range(SHOTS[name] - 1, SHOTS[name] + 2)
    frames = []
    modes = ["single", "uniform", "dual"]
    if rec["angular"]:
        modes.append("selected")
    for j in names:
        full = rgb(OUT / name / f"input/{j:05d}.png")
        x, y, _, _ = rect(name, j)
        with np.load(key(name, k, j)) as z:
            values = {l: z[l] for l in ["raw", "ATB", "S32", *modes]}
        frames.append(frame(j, full, values, x, y, True))
    title = label + (" · 强档" if k == 32 else " · 标准档")
    desc = f"背景半径中位 {rec['radius']:.2f} px。统一补偿后新增半径保留 {100 * rec['remaining']:.1f}%。"
    return dict(
        key=f"{name}-{k}",
        short=title if name == "libby" else label,
        title=title + ("　·　近物响应已启用" if rec["angular"] else ""),
        kind=f"实拍 · K {k} · 720p",
        frames=frames,
        left="S32",
        modes=modes,
        note=desc + caption,
    )


def movie():
    with writer(MOVIE, 4) as stream:
        for j, *_ in locations():
            rows = []
            for k in (16, 32):
                with np.load(key("libby", k, j)) as z:
                    rows.append([z[a] for a in ("raw", "ATB", "S32", "selected", "single")])
            sheet = grid(
                f"实拍隔栏   /    第 {j} 帧",
                ["原片", "ATB", "原固定跟焦", "内外采样", "内外采样 + 局部调整"],
                rows,
                w=288,
                sub="上排 K 16，背景半径约 2 px。下排 K 32，背景半径约 4 px。两排均对齐绿柱。",
            )
            stream.append_data(np.asarray(sheet))
    check_mp4(MOVIE, 8, size=sheet.size)


def main():
    cv2.setNumThreads(1)
    if PAGE.exists() or MOVIE.exists():
        raise FileExistsError(DEST)
    items = [pack("libby", k) for k in (16, 32)] + [pack(name, 16) for name in ("dog", "goat", "swan")]
    movie()
    write_review(
        PAGE,
        items,
        extra=TAGS,
        caption="实拍没有光学真值。第三栏是原固定跟焦。右栏在识别出近物时叠加内外采样，可切换到补偿前复核。所有裁块无损。ATB 从 576p 放大到 720p。",
    )


if __name__ == "__main__":
    main()
