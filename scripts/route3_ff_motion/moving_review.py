"""Side-by-side audit with original, correlated reference and ATB before aperture estimates."""

import cv2
import numpy as np
from route3_ff_visuals import grid, writer

from route3_ff_motion.camera_review import check_mp4, url
from route3_ff_motion.moving_source import DEST, expose_frame, planes
from route3_ff_motion.near_film import preview
from route3_ff_motion.rack_gallery import rgb, write_review
from route3_ff_motion.rack_probe import resize
from route3_ff_motion.stability import read

LEGEND = {
    "tracked": ["原跨帧版", "按重叠关联", "在原像素位置检查相邻帧重叠。"],
    "motion": [
        "位移修正",
        "先对齐再关联",
        "未匹配区域按中心估计平移，再检查是否有唯一对应。颜色与深度来自当前帧。",
    ],
    "auto": ["原自动版", "按视频决定层数", "只判断整段是否使用第三层。"],
}
TITLES = {"07": "绿杆右移", "11": "紫杆左移", "03": "未检出前杆", "15": "未启用薄层"}
MOVIE = DEST / "OPPO-moving-posts.mp4"
HTML = DEST / "OPPO-moving-posts.html"


def clip(suffix, out):
    key = "moving-" + suffix
    scene = planes(key)
    center = round(0.8 * scene[0]["pole_x"])
    left, top = center - 132, 132
    path = DEST / (key + "-reel.npz")
    stats = read(DEST / (key + ".json"))
    if path.exists():
        with np.load(path) as z:
            strips = z["views"]
        pairs = list(enumerate(strips))
    else:
        pairs = [(i, rgb(DEST / f"{key}-{i + 1:02d}.png")) for i in (0, 5, 10)]
    frames = []
    for j, strip in pairs:
        full = resize(expose_frame(scene, j))
        raw, truth, atb, auto, old, new = np.hsplit(strip, 6)
        np.testing.assert_array_equal(raw, full[top : top + 312, left : left + 264])
        np.testing.assert_array_equal(auto, old)
        support = dict(raw=raw, ref=truth, ATB=atb, tracked=old, motion=new)
        frames.append(
            dict(
                n=j + 1,
                context=url(cv2.resize(full, (384, 216), interpolation=cv2.INTER_AREA), ".jpg"),
                box=[left / 1024, top / 576, 264 / 1024, 312 / 576],
                images={k: preview(v, j == 5) for k, v in support.items()},
            )
        )
        if path.exists():
            frame = grid(
                TITLES[suffix] + f"    /    第 {j + 1:02d} 帧",
                ["原片", "光学参考", "ATB", "原跨帧版", "位移修正"],
                [list(support.values())],
                w=264,
                sub="输入杆宽 6 px，横移 6 px / 帧    ·    720p 输入，576p 渲染    ·    第 2–10 帧从主体拉向背景",
            )
            out.append_data(np.asarray(frame))
    if stats["tracks"]["aligned"]["used"]:
        note = "杆与主体反向移动。比较杆在主体前和背景前两个部分的宽度，注意杆是否在移动中突然变清晰。"
    elif not stats["decision"]["auto"]:
        note = "全片的深度证据未连续满足条件。两个版本均保留两层，前杆仍过清晰。"
    else:
        note = "第三层已经启用，但额外修正没有找到满足条件的薄层轨迹，保留原三层。"
    return dict(
        key=key,
        short=TITLES[suffix],
        title=TITLES[suffix] + " · " + suffix,
        kind="合成 · 移动遮挡 · " + str(len(pairs)) + " 帧",
        frames=frames,
        left="tracked",
        modes=["motion", "tracked"],
        note=note,
    )


def main():
    cv2.setNumThreads(1)
    if MOVIE.exists() or HTML.exists():
        raise FileExistsError(MOVIE)
    entries = []
    with writer(MOVIE, 5) as video:
        for suffix in TITLES:
            entries.append(clip(suffix, video))
            print(suffix, len(entries[-1]["frames"]), flush=True)
    check_mp4(MOVIE, 22, size=(1392, 438))
    write_review(
        HTML,
        entries,
        extra=LEGEND,
        caption="前两段保留 11 帧，后两段保留起点、中点和终点。第 6 帧使用无损裁块。其他帧为压缩预览。图像来自 576p 直接渲染。",
    )


if __name__ == "__main__":
    main()
