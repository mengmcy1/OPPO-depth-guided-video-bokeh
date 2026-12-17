"""Combine the archived optical control and the order-swap studies for visual inspection."""

import itertools

import cv2
import numpy as np

from route3_ff_motion.near_balance import DEST
from route3_ff_motion.rack_atb import OUT, source
from route3_ff_motion.rack_gallery import pack, rgb, write_review
from route3_ff_motion.rack_probe import resize
from route3_ff_motion.rack_scene import FOCUS, LEAVES
from route3_ff_motion.rack_stress import inputs
from route3_ff_motion.stability import read

LEGEND = {
    "balanced": ["增加背景监督", "单项权重对照", "正例与原实验完全相同。增加杆外区域的损失权重。"],
    "linked": ["局部修正", "限制在相连区域", "用新的背景监督版本，只修正经过主体缺口的预测区域。"],
    "empty": ["同图去杆", "配对训练", "训练时同时给模型一张没有前置杆的原图，要求它不预测近物。"],
    "rear": ["同杆换层", "配对训练", "在相同位置把杆换到主体后面或移走。要求模型辨认它是否挡住主体。"],
    "old": ["原三层", "保留深度约束", "之前的近层。缺少前方深度证据时不能生成覆盖。"],
}
ORDER = ["rear", "empty", "balanced", "linked", "free", "old"]


def merge(images, pairs):
    for k, v in pairs.items():
        if k in images:
            np.testing.assert_array_equal(v, images[k])
        images[k] = v


def real(name):
    frames = []
    for frame in (26, 27, 28):
        raw = resize(rgb(source("libby") / f"input/{frame:05d}.png"))
        file = f"{name}-{frame:02d}.png"
        prev = np.vsplit(rgb(OUT / "layer-review" / file), 8)
        images = dict(raw=prev[0], ATB=prev[1], old=prev[3], free=prev[4])
        for d in ("score", "counter"):
            views = np.vsplit(rgb(DEST / d / file), 5)
            merge(images, dict(zip(["raw", *read(DEST / d / "libby.json")["keys"]], views, strict=True)))
        frames.append(pack(frame, raw, images, FOCUS if name == "post" else LEAVES))
    post = name == "post"
    return dict(
        key=name,
        short="隔栏第 27 帧" if post else "右上叶片",
        title="拉焦末段 · " + ("绿柱与狗的后腿" if post else "枝叶与树干"),
        frames=frames,
        kind="实拍 · 576p",
        left="old",
        modes=ORDER,
        note="比较柱内那条斜纹是否忽亮忽暗。原片已有纹理和运动模糊。"
        if post
        else "观察近处叶片和树干有没有残留的锐利轮廓。",
    )


def synth(code, short, note):
    centre = round(read(source("sequence-" + code[-2:]) / "scene.json")["pole_x"] * 0.8)
    wide = code.startswith("sequence")
    if wide:
        raw = resize(rgb(source(code) / "input/00006.png"))
        ref = np.hsplit(rgb(OUT / f"quality/{code}-06.png"), 6)
        box = (centre - 89, 124, 178, 328)
        images = dict(zip(["raw", "ref", "ATB", "two", "old"], [v[16:344] for v in ref[:5]], strict=True))
    else:
        raw = resize(next(itertools.islice(inputs(code), 5, 6)))
        box = (centre - 140, 124, 280, 328)
        ref = [
            v[28:356, 32:312]
            for row in np.vsplit(rgb(OUT / f"stress/{code}-06.png"), 2)
            for v in np.hsplit(row, 3)
        ]
        images = dict(zip(["raw", "ref", "ATB", "two", "threshold", "old"], ref, strict=True))
    for d in ("score", "counter"):
        full = rgb(DEST / d / (code + ".png"))
        views = [v[:, 51:229] if wide else v for row in np.vsplit(full, 2) for v in np.hsplit(row, 3)]
        names = read(DEST / d / (code + ".json"))["keys"]
        merge(images, dict(zip(["raw", "ref", *names], views, strict=True)))
    return dict(
        key=code,
        short=short,
        title=short + " · 拉焦中点",
        frames=[pack(6, raw, images, box)],
        kind="同素材对照 · 576p",
        left="old",
        modes=ORDER + ["two"],
        note=note,
    )


def main():
    cv2.setNumThreads(1)
    scenes = [
        ("thin-03", "细绿杆", "看动物背部前那条清晰的绿线，检查换层训练后它是否自然散开。"),
        ("thin-11", "细紫杆", "杆横跨主体与背景，注意两段是否有不自然的接头。"),
        ("slant-11", "斜杆", "对照紫色斜杆的清晰度与两侧轮廓，观察颜色有没有渗入主体。"),
        ("sequence-07", "绿杆在前", "原宽度，绿杆在主体前面。与后置版比较深浅关系。"),
        (
            "behind-07",
            "绿杆在后",
            "颜色和宽度相同，绿杆只从腿间和头顶露出。此处强制使用三层。自动判断会回退到两层。",
        ),
        ("sequence-11", "紫杆在前", "看主体前面那一段的弥散范围与背景纹理。"),
        ("behind-11", "紫杆在后", "强制使用三层的反例。注意是否把贴在远处的杆重新画到前面。"),
    ]
    entries = [synth(*s) for s in scenes] + [real("post"), real("leaves")]
    write_review(DEST / "OPPO-layer-order.html", entries, extra=LEGEND)


if __name__ == "__main__":
    main()
