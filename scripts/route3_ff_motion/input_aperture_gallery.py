"""Still and moving occluder inspection with matching reference frames."""

import cv2
import numpy as np
from route3_ff_visuals import grid

from route3_ff_motion.camera_review import url
from route3_ff_motion.input_aperture_equal import DEST, OUT
from route3_ff_motion.moving_source import CODES, expose_frame, planes
from route3_ff_motion.near_film import preview
from route3_ff_motion.post_factors import COORDS
from route3_ff_motion.post_factors import DEST as PRIOR
from route3_ff_motion.post_review import LEGEND, frame
from route3_ff_motion.rack_atb import source
from route3_ff_motion.rack_gallery import rgb, write_review
from route3_ff_motion.stability import read

PAGE = DEST / "OPPO-aperture-edge.html"
STILL = DEST / "OPPO-aperture-still.png"
MOVING = DEST / "OPPO-source-moving.png"

NAMES = {
    "ATB": ["ATB", "实拍整数档，合成小数档", "合成组用于内部消融。"],
    **LEGEND,
    "plain": ["整段补偿", "32 点", "只按视频估计的已有虚化缩小额外光圈。"],
    "edge": [
        "交界融合",
        "32＋32 点",
        "同一次光圈估计。深度变化明显的位置更多使用原片和原强度成片，平坦区域保留整段补偿。",
    ],
    "cheap": ["交界融合 · 省采样", "16＋16 点", "每次渲染都减半采样。网络仍然运行两次。"],
    "blend": ["全图混合", "原片和原高斯", "使用相同的估计结果，全画面直接混合，可能把锐边带回远景。"],
    "corrected": ["内外采样 + 补偿", "单次渲染", "光圈内外采样加整段光圈补偿。"],
    "dual": [
        "内外采样 + 交界融合",
        "两次渲染",
        "两路都使用光圈内外采样。额外虚化半径统一收小时并非每个像素都受益，注意第 27 帧。",
    ],
    "approx": [
        "局部调整视差",
        "单次渲染",
        "在交界和大面积的平坦区域使用不同的离焦强度。检查表面交界是否出现新的锐边。",
    ],
    "soft": ["平滑调整视差", "仅作诊断", "扩大离焦强度的过渡范围，检查有没有光晕。"],
}
LABELS = ["原片", "光学参考", "ATB", "原固定跟焦", "统一补偿", "交界融合"]


def real():
    frames = []
    ratio = read(DEST / "entry/both.json")["input_aperture"]["ratio"]
    for j, x, y, _ in COORDS:
        full = rgb(source("libby") / f"input/{j:05d}.png")
        with np.load(PRIOR / f"local-{j:02}.npz") as z:
            values = {k: z[k] for k in ("raw", "ATB", "S32", "supervised_angular")}
        values["corrected"] = np.load(DEST / f"entry/fixed-{j:02}.npy")
        values["dual"] = np.load(DEST / f"entry/both-{j:02}.npy")
        frames.append(frame(j, full, values, x - 94, y - 50, True))
    return dict(
        key="post",
        short="实拍隔栏",
        title="白色后腿经过绿柱",
        kind="实拍 · 720p · 固定跟焦",
        note=f"第 23–30 帧按绿柱位置对齐。模型估计已有半径占目标的 {100 * ratio:.1f}%。先看后腿的亮色是否进入柱心，再看远处斜纹和后腿的清晰度。",
        frames=frames,
        left="supervised_angular",
        modes=["dual", "corrected", "S32"],
    )


def packet(j, ctx, box, items):
    return dict(
        n=j, context=url(ctx, ".jpg"), box=box, images={k: preview(v, j == 6) for k, v in items.items()}
    )


def static(key):
    label, code = key.split("-")
    with (
        np.load(OUT / f"{key}-f06.npz") as z,
        np.load(DEST / f"edges/{key}-f06.npz") as t,
        np.load(DEST / f"localized/{key}-f06.npz") as f,
    ):
        a = {k: z[k][:, :230] for k in ("raw", "ref", "ATB", "S32")}
        a.update(
            plain=z["aug"][:, :230],
            edge=t["dual"],
            blend=z["mix"][:, :230],
            approx=f["local"],
            soft=f["feather"],
        )
        data = packet(6, z["context"], [float(z["x"]) / 1024, 138 / 576, 230 / 1024, 300 / 576], a)
    return dict(
        key=key,
        short=f"{code} · {label[-2:]}%",
        title=f"静止宽杆 · 输入半径占目标 {label[-2:]}%",
        kind="合成 · 576p · 第 6 帧",
        note="比较杆的宽度、色彩和半透明边缘。右侧可切换单次视差调整，观察是否有额外光晕。",
        frames=[data],
        left="plain",
        modes=["edge", "S32", "blend", "approx", "soft"],
    ), list(a.values())[:6] + [a["approx"]]


def moving(key):
    scene = planes(key)
    frames = []
    for j in (3, 6, 9):
        raw = expose_frame(scene, j - 1)
        cx = round(0.8 * int(scene[0]["pole_x"] + (j - 6) * scene[-1][0]))
        context = cv2.resize(raw, (384, 216), interpolation=cv2.INTER_AREA)
        with np.load(DEST / f"moving/{key}-{j:02}.npz") as z:
            a = {k: z[k] for k in ("raw", "ref", "ATB")}
            a.update(S32=z["full32"], plain=z["comp32"], edge=z["dual32"], cheap=z["dual16"], blend=z["mix"])
        frames.append(packet(j, context, [(cx - 112) / 1024, 134 / 576, 224 / 1024, 300 / 576], a))
        if j == 6:
            panel = list(a.values())[:6]
    return dict(
        key=key,
        short=key[-2:] + " · 移动",
        title="移动细杆 · 输入半径占目标 65%",
        kind="合成 · 576p · 第 3、6、9 帧",
        note="杆每帧移动自身宽度。查看杆跨越背景和主体时的宽度变化，特别留意 07 杆身偏实。概览使用同位置的未加离焦画面。",
        frames=frames,
        left="plain",
        modes=["edge", "S32", "cheap", "blend"],
    ), panel


def main():
    cv2.setNumThreads(1)
    if any(x.exists() for x in (PAGE, STILL, MOVING)):
        raise FileExistsError(DEST)
    entries = [real()]
    static_rows = []
    moving_rows = []
    for key in ("input50-07", "input85-07", "input50-11", "input85-11"):
        entry, row = static(key)
        entries.append(entry)
        static_rows.append(row)
    for key in CODES:
        entry, row = moving(key)
        entries.append(entry)
        moving_rows.append(row)
    grid(
        "静止前杆   /   第 6 帧",
        LABELS + ["局部视差"],
        static_rows,
        w=230,
        sub="片段 07、11，每段依次展示 50% 和 85% 的输入。比较轮廓宽度与远景细节。",
    ).save(STILL)
    grid(
        "宽 6 像素的移动细杆   /   第 6 帧",
        LABELS,
        moving_rows,
        w=224,
        sub="依次为 03、07、11、15。输入半径为目标的 65%。注意 07 绿杆在腿部附近仍偏细。",
    ).save(MOVING)
    write_review(
        PAGE,
        entries,
        extra=NAMES,
        caption="合成组 ATB 使用连续强度，仅供消融。跨方法比较请看共同整数档。实拍无真值，ATB 从 576p 放大到 720p。实拍和合成第 6 帧均为无损裁块。移动细杆第 3、9 帧采用压缩预览。参考用遮挡和运动积分生成。",
    )


if __name__ == "__main__":
    main()
