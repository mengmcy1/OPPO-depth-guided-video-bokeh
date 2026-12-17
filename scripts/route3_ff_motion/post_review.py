"""Synchronized fixed-focus post review with the RGB original, ATB, controls and negatives."""

import cv2
import numpy as np
from route3_ff_atb import OUT as ATB_HOME
from route3_ff_visuals import grid, writer

from route3_ff_motion.camera_review import check_mp4, external, url
from route3_ff_motion.movies import load_assets, render_frame
from route3_ff_motion.near_film import preview
from route3_ff_motion.post_factors import COORDS, DEST
from route3_ff_motion.post_video import OUT, scene
from route3_ff_motion.rack_atb import source
from route3_ff_motion.rack_gallery import rgb, write_review
from route3_ff_motion.rack_probe import resize
from route3_ff_motion.reel import badge

HTML = DEST / "OPPO-fixed-post.html"
FILM = DEST / "OPPO-fixed-post.mp4"
PANEL = DEST / "OPPO-fixed-post.png"
VARIANTS = ["supervised_angular", "supervised_spatial"]
LEGEND = {
    "supervised_angular": [
        "光圈内外采样",
        "候选 · angular",
        "让网络参考光圈中心、边缘和每条光线间的色差。没有直接使用原片的已知离焦程度。",
    ],
    "supervised_spatial": [
        "图像混合",
        "对照 · spatial",
        "不读取各条光线的颜色。原片和两种原有成片共同参与混合。",
    ],
    "given_variance": [
        "已知输入光圈",
        "真值辅助诊断",
        "根据已知输入半径扣除已有模糊的方差。仅在均匀平面上有方差可加的依据。",
    ],
}


def frame(j, full, images, x, y, exact):
    h, w = images["raw"].shape[:2]
    rows, cols = full.shape[:2]
    np.testing.assert_array_equal(images["raw"], full[y : y + h, x : x + w])
    return dict(
        n=j,
        context=url(cv2.resize(full, (384, 216), interpolation=cv2.INTER_AREA), ".jpg"),
        box=[x / cols, y / rows, w / cols, h / rows],
        images={k: preview(v, exact) for k, v in images.items()},
    )


def real():
    root = source("libby")
    frames = []
    rows = []
    for j, x, y, _ in COORDS:
        original = rgb(root / f"input/{j:05d}.png")
        with np.load(DEST / f"local-{j:02}.npz") as z:
            v = {k: z[k] for k in ["raw", "ATB", "S32", *VARIANTS]}
        frames.append(frame(j, original, v, x - 94, y - 50, True))
        if 26 <= j <= 28:
            rows.append([a[25:157, 26:162] for a in v.values()])
    grid(
        "隔栏奔跑   /   第 26、27、28 帧    ·    对齐同一根绿柱",
        ["原片", "ATB", "原固定跟焦", "光圈内外采样", "图像混合"],
        rows,
        w=246,
        sub="仔细看中间一行的浅色后腿与绿柱交界处。原始斜纹随拍摄画面移动。",
    ).save(PANEL)
    return dict(
        key="post",
        short="隔栏第 27 帧",
        title="浅色后腿从绿柱后经过",
        kind="实拍 · 原强度 · 720p",
        frames=frames,
        left="S32",
        modes=VARIANTS,
        note="慢放第 26–28 帧，留意柱子左边有没有短暂发白，再看后腿轮廓和右侧斜纹。画面按柱子位置裁切，原片本身有运动模糊。",
    )


def simulation(code):
    row, _, ratio = scene(code)
    assets = load_assets(row)
    small = dict(row, k=ratio * row["k"], ro=row["ro"] * ratio)
    frames = []
    x = round(0.8 * row["pole_x"]) - 126
    for j in [1, 6, 11]:
        full = resize(render_frame(small, j - 1, assets)[1])
        with np.load(OUT / f"{code}-{j:02}.npz") as z:
            v = {k: z[k] for k in ["ATB", "ref", "S32", *VARIANTS, "given_variance"]}
            v["raw"] = z["input"]
        frames.append(frame(j, full, v, x, 128, j == 6))
    key = code[-2:]
    strength = round(100 * ratio)
    note = (
        "原片已很接近目标。注意前杆是否又被模糊了一遍。右栏可切换使用已知输入光圈的诊断。"
        if strength == 85
        else "原片只带有目标一半的离焦半径。看前杆在主体前与远景前的区别，尤其是跨越腿部时的宽度。"
    )
    return dict(
        key=code,
        short=f"{key} · {strength}%",
        title=f"同一目标光圈，输入半径为目标的 {strength}%",
        kind="合成 · 576p · 关键帧",
        frames=frames,
        left="S32",
        modes=VARIANTS + ["given_variance"],
        note=note,
    )


def movie():
    video = []
    folder = source("libby")
    for k in ["S32", "angular"]:
        video.append(cv2.VideoCapture(str(DEST / "entry" / k / "bokeh.mp4")))
    try:
        with writer(FILM, 12) as out:
            for j in range(1, 34):
                frames = [rgb(folder / f"input/{j:05d}.png"), external(ATB_HOME / "libby", j)]
                for cap in video:
                    ok, im = cap.read()
                    assert ok
                    frames.append(im[:, :, ::-1])
                sheet = np.full((960, 1536, 3), [18, 35, 41], dtype="uint8")
                for i, (im, label) in enumerate(
                    zip(frames, ["原片", "ATB", "原固定跟焦 · local32", "候选 · 光圈内外采样"], strict=True)
                ):
                    y, x = i // 2 * 480, i % 2 * 768
                    sheet[y + 48 : y + 480, x : x + 768] = cv2.resize(
                        im, (768, 432), interpolation=cv2.INTER_AREA
                    )
                    stamp = badge(label, i == 3)
                    sheet[y + 2 : y + 46, x : x + stamp.shape[1]] = stamp
                tag = badge(f"隔栏奔跑   /   第 {j:02} 帧")
                sheet[2:46, 768 - tag.shape[1] : 768] = tag
                out.append_data(sheet)
    finally:
        for cap in video:
            cap.release()
    check_mp4(FILM, 33)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if any(f.exists() for f in [HTML, FILM, PANEL]):
        raise FileExistsError(DEST)
    movie()
    entries = [real(), *(simulation(k) for k in ["pre50-07", "pre85-07", "pre50-11", "pre85-11"])]
    write_review(
        HTML,
        entries,
        extra=LEGEND,
        caption="实拍从第 23 帧到 30 帧，逐帧无损裁切。ATB 从 576p 放大到 720p。合成参考在同一个镜头下积分，保留第 1、6、11 帧，其中第 6 帧无损。点击画面放大。",
    )
