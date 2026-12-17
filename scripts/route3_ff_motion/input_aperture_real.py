"""Compare matched real frames before and after compensating for existing defocus."""

import cv2
import numpy as np
from route3_ff_visuals import grid, writer

from route3_ff_motion.camera_review import check_mp4
from route3_ff_motion.input_aperture_equal import DEST
from route3_ff_motion.post_factors import COORDS
from route3_ff_motion.post_factors import DEST as PRIOR
from route3_ff_motion.post_review import LEGEND, frame
from route3_ff_motion.rack_atb import source
from route3_ff_motion.rack_gallery import rgb, write_review
from route3_ff_motion.stability import read

HTML = DEST / "OPPO-source-libby.html"
FILM = DEST / "OPPO-source-libby.mp4"
PANEL = DEST / "OPPO-source-libby.png"


def main():
    cv2.setNumThreads(1)
    if any(k.exists() for k in (HTML, FILM, PANEL)):
        raise FileExistsError(DEST)
    folder = source("libby")
    info = read(DEST / "entry/libby.json")["input_aperture"]
    remaining = f"{100 * info['remaining']:.1f}%"
    labels = ["原片", "ATB", "原固定跟焦", "光圈内外采样", "内外采样 + 补偿"]
    selected = []
    frames = []
    with writer(FILM, 4) as movie:
        for j, x, y, _ in COORDS:
            full = rgb(folder / f"input/{j:05d}.png")
            with np.load(PRIOR / f"local-{j:02}.npz") as z:
                items = {k: z[k] for k in ("raw", "ATB", "S32", "supervised_angular")}
                items["compensated"] = np.load(DEST / f"entry/fixed-{j:02}.npy")
                row = list(items.values())
                if 26 <= j <= 28:
                    selected.append(row)
                items["supervised_spatial"] = z["supervised_spatial"]
            frames.append(frame(j, full, items, x - 94, y - 50, True))
            tile = grid(
                f"隔栏奔跑   /   第 {j} 帧    ·    对齐同一根绿柱",
                labels,
                [row],
                w=288,
                sub=f"末列新增虚化半径保留 {remaining}。注意后腿经过时绿柱左边的颜色。",
            )
            movie.append_data(np.asarray(tile))
    check_mp4(FILM, len(frames), size=tile.size)
    grid(
        "隔栏奔跑   /   第 26、27、28 帧",
        labels,
        selected,
        w=288,
        sub=f"末列新增虚化半径保留 {remaining}。注意中间一行绿柱左边和浅色后腿的交界。",
    ).save(PANEL)
    note = f"按整段估计，输入半径占目标的 {100 * info['ratio']:.1f}%。新增虚化半径保留 {remaining}。运动模糊也可能让估计偏高。"
    label = ["内外采样 + 补偿", f"新增半径保留 {remaining}", note]
    entry = dict(
        key="post",
        short="隔栏第 27 帧",
        title="浅色后腿从绿柱后经过",
        kind="实拍 · 固定跟焦 · 720p",
        frames=frames,
        left="supervised_angular",
        modes=["compensated", "S32", "supervised_spatial"],
        note="慢放第 26–28 帧，留意柱子左边的白光和狗腿轮廓。第三栏沿用内外采样的原有强度，第四栏可以换回原固定跟焦。",
    )
    write_review(
        HTML,
        [entry],
        extra={**LEGEND, "compensated": label},
        caption="实拍无真值。第 23–30 帧按柱子位置无损裁切，ATB 从 576p 放大到 720p。点击画面放大。",
    )


if __name__ == "__main__":
    main()
