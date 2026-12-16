"""Build a local, self-contained footage directory for the input and both tracked focus outputs."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from route3_ff_flicker import OUT, raw
from route3_ff_visuals import grid, video_frames, writer

WEB = OUT.with_name("route3-ff-original-2026-12-16") / "web"
NAMES = {"dog": "跑犬", "swan": "黑天鹅"}
TRANSFER = OUT.with_name("route3-ff-transfer-2026-12-16")
NEW_CLIPS = {"goat": "长毛山羊", "libby": "隔栏奔跑"}
NOTES = {
    "goat": "留意山羊背部与下颌长毛、犄角以及后面的碎石。",
    "libby": "先看原片栏杆和树干遮住狗的时刻。检查狗身是否被遮挡，前景是否被抹掉。",
    "swan": "留意第 11、14、21 帧颈部左缘。第 23 帧起是补充检查的画面。",
    "dog": "留意狗爪着地和转身时的尾巴边缘。第 23 帧起是补充检查的画面。",
}
VERSIONS = {
    "input": "输入原片",
    "guard": "C · 当帧跟焦与轮廓分层",
    "B": "B · 原主体保护",
    "direct": "只改对焦时机",
    "matte": "轮廓分层未加回退",
    "bridge": "C · 跨窗融合",
}


def directory(code, method):
    if code in NEW_CLIPS:
        return TRANSFER / f"{code}-{'C' if method == 'guard' else method}"
    return OUT / f"full-{method}-{code}"


def versions(code):
    return list(VERSIONS)[:3] if code in NEW_CLIPS else list(VERSIONS)[:5]


def web_folder(code):
    return TRANSFER / "web" if code in NEW_CLIPS else WEB


def frames_for(code, method, count):
    if method == "input":
        return raw(code, count)
    return video_frames(directory(code, method) / "bokeh.mp4", count)


def crop_box(code, m):
    if code == "swan":
        return 520, 66
    y, x = np.where(m)
    if len(x) == 0:
        return 400, 225
    center_x = (x.max() + x.min()) // 2
    center_y = y.max() - 168 if code == "dog" else (y.min() + y.max()) // 2
    return int(np.clip(center_x - 240, 0, 800)), int(np.clip(center_y - 135, 0, 450))


def render(code):
    label = (NEW_CLIPS if code in NEW_CLIPS else NAMES)[code]
    with np.load(directory(code, "B") / "track.npz") as data:
        masks = data["masks"]
    count = len(masks)
    root = web_folder(code) / code
    root.mkdir(parents=True)
    settings = json.loads((directory(code, "B") / "render.json").read_text())
    fps = settings["fps"]
    triplet_views = {m: frames_for(code, m, count) for m in ("input", "B", "guard")}
    views = list(triplet_views.values())
    for method in versions(code):
        # The original review's synchronized WebP frames are unchanged.
        cached = OUT / "web" / code
        if all((cached / f"{method}-{i + 1}.webp").is_file() for i in range(count)):
            for i in range(count):
                fname = f"{method}-{i + 1}.webp"
                shutil.copyfile(cached / fname, root / fname)
            continue
        for i, image in enumerate(triplet_views.get(method) or frames_for(code, method, count)):
            path = root / f"{method}-{i + 1}.webp"
            if not cv2.imwrite(str(path), image[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 93]):
                raise OSError(path)
    shutil.copyfile(directory(code, "guard") / "bokeh.mp4", root / "clean.mp4")
    labels = ["输入原片", "B    主体清晰保护", "C    当帧跟焦与轮廓分层"]
    # The unprocessed view and each triptych read the same sensor frame.
    with writer(root / "original.mp4", fps) as source, writer(root / "compare.mp4", fps) as movie:
        for n, mask in enumerate(masks):
            source.append_data(views[0][n])
            x, y = crop_box(code, mask)
            sub = np.s_[y : y + 270, x : x + 480]
            triplet = [v[n] for v in views]
            sheet = grid(
                f"{label}    /    第 {n + 1:02d} 帧    ·    B 与 C 均为 f/1.4",
                labels,
                [triplet, [v[sub] for v in triplet]],
                624,
                "上排为整幅画面，下排为同位置放大。原片只做尺寸适配，三列同步播放。",
            )
            movie.append_data(np.asarray(sheet))
    # Use the same crop on both outputs. The movie keeps it fixed over time.
    if code == "swan":

        def box(i):
            y = int(np.where(masks[i])[0].min()) + 105
            x = int(np.where(masks[i, y + 55])[0].min()) - 70
            return np.s_[y : y + 150, x : x + 190]

        table = [[v[i][box(i)] for v in views] for i in (10, 20, 30, 42)]
        grid(
            "颈部羽毛和水面交界    /    第 11、21、31、43 帧",
            ["原片", "B    主体清晰保护", "C    当帧跟焦与轮廓分层"],
            table,
            334,
            "观察颈部左侧暗纹和右侧高光。所有版本取同一裁块。",
        ).save(WEB / "detail.png")
        with writer(root / "neck.mp4", fps / 3) as movie:
            for i in range(count):
                crop = np.s_[112:412, 566:866]
                frame = grid(
                    f"颈部轮廓    /    第 {i + 1:02d} 帧    ·    三倍慢放",
                    labels,
                    [[v[i][crop] for v in views]],
                    540,
                )
                movie.append_data(np.array(frame))


def webm(code, pattern="*.mp4"):
    # Chromium installations without an H.264 decoder use VP9.
    folder = web_folder(code) / code
    for video in sorted(folder.glob(pattern)):
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-nostdin",
                "-loglevel",
                "error",
                "-n",
                "-i",
                str(video),
                "-an",
                "-c:v",
                "libvpx-vp9",
                "-row-mt",
                "1",
                "-threads",
                "5",
                "-deadline",
                "good",
                "-cpu-used",
                "4",
                "-crf",
                "17",
                "-b:v",
                "0",
                str(video.with_suffix(".webm")),
            ],
            check=True,
        )


def page(transfer=False):
    clips = []
    base = TRANSFER / "web" if transfer else WEB
    for code, label in (NEW_CLIPS if transfer else NAMES).items():
        with np.load(directory(code, "B") / "track.npz") as data:
            count = len(data["masks"])
        note = NOTES[code]
        modes = versions(code)
        if code == "libby" and (base / code / "bridge.mp4").exists():
            modes.append("bridge")
        clips.append(
            {
                "title": label,
                "code": code,
                "external": True,
                "keys": modes,
                "badges": "原CB跨" if "bridge" in modes else "原CB",
                "origin": 1,
                "zoom": [0.56, 0.35] if code == "swan" else [0.48, 0.52],
                "labels": [VERSIONS[m] for m in modes],
                "note": note
                + "  B、C 共用主体跟踪和几何预测。C 在前后景间距或颜色不足以区分两层时，回退到当帧跟焦。",
                "meta": f"DAVIS   /   1280 × 720   /   {count} 帧   /   f/1.4",
                "images": [[f"{code}/{method}-{i + 1}.webp" for i in range(count)] for method in modes],
            }
        )
    html = Path(__file__).with_name("route3_ff_inspect.html").read_text()
    html = html.replace("定量结果使用原始数组", "统计取自解码后的 720p 视频").replace(
        "视频虚化 · 逐帧对照", "跟焦轮廓 · 逐帧对照"
    )
    html = html.replace("</header>", '</header><a style="color:var(--mint)" href="index.html">返回同步视频</a>')
    html = html.replace("__CLIPS__", json.dumps(clips, ensure_ascii=False))
    base.mkdir(parents=True, exist_ok=True)
    index = Path(__file__).with_name("route3_ff_track_review.html").read_text()
    menus = [
        {
            "file": c["code"] + "/compare",
            "label": c["title"],
            "frames": len(c["images"][0]),
            "note": NOTES[c["code"]],
        }
        for c in clips
    ]
    if transfer and (base / "libby/bridge.mp4").exists():
        menus.append(
            {
                "file": "libby/bridge",
                "label": "隔栏 · 跨窗对照",
                "frames": len(clips[1]["images"][0]),
                "note": "留意第 11 到 12 帧的草地，以及前后几帧的变化。",
            }
        )
    if not transfer:
        menus.append(
            {
                "file": "swan/neck",
                "label": "颈部慢放",
                "frames": menus[1]["frames"],
                "note": "留意羽毛和水面交界处的亮点。",
            }
        )
    index = index.replace("__PLAYLIST__", json.dumps(menus, ensure_ascii=False))
    detail = '<a href="detail.png">天鹅颈部局部放大 ↗</a>' if not transfer else ""
    index = index.replace("<!--DETAIL-->", detail)
    with (base / "frames.html").open("x") as f:
        f.write(html)
    with (base / "index.html").open("x") as f:
        f.write(index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=[*NAMES, *NEW_CLIPS, "page", "webm", "all", "transfer"])
    cv2.setNumThreads(1)
    mode = parser.parse_args().mode
    if mode == "transfer":
        for code in NEW_CLIPS:
            render(code)
            webm(code)
        if (TRANSFER / "libby-bridge/render.json").is_file():
            from route3_ff_transfer_bridge import film

            film()
        page(True)
    elif mode == "all":
        for code in NAMES:
            render(code)
            webm(code)
        page()
    elif mode == "page":
        page()
    elif mode == "webm":
        for code in NAMES:
            webm(code)
    else:
        render(mode)
