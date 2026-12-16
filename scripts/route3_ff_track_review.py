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


def frames_for(code, method, count):
    if method == "input":
        return raw(code, count)
    return video_frames(OUT / f"full-{method}-{code}" / "bokeh.mp4", count)


def crop_box(code, m):
    if code == "swan":
        return 520, 66
    y, x = np.where(m)
    return int(np.clip((x.max() + x.min()) // 2 - 240, 0, 800)), int(np.clip(y.max() - 303, 0, 400))


def render(code):
    label = NAMES[code]
    with np.load(OUT / f"full-B-{code}/track.npz") as data:
        masks = data["masks"]
    count = len(masks)
    root = WEB / code
    root.mkdir(parents=True)
    settings = json.loads((OUT / f"full-B-{code}/render.json").read_text())
    fps = settings["fps"]
    views = [frames_for(code, method, count) for method in ("input", "B", "guard")]
    for method in ("B", "guard", "direct", "matte", "input"):
        # The original review's synchronized WebP frames are unchanged.
        cached = OUT / "web" / code
        if all((cached / f"{method}-{i + 1}.webp").is_file() for i in range(count)):
            for i in range(count):
                fname = f"{method}-{i + 1}.webp"
                shutil.copyfile(cached / fname, root / fname)
            continue
        for i, image in enumerate(frames_for(code, method, count)):
            path = root / f"{method}-{i + 1}.webp"
            if not cv2.imwrite(str(path), image[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 93]):
                raise OSError(path)
    shutil.copyfile(OUT / f"full-guard-{code}/bokeh.mp4", root / "clean.mp4")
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


def webm(code):
    # Chromium installations without an H.264 decoder use VP9.
    folder = WEB / code
    for video in sorted(folder.glob("*.mp4")):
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


def page():
    clips = []
    for code, label in NAMES.items():
        with np.load(OUT / f"full-B-{code}/track.npz") as data:
            count = len(data["masks"])
        note = (
            "留意第 11、14、21 帧颈部左缘。第 23 帧起是补充检查的画面。"
            if code == "swan"
            else "留意狗爪着地和转身时的尾巴边缘。第 23 帧起是补充检查的画面。"
        )
        clips.append(
            {
                "title": label,
                "code": code,
                "external": True,
                "badges": "原CB",
                "origin": 1,
                "zoom": [0.56, 0.35] if code == "swan" else [0.48, 0.52],
                "labels": [
                    "输入原片",
                    "C · 当帧跟焦与轮廓分层",
                    "B · 原主体保护",
                    "只改对焦时机",
                    "轮廓分层未加回退",
                ],
                "note": note
                + "  B、C 共用主体跟踪和几何预测。C 在前后景间距或颜色不足以区分两层时，回退到当帧跟焦。",
                "meta": f"DAVIS   /   1280 × 720   /   {count} 帧   /   f/1.4",
                "images": [
                    [f"{code}/{method}-{i + 1}.webp" for i in range(count)]
                    for method in ["input", "guard", "B", "direct", "matte"]
                ],
            }
        )
    html = Path(__file__).with_name("route3_ff_inspect.html").read_text()
    html = html.replace("定量结果使用原始数组", "统计取自解码后的 720p 视频").replace(
        "视频虚化 · 逐帧对照", "跟焦轮廓 · 逐帧对照"
    )
    html = html.replace("</header>", '</header><a style="color:var(--mint)" href="index.html">返回同步视频</a>')
    html = html.replace("__CLIPS__", json.dumps(clips, ensure_ascii=False))
    WEB.mkdir(parents=True, exist_ok=True)
    (WEB / "frames.html").write_text(html)
    (WEB / "index.html").write_text(Path(__file__).with_name("route3_ff_track_review.html").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["swan", "dog", "page", "webm", "all"])
    cv2.setNumThreads(1)
    mode = parser.parse_args().mode
    if mode == "all":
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
