"""Reproduce delivery comparisons for R3 and its optional neighbouring background."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from route3_ff_atb import put
from route3_ff_edge_report import SCENES, WINDOWS
from route3_ff_visuals import grid

from route3_ff_motion.probe import region
from route3_ff_motion.reveal import CODES, HOME, files
from route3_ff_motion.review import uri
from route3_ff_motion.validation import load_images

CHOICES = [*CODES, "dog-agility"]
TITLES = ["跑犬", "山羊", "天鹅", "隔栏奔跑", "穿杆跑犬"]


def reuse():
    """The original four controls and geometric caches occupy separate directories."""
    for key in CODES:
        root, source, _, _ = files(key)
        folder = HOME / "cache" / key
        folder.mkdir(parents=True)
        for name in ("track.npz", "gaussians", "clip.json", "inputs", "input"):
            orig = (source if name == "input" else root) / name
            (folder / name).symlink_to(orig.resolve(strict=True))


def frame(code, method, j):
    file = HOME / "cli" / code / method / f"frames/{j:05d}.png"
    im = cv2.imread(str(file))
    if im is None or im.shape != (720, 1280, 3):
        raise ValueError(file)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def measure(code):
    folder = HOME / "cli" / code
    output = folder / "replay.json"
    if output.exists():
        return json.loads(output.read_text())
    pairs = [("base", "direct", "copy"), ("reveal", "protected", "motion_gate")]
    report = {}
    for method, _, _ in pairs:
        root = folder / method
        stat = json.loads((root / "run.json").read_text())
        assert stat["neighbor_background"] == (method == "reveal")
        assert stat["version"] == "R3" and stat["cuda_fallbacks"] == 0
        cap = cv2.VideoCapture(str(root / "bokeh.mp4"))
        n = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            assert f.shape == (720, 1280, 3)
            n += 1
        cap.release()
        assert n == stat["count"]
        report[method] = stat
    assert report["base"]["count"] == report["reveal"]["count"]

    def row(j):
        imgs = []
        errors = []
        for method, tag, k in pairs:
            x = frame(code, method, j)
            imgs.append(x)
            with np.load(HOME / tag / code / f"{j:03}.npz") as f:
                err = cv2.absdiff(x, f[k])
            errors.append([float(err.mean()), int(err.max()), int((err > 1).sum())])
        delta = cv2.absdiff(*imgs)
        w, h = 192, 140
        strength = cv2.boxFilter(delta.astype("f").mean(-1), -1, (w, h))
        valid = strength[h // 2 : 721 - h // 2, w // 2 : 1281 - w // 2]
        y, x = np.unravel_index(valid.argmax(), valid.shape)
        return {
            "frame": j,
            "differences": errors,
            "score": float(valid[y, x]),
            "crop": [int(x), int(y), w, h],
            "delta": [float(delta.mean()), int(delta.max()), int((delta > 5).sum())],
        }

    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(row, range(1, n + 1)))
    put(folder / "changes.json", rows)
    for k, values in zip(
        ["baseline_replay", "neighbor_replay", "transfer"],
        [np.array([r["differences"][i] for r in rows]) for i in [0, 1]]
        + [np.array([r["delta"] for r in rows])],
        strict=True,
    ):
        report[k] = {
            "mae": float(values[:, 0].mean()),
            "max": int(values[:, 1].max()),
            "over_5" if k == "transfer" else "over_1": int(values[:, 2].sum()),
        }
    put(output, report)
    return report


def scenes():
    for i in [0, 2, 1, 3, 4, 5]:
        code, number, j, title, note = SCENES[i]
        first, last, _ = WINDOWS[code][number]
        yield code, j, title, note, first, last, None
    for code, title in zip(CHOICES, TITLES, strict=True):
        rows = json.loads((HOME / "cli" / code / "changes.json").read_text())
        # Largest effect over the complete clip, with real-time context.
        best = max(rows, key=lambda row: row["score"])
        j = best["frame"]
        yield (
            code,
            j,
            title + " · 最大变化",
            "这是打开邻帧前后变化最大的区域。请留意毛发、背景细纹和边缘闪动。",
            max(1, j - 2),
            min(len(rows), j + 2),
            best["crop"],
        )


def build():
    dest = HOME / "review"
    dest.mkdir()
    panels = dest / "panels"
    panels.mkdir()
    packs = {}
    clips = []
    for code, j, title, note, first, last, forced in scenes():
        key = code + str(j) + ("-max" if forced else "")
        info = {
            "key": key,
            "focus": j,
            "first": first,
            "last": last,
            "title": title,
            "note": note,
            "extra": bool(forced),
        }
        pack = []
        for t in range(first, last + 1):
            if forced:
                d, images, _ = load_images(code, t, [])
                x, y, w, h = forced
                loc = np.s_[y : y + h, x : x + w]
                source = d["raw"]
                views = [source[loc], images["atb"][loc], images["base"][loc]]
            else:
                shot = region(code, t)
                y, x, h, w = map(int, shot["box"])
                loc = np.s_[y : y + h, x : x + w]
                views = [shot[k] for k in ["raw", "atb", "hq"]]
                if t == j:
                    source = load_images(code, t, [])[0]["raw"]
                    np.testing.assert_array_equal(source[loc], views[0])
            views.extend(frame(code, m, t)[loc] for m in ["base", "reveal"])
            pack.append(uri(np.hstack(views)))
            if t == j:
                info.update(
                    crop=[x, y, w, h],
                    context=uri(cv2.resize(source, (400, 225), interpolation=cv2.INTER_AREA), ".jpg"),
                )
                grid(
                    f"{title}   /   第 {j} 帧",
                    ["输入原片", "ATB", "A · 原版", "R3", "R3 ＋ 邻帧"],
                    [views],
                    354,
                    "原片与高斯按 720p 未编码画面取样。ATB 为 576p 放大。后两列只改变邻帧背景开关。",
                ).save(panels / (key + ".png"))
        clips.append(info)
        packs[key] = pack
        put(dest / (key + ".json"), pack)
    template = Path(__file__).with_name("review.html").read_text()
    html = (
        template.replace("__FIXED__", "true")
        .replace("__VERSION__", "R3")
        .replace("__CLIPS__", json.dumps(clips, ensure_ascii=False))
    )
    html = (
        html.replace("R2J", "R3＋邻帧").replace("主体轮廓合焦", "运动保护").replace("允许局部离焦", "单帧分色")
    )
    html = html.replace("同帧 · 同一裁块 · 编码前画面", "按住 1 看 A，按住 2 看 R3＋邻帧").replace(
        "扩展观察", "开关影响最大的位置"
    )
    html = html.replace(
        "__DESCRIPTION__",
        "在已有运动拖影上学习前景覆盖和背景颜色。按住 2 或点击切换按钮，会让右栏额外使用前后最多三帧露出的背景。",
    )
    html = html.replace(
        "扩展片段固定第 13 帧 A 与 R3 差异最大的局部，方便查找副作用。",
        "下面一排按整段中打开邻帧前后平均绝对差最大的 192 × 140 区域选取，显示相邻时刻。",
    )
    put(dest / "metadata.json", clips)
    for f, payload in [("index.html", {clips[0]["key"]: packs[clips[0]["key"]]}), ("offline.html", packs)]:
        with (dest / f).open("x") as z:
            z.write(html.replace("__PACKS__", json.dumps(payload)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["cache", "compare", "review"])
    parser.add_argument("clips", nargs="*")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.mode == "cache":
        reuse()
    elif args.mode == "review":
        build()
    else:
        for c in args.clips or CHOICES:
            stats = measure(c)
            print(
                c,
                stats["base"]["total_s"],
                stats["reveal"]["total_s"],
                stats["neighbor_replay"],
                stats["transfer"],
            )
