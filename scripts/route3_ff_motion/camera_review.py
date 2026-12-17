"""Same-frame RGB crops for fast browser review, plus a four-up H.264 export.

Source resolution is 1280 x 720. Compare the archived 96-point R3 and
local camera after matched R1 training. ATB uses 1024 x 576 and bicubic
display resampling. All high-resolution crops are lossless.
"""

import argparse
import base64
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from route3_ff_atb import put
from route3_ff_pupil_report import PROBES
from route3_ff_visuals import grid

from route3_ff_motion.camera import HOME, RUN, Clip, read
from route3_ff_motion.reel import TITLES, badge
from route3_ff_motion.review import make_list


def external(folder, i):
    rgb = cv2.imread(str(folder / f"atb/{i:05d}.png"))
    if rgb is None or rgb.shape != (576, 1024, 3):
        raise ValueError("Missing ATB output")
    return cv2.resize(rgb, (1280, 720), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]


def quad(code, frame, views, *, reference="原 R3   ·   96 点"):
    # Captions sit in the gutters, never on top of source detail.
    out = np.empty((960, 1536, 3), dtype=np.uint8)
    out[:] = [18, 35, 41]
    for i, (a, label) in enumerate(
        zip(views, ["原片", "Any-to-Bokeh", reference, "轻量版   ·   32 点"], strict=True)
    ):
        y, x = i // 2 * 480, i % 2 * 768
        out[y + 48 : y + 480, x : x + 768] = cv2.resize(a, (768, 432), interpolation=cv2.INTER_AREA)
        t = badge(label, i == 3)
        out[y + 2 : y + 46, x : x + t.shape[1]] = t
    code_tag = badge(f"{TITLES[code]}   /   {frame:02}")
    out[2:46, 768 - code_tag.shape[1] : 768] = code_tag
    return out


def with_film(clip, gen, dest):
    path = dest / (clip.code + ".mp4")
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=dest) as work:
        tmp = Path(work) / "film.mp4"
        sink = imageio_ffmpeg.write_frames(
            str(tmp),
            (1536, 960),
            fps=12,
            quality=None,
            codec="libx264",
            ffmpeg_log_level="error",
            output_params=["-crf", "16", "-preset", "fast", "-threads", "4", "-movflags", "+faststart"],
        )
        sink.send(None)
        try:
            count = 0
            for i, raw, items in gen:
                views = [raw, external(clip.source, i + 1), clip.reference(i), items["S32"]]
                sink.send(quad(clip.code, i + 1, views))
                count += 1
                yield i, raw, items
        finally:
            sink.close()
        assert count == clip.n
        check_mp4(tmp, count)
        tmp.rename(path)


def check_mp4(path, n, *, size=(1536, 960)):
    reader = cv2.VideoCapture(str(path))
    total = 0
    while True:
        ok, bgr = reader.read()
        if not ok:
            break
        assert bgr.shape == (size[1], size[0], 3)
        total += 1
    reader.release()
    if total != n:
        raise RuntimeError(f"Expected {n} complete frames, decoded {total}")


def make_movie(*, additional=False):
    folder = HOME / ("additional" if additional else "show")
    output = HOME / ("OPPO-camera-additional.mp4" if additional else "OPPO-camera-comparison.mp4")
    if output.exists():
        raise FileExistsError(output)
    codes = [
        "dog",
        "libby",
        "goat",
        "swan",
        "dog-agility",
        "scooter-black",
        "bear",
        "camel",
        "mallard-water",
        "dance-twirl",
        "lady-running",
        "bmx-trees",
        "horse",
    ]
    if additional:
        from route3_ff_motion.extra_camera import POINTS

        codes = list(POINTS)
    batch = []
    offsets = {}
    n = 0
    for c in codes:
        rows = read(folder / f"{c}.json")
        offsets[c] = n / 12
        n += rows["n"]
        batch.append("file '" + str((folder / f"{c}.mp4").resolve(strict=True)) + "'")
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(dir=HOME) as d:
        file = Path(d) / "clips.txt"
        file.write_text("\n".join(batch) + "\n")
        subprocess.run(
            [
                ff,
                "-v",
                "error",
                "-nostdin",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(file),
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                str(output),
            ],
            check=True,
        )
    check_mp4(output, n)
    put(
        HOME / ("additional-video.json" if additional else "video.json"),
        {"start_s": offsets, "frames": n, "bytes": output.stat().st_size},
    )


def url(im, ext=".webp"):
    fmt, mime = (".webp", "webp") if ext == ".webp" else (".jpg", "jpeg")
    args = [cv2.IMWRITE_WEBP_QUALITY, 101] if mime == "webp" else [cv2.IMWRITE_JPEG_QUALITY, 84]
    ok, buf = cv2.imencode(fmt, im[:, :, ::-1], args)
    if not ok:
        raise OSError(fmt)
    if mime == "webp":
        np.testing.assert_array_equal(cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1], im)
    return f"data:image/{mime};base64," + base64.b64encode(buf).decode("ascii")


def template(entries):
    page = Path(__file__).with_name("review.html").read_text()
    start = page.index("<footer>")
    end = page.index("</footer>") + len("</footer>")
    footer = """<footer>原 R3 从视频估计相机与深度。轻量版在每帧自己的坐标系里构建高斯，两档共用重新训练的轮廓网络。
    32 点档把一部分同层抗锯齿移到投影之后，96 点档沿用原光圈采样。按 2 可暂看 96 点档。<br>
    原片和高斯按 1280 × 720 裁切。ATB 在 1024 × 576 生成，双三次插值放大后取同一位置。扩展观察沿用上一轮选定的区域。
    局部图采用无损 WebP。帧号从 1 开始，单帧图仅供检查纹理和边缘。</footer>"""
    page = page[:start] + footer + page[end:]
    for a, b in (
        ("运动轮廓复核", "视频虚化对照"),
        ("A<small>当前默认", "原 R3<small>96 点"),
        ("A 和 ", "原 R3 和 "),
        ("按住看 A", "按住看原 R3"),
        ("原位看 A", "原位看原 R3"),
        ("新候选", "32 点"),
        ("swap?'R2J':'R3'", "swap?'轻量 96 点':'轻量 32 点'"),
        ("swap?'主体轮廓合焦':'允许局部离焦'", "swap?'原采样':'优化采样'"),
        ("右栏切到 R3", "右栏切到 32 点"),
        ("右栏切到 R2J", "右栏切到 96 点"),
        ("__VERSION__", "轻量版"),
        ("__FIXED__", "true"),
        (
            "  timeline.min=c.first;",
            """  const snap=c.first===c.last;
  for(const s of ['#play','#back','#next','#rate','#scrub'])$(s).disabled=snap;
  if(snap)$('#status').textContent='单帧复核 · 第 '+c.first+' 帧';
  timeline.min=c.first;""",
        ),
        ("if(index<0)return;clock=", "if(index<0||plays.disabled)return;clock="),
        (
            "  const im=decoded",
            """  const [left,top,wide,tall]=c.boxes[frame-c.first];
  $('#context span').style.cssText='left:'+left/12.8+'%;top:'+top/7.2+'%;width:'+wide/12.8+'%;height:'+tall/7.2+'%';
  const im=decoded""",
        ),
    ):
        if a not in page:
            raise ValueError("Review template changed: " + a)
        page = page.replace(a, b)
    return page.replace("__CLIPS__", json.dumps(entries, ensure_ascii=False))


def build():
    folder = HOME / "review"
    folder.mkdir()
    items = read(RUN / "review-paired/metadata.json")["clips"]
    source = {c + str(n): c for c, n, *_ in make_list(True)}
    packets = {}
    for item in items:
        key = item["key"]
        code = source[key]
        src = Clip(code).source
        packets[key] = []
        item["boxes"] = []
        for j in range(item["first"], item["last"] + 1):
            name = code + f"-{j:03}.npz"
            with (
                np.load(HOME / "films" / name) as a,
                np.load(HOME / "refit" / name) as b,
                np.load(HOME / "show" / name) as c,
            ):
                for files in (b, c):
                    np.testing.assert_array_equal(a["box"], files["box"])
                    np.testing.assert_array_equal(a["raw"], files["raw"])
                y, x, h, w = map(int, a["box"])
                atb = external(src, j)[y : y + h, x : x + w]
                item["boxes"].append([x, y, w, h])
                parts = [a["raw"], atb, a["old"], c["S32"], b["L96"]]
            packets[key].append(url(np.hstack(parts)))
            if j == item["focus"] and code in ("dog", "swan", "libby", "dog-agility", "goat"):
                grid(
                    f"{item['title']}   /   第 {j} 帧",
                    ["原片", "ATB", "原 R3", "轻量 32 点", "轻量 96 点"],
                    [parts],
                    336,
                    "同帧局部。ATB 从 576p 放大，其余均为 720p 编码前画面。",
                ).save(folder / (key + ".png"))
    for code, title, note in [
        ("swan", "天鹅 · 叶丛", "对照叶丛的颗粒和斜纹。保持同一个焦点，切换右侧采样档。"),
        ("goat", "山羊 · 岩石", "看左下石头上方是否还有一圈发亮或发暗的轮廓。"),
    ]:
        j, (y, x, h, w) = PROBES[code]
        folder_in = HOME / "probes-split"
        panel = cv2.imread(str(folder_in / (code + ".png")))[:, :, ::-1]
        rep = read(folder_in / (code + ".json"))
        parts = {
            k: panel[i * h : (i + 1) * h, b * w : (b + 1) * w]
            for i, row in enumerate(rep["layout"])
            for b, k in enumerate(row)
        }
        raw = cv2.imread(str(Clip(code).source / f"input/{j:05d}.png"))[:, :, ::-1]
        np.testing.assert_array_equal(parts["raw"], raw[y : y + h, x : x + w])
        context = url(cv2.resize(raw, (400, 225), interpolation=cv2.INTER_AREA), ".jpg")
        key = code + "-background"
        items.insert(
            6,
            dict(
                key=key,
                focus=j,
                first=j,
                last=j,
                title=title,
                note=note,
                extra=False,
                crop=[x, y, w, h],
                boxes=[[x, y, w, h]],
                context=context,
            ),
        )
        packets[key] = [url(np.hstack([parts[a] for a in ["raw", "ATB", "old", "split32", "legacy96"]]))]
    page = template(items)
    for key, payload in packets.items():
        put(folder / (key + ".json"), payload)
    put(
        folder / "metadata.json",
        {"clips": items, "encoding": "lossless webp", "layout": ["raw", "ATB", "R3", "S32", "L96-matched"]},
    )
    for name, payload in [("index", {items[0]["key"]: packets[items[0]["key"]]}), ("offline", packets)]:
        target = folder / (name + ".html")
        target.write_text(page.replace("__PACKS__", json.dumps(payload, separators=(",", ":"))))
        print(target.name, target.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["review", "movie", "additional"])
    opt = parser.parse_args()
    if opt.kind == "review":
        build()
    else:
        make_movie(additional=opt.kind == "additional")
