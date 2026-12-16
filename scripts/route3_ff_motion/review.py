"""Build a local and a standalone lossless review. No MP4 decoder required."""

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
from route3_ff_atb import put
from route3_ff_edge_report import EDGE, SCENES, WINDOWS
from route3_ff_visuals import grid

from route3_ff_motion.cache import RUN
from route3_ff_motion.new import POINTS
from route3_ff_motion.validation import load_images

LABELS = ["穿杆跑犬", "棕熊", "骆驼", "舞者", "摩托车", "骑行", "水鸭", "奔跑"]
NOTES = [
    "尾巴越过红白竖杆，原视频已有运动拖影。",
    "看深色皮毛和腿间碎石的交界。",
    "观察腿与地面在运动中分开的轮廓。",
    "单点只跟到上衣。此处不能评价整个人的跟焦。",
    "摩托车与车身的反光、前景遮挡。",
    "单点只跟到上衣。观察车把或衣服边缘。",
    "水面反光影响细节与明暗变化。",
    "注意浅色头发和室内暗背景。",
]
ORDER = [0, 2, 1, 3, 4, 5]


def uri(img, ext=".png"):
    flags = [cv2.IMWRITE_PNG_COMPRESSION, 5] if ext == ".png" else [cv2.IMWRITE_JPEG_QUALITY, 86]
    ok, v = cv2.imencode(ext, img[:, :, ::-1], flags)
    if not ok:
        raise ValueError("encode")
    return (
        "data:image/" + ("png" if ext == ".png" else "jpeg") + ";base64," + base64.b64encode(v).decode("ascii")
    )


def make_list(held=False):
    for i in ORDER:
        code, num, j, label, note = SCENES[i]
        start, end, _ = WINDOWS[code][num]
        yield code, j, label, note, start, end
    for code, label, note in zip(POINTS, LABELS, NOTES, strict=True):
        yield code, 13, label, note, 11, 15

    if held:
        yield (
            "horse",
            13,
            "白马跨栏",
            "单点选择白马。检查嘴边缰绳。误把缰绳当成背景时，线条会变淡或断掉。",
            11,
            15,
        )


def review_frame(clip, frame, folder):
    if clip != "horse":
        d, p, _ = load_images(clip, frame, [folder])
        return d["raw"], p
    root = RUN / "horse"
    raw = cv2.imread(str(root / f"input/{frame:05}.png"))[:, :, ::-1]
    with np.load(root / f"joint-horse/{frame - 1:03}.npz") as f:
        p = {key: f[key] for key in ("base", "adaptive")}
    atb = cv2.imread(str(root / f"atb/{frame:05}.png"))
    p["atb"] = cv2.resize(atb, (1280, 720), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
    return raw, p


def largest(clip, frame, folder, arm):
    _, p = review_frame(clip, frame, folder)
    diff = abs(p[arm].astype("f") - p["base"]).mean(-1)
    h, w = 180, 226
    smooth = cv2.boxFilter(diff, -1, (w, h))
    y, x = np.unravel_index(smooth[h // 2 : 1 - h // 2, w // 2 : 1 - w // 2].argmax(), (721 - h, 1281 - w))
    return int(y), int(x), h, w


def build(tag, folder, arm, version, include_fixed=False):
    if include_fixed and (version, arm) != ("R3", "adaptive"):
        raise ValueError("R2J is the control for R3")
    cv2.setNumThreads(1)
    web = RUN / tag
    web.mkdir()
    (web / "panels").mkdir()
    cases = []
    for code, center, name, note, start, end in make_list(version == "R3"):
        new = code in POINTS or code == "horse"
        group = largest(code, center, folder, arm) if new else None
        key = code + str(center)
        metadata = {
            "key": key,
            "title": name,
            "first": start,
            "last": end,
            "focus": center,
            "note": note,
            "extra": new,
        }
        pack = []
        for j in range(start, end + 1):
            raw, images = review_frame(code, j, folder)
            y, x, h, w = group if group else tuple(np.load(EDGE / code / f"{j:02}.npz")["box"].tolist())
            sl = np.s_[y : y + h, x : x + w]
            parts = [v[sl] for v in (raw, images["atb"], images["base"], images[arm])]
            if include_fixed:
                path = (
                    RUN / "horse/joint-horse" / f"{j - 1:03}.npz"
                    if code == "horse"
                    else RUN / "joint" / code / f"{j:03}.npz"
                )
                with np.load(path) as f:
                    parts.append(f["joint"][sl])
            pack.append(uri(np.hstack(parts)))
            if j == center:
                mini = cv2.resize(raw, (400, 225), interpolation=cv2.INTER_AREA)
                metadata.update(context=uri(mini, ".jpg"), crop=[x, y, w, h])
                grid(
                    f"{name}   /   第 {j} 帧",
                    ["输入原片", "ATB", "A · 原版", version + " · 候选"]
                    + (["R2J · 主体合焦"] if include_fixed else []),
                    [parts],
                    375,
                    "原片与高斯成片按 720p 编码前画面裁切。ATB 以 576p 生成，放大后取同一位置。",
                ).save(web / f"panels/{key}.png")
        put(web / (key + ".json"), pack)
        cases.append(metadata)
        print(key, flush=True)
    put(
        web / "metadata.json",
        {"variant": arm, "folder": folder, "clips": cases, "include_fixed": include_fixed},
    )
    page = (
        Path(__file__)
        .with_suffix(".html")
        .read_text()
        .replace("__VERSION__", version)
        .replace("__CLIPS__", json.dumps(cases, ensure_ascii=False))
    )
    description = {
        "R1": "在同一渲染上学习如何分配轮廓附近的虚化量，并限制失焦背景的纹理回流。",
        "R3": "结合 R1 和新学的前后景颜色分解。依据主体内部深度、轮廓运动和毛发细节，决定局部是否允许离焦。",
    }[version]
    if include_fixed:
        description += "R2J 使用同一套网络，让主体轮廓保持合焦。按住 2 原位查看 R2J，松开恢复。"
    page = page.replace("__DESCRIPTION__", description).replace("__FIXED__", json.dumps(include_fixed))
    if include_fixed:
        page = page.replace("同帧 · 同一裁块 · 编码前画面", "同一裁块 · 按住 1 看 A，按住 2 看 R2J")
    data = {c["key"]: json.loads((web / (c["key"] + ".json")).read_text()) for c in cases}
    for file, content in [("index.html", {cases[0]["key"]: data[cases[0]["key"]]}), ("offline.html", data)]:
        with (web / file).open("x") as f:
            f.write(page.replace("__PACKS__", json.dumps(content)))


def with_reference(tag):
    """Select the smallest, median and largest paired video deltas.

    Every crop is from the middle frame, centred on the densest area of
    reference boundary pixels. Neither output nor error selects the crop.
    """
    from route3_ff_motion.metrics import MOVIE, outputs
    from src.ff_alpha import distance

    rows = []
    for mode in ["flat", "tilt-vda"]:
        for file in sorted((RUN / "metrics" / (mode + "-576")).glob("*-??.json")):
            rec = json.loads(file.read_text())
            rows.append((mode, rec["code"], {k: r["PSNR"] for k, r in rec["mean"].items()}))
    assert len(rows) == 27
    folder = RUN / tag
    folder.mkdir()
    manifest = {}
    for other in ("A", "ATB"):
        ordered = sorted(rows, key=lambda item: item[-1]["R3"] - item[-1][other])
        patches = []
        detail = []
        for num in [0, 13, 26]:
            mode, code, scores = ordered[num]
            root = (MOVIE if mode == "flat" else RUN / "tilt") / code
            rendered, alpha = outputs(root, mode, 5, native576=True)
            raw = cv2.resize(
                cv2.imread(str(root / "input/00006.png")), (1024, 576), interpolation=cv2.INTER_AREA
            )[:, :, ::-1]
            w, h = 192, 108
            edge = cv2.resize(
                (abs(distance(alpha > 0.5)) <= 4).astype("f"), (1024, 576), interpolation=cv2.INTER_AREA
            )
            sums = cv2.boxFilter(edge, -1, (w, h), normalize=False)
            valid = sums[h // 2 : 577 - h // 2, w // 2 : 1025 - w // 2]
            y, x = np.unravel_index(np.argmax(valid), valid.shape)
            stack = [raw, rendered[1], rendered[2], rendered[-1], rendered[0]]
            patches.append([im[y : y + h, x : x + w] for im in stack])
            detail.append({"clip": code, "box": [int(x), int(y), w, h], "delta": scores["R3"] - scores[other]})
        names = ["输入原片", "ATB", "A · 原版", "R3 · 候选", "光学参考"]
        info = "     ".join([f"{v['clip']}   {v['delta']:+.2f} dB" for v in detail])
        canvas = grid(
            f"原生 576p    /    R3 相对 {other} 的逐段 PSNR 差     ·     从上到下为最低、中位和最高",
            names,
            patches,
            352,
            f"均取第 6 帧参考轮廓最密的区域。   {info}",
        )
        canvas.save(folder / f"paired-{other}.png")
        manifest[other] = detail
    put(folder / "selection.json", manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--folder", default="guard")
    p.add_argument("--arm", default="low")
    p.add_argument("--version", default="R1")
    p.add_argument("--include-fixed", action="store_true")
    p.add_argument("--reference", action="store_true", help="Render two native-576p synthetic reference sheets")
    a = p.parse_args()
    if a.reference:
        with_reference(a.tag)
    else:
        build(a.tag, a.folder, a.arm, a.version, a.include_fixed)
