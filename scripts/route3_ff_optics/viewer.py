"""Build a self-contained visual review using only measured images and metrics."""

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from route3_ff_optics.data import OUT, split
from route3_ff_optics.flow_cases import CASES, ROOT
from route3_ff_optics.flow_gallery import TITLES, heat
from route3_ff_optics.stats import pooled, rows


def read(path):
    return json.loads(path.read_text())


def pack(rgb, w=576, *, lossless=False):
    if rgb.shape[1] > w:
        rgb = cv2.resize(rgb, (w, round(rgb.shape[0] * w / rgb.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".webp", rgb[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 101 if lossless else 90])
    if not ok:
        raise RuntimeError("WebP encoding unavailable")
    return "data:image/webp;base64," + base64.b64encode(buf).decode()


def flow_case(code):
    base = ROOT / code
    a = np.load(base / "raw.npy", mmap_mode="r")
    f = np.load(base / "raft.npy", mmap_mode="r")
    trial = np.load(base / "controls.npy", mmap_mode="r")
    diag = read(ROOT / "distribution.json")[code]
    peak = diag["track"]["peak_1based"] - 1
    replay = read(base / "replay.json")
    extra = read(base / "interventions.json")
    tag = diag["patch"]
    dx = abs(tag["values"]["single"]["flow"][0])
    direction = "向右" if code == CASES[0] else "向左"
    n = tag["size"]
    subtitle = f"峰值出现在第 {peak + 1}→{peak + 2} 帧。天空中 {n}×{n} 的区域逐像素不变，估计光流却{direction} {dx:.2f} px。"
    clips = []
    for j, views in enumerate(a):
        i = min(j, 9)
        errors = abs(f[i, [2, 3]] - f[i, 1]).mean(1)
        seq = [pack(views[k]) for k in [1, 2, 3, 0]]
        seq.extend(pack(heat(d)) for d in errors)
        seq.extend(pack(x) for x in trial[j])
        clips.append(seq)
    labels = [
        "合成参考",
        "ATB",
        "前馈高斯 · 汇报版",
        "输入原片",
        "ATB 光流差",
        "前馈高斯光流差",
        "换真值掩码",
        "固定对焦值",
        "用合成背景层距",
    ]
    note = (
        "主体跟踪连续。离两帧主体都超过 8 px、原片和参考均不变的背景，贡献了与 ATB 差值的 89.4%。"
        if code == CASES[0]
        else "第 1 帧有漏跟，第 4→5 帧的异常更集中在驼背上方。背景虚化半径约 15.7 px，参考是 3.2 px。"
    )
    stats = [
        ["ATB", replay["ATB"]["FD"]],
        ["汇报版", replay["single"]["FD"]],
        ["真值掩码", extra["true_mask"]["fd"]],
        ["固定焦点", extra["held_focus"]["fd"]],
        ["合成层距", extra["true_gap"]["fd"]],
    ]
    errors = [replay[k]["pair_fd"] for k in ("ATB", "single")] + [
        extra[k]["pair_fd"] for k in ("true_mask", "held_focus", "true_gap")
    ]
    return {
        "title": TITLES[code] + " · " + code,
        "head": subtitle,
        "note": note,
        "labels": labels,
        "stats": stats,
        "clips": clips,
        "extra": errors,
        "start": peak,
        "fps": 3,
        "cols": 3,
        "patch": tag,
    }


def horn():
    movie = cv2.VideoCapture(str(OUT / "OPPO-horn-travel.mp4"))
    clips = []
    for j in range(33):
        ok, frame = movie.read()
        if not ok:
            raise RuntimeError(j)
        clips.append(
            [
                pack(frame[y + 50 : y + 430, x : x + 600, ::-1][::2, ::2], lossless=True)
                for y in (0, 434)
                for x in (0, 600)
            ]
        )
    movie.release()
    return {
        "title": "山羊 · 33 帧",
        "head": "第 12 帧，羊角下的山坡纹理被当成前景保留。",
        "note": "局部试验只处理掩码外、位于细长结构附近、深度明显更远的像素，并留出运动经过的范围。整段轮廓时序误差仍从 6.14 升到 6.19，保留为候选。",
        "clips": clips,
        "labels": ["实拍原片", "ATB", "PPT 版本", "局部修正 · 运动保护"],
        "start": 11,
        "fps": 6,
        "cols": 2,
    }


def synthetic():
    table = rows("ablate-adaptive", "ablate-emit")
    items = []
    for i, label in [(7, "方格"), (3, "灯泡包装"), (11, "辐射细线"), (18, "鞋带"), (27, "木偶")]:
        name = split()[1][i]
        key = next(s for s in table if s["meta"]["scene"] == name)
        raw = np.load(OUT / "batch" / name / "x.npy", mmap_mode="r")[:, :, :3]
        f = OUT / "ablate-adaptive/frames" / name
        arrays = [
            np.load(path, mmap_mode="r")
            for path in [
                f / "target.npy",
                f / "adaptive_fixed.npy",
                f / "adaptive.npy",
                OUT / "ablate-emit/frames" / name / "emit.npy",
            ]
        ]
        frames = []
        labels = []
        differences = [
            pooled([key], "adaptive", "edge", (k,)) - pooled([key], "adaptive:fixed", "edge", (k,))
            for k in (0, 2)
        ]
        for j, k in enumerate([0, 2]):
            source, control, gs, emitted = [v[k].transpose(1, 2, 0) for v in arrays]
            # Select high-disagreement crops, regardless of method ranking.
            amount = abs(gs.astype("f") - control).mean(2)
            sums = cv2.integral(amount)
            r = 176
            sums = sums[r:, r:] - sums[:-r, r:] - sums[r:, :-r] + sums[:-r, :-r]
            a, b = np.unravel_index(sums.argmax(), sums.shape)
            cut = np.s_[a : a + r, b : b + r]
            face = raw.copy()
            cv2.rectangle(face, (b, a), (b + r - 1, a + r - 1), (58, 253, 205), 2)
            frames.append(
                [
                    pack(v, lossless=True)
                    for v in [face, source[cut], control[cut], gs[cut], emitted[cut], raw[cut]]
                ]
            )
            labels.append(f"{'近焦' if j == 0 else '远焦'} · 完整边界区 PSNR 变化 {differences[j]:+.2f} dB")
        items.append(
            {
                "title": label + " · " + name[9:12],
                "head": "同一份分层，只切换高斯投影属性。绿框为差别最大的局部。",
                "clips": frames,
                "note": "分数比较学习高斯与固定高斯的整帧边界区。最后的 Query 另加一层。两档均为 f/1.4，局部框按两种高斯的图像差选取。",
                "labels": [
                    "输入全景",
                    "Cycles 参考",
                    "固定高斯属性",
                    "学习高斯属性",
                    "增加独立 Query 层",
                    "输入局部",
                ],
                "names": labels,
                "start": int(i == 11),
                "cols": 3,
            }
        )
    return items


def video():
    result = []
    for code, title, where in [
        ("goat", "山羊", 12),
        ("swan", "天鹅", 1),
        ("dog", "跑犬", 31),
        ("libby", "隔栏奔跑", 27),
    ]:
        clips = []
        tags = []
        for path in sorted((OUT / "review").glob(f"{code}-*.npz")):
            tags.append(int(path.stem.split("-")[1]))
            with np.load(path) as first, np.load(OUT / "review-local" / path.name) as second:
                np.testing.assert_array_equal(first["rgb"], second["rgb"])
                clips.append(
                    [
                        pack(v)
                        for v in [
                            first["rgb"],
                            first["ATB"],
                            first["original"],
                            first["mixed"],
                            first["planes"],
                            second["local"],
                        ]
                    ]
                )
        result.append(
            {
                "title": title,
                "head": "原版保留背景层次，全背景更新会让部分近景也失焦。",
                "clips": clips,
                "labels": ["输入原片", "ATB", "原版连续拉焦", "全背景更新", "固定两平面", "仅更新遮挡区"],
                "note": "四段沿用相同的拉焦进度。实拍没有真实光学参考，不按模糊程度判断胜负。山羊第 12 帧请检查左下角近石的纹理。",
                "names": [f"第 {j} 帧" for j in tags],
                "cols": 3,
                "start": tags.index(where),
            }
        )
    return result


def emit_page(data, doc, name):
    page = doc.replace("/*REVIEW_DATA*/", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    with name.open("x") as f:
        f.write(page)
    print(name, name.stat().st_size)


def run(name):
    data = [
        {"name": "光流异常", "items": [flow_case(c) for c in CASES]},
        {"name": "羊角轮廓", "items": [horn()]},
        {"name": "高斯贡献", "items": synthetic()},
        {"name": "实拍拉焦", "items": video()},
    ]
    document = Path(__file__).with_name("viewer.html").read_text()
    emit_page(data, document, OUT / (name + ".html"))
    web = OUT / name
    web.mkdir()
    for g, group in enumerate(data):
        for k, scene in enumerate(group["items"]):
            for j, row in enumerate(scene["clips"]):
                for i, src in enumerate(row):
                    path = web / f"img-{g}-{k}-{j}-{i}.webp"
                    with path.open("xb") as f:
                        f.write(base64.b64decode(src.split(",", 1)[1]))
                    row[i] = path.name
    emit_page(data, document, web / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    cv2.setNumThreads(1)
    run(parser.parse_args().name)
