"""Final visual verification. Reuse the viewer for synchronized RGB8 playback."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_video_io import dump

from .edge_review import save_webp
from .motion_variants import PRIORS, read_frames
from .stats import read
from .visibility_review import page as earlier_page
from .visibility_sequence_score import load_pred

# Exported color views come from the same 25 centered observations.
LABELS = dict(
    original="原版",
    site="断边修正",
    atb="ATB",
    raw="原片",
    diagnostic="反查诊断",
    net="未筛选分层",
    fixed="当前证据",
    held="逐像素延续",
    flat="平面形状",
    deep="学习厚度",
    collapse="移除厚度",
    motion_weight="当前证据图",
    held_weight="逐像素延续图",
    site_weight="断边证据图",
    difference="修正量 ×4",
    transition="片尾变化 ×4",
)
MODES = {
    "result": (
        "实拍对照",
        ["original", "site", "atb"],
        "左为原版，中为运动确认的断边修正，右为同一先验下的 ATB。看右侧斜边与上沿的圆滑度。",
    ),
    "diagnosis": (
        "诊断与修正",
        ["raw", "diagnostic", "site"],
        "中间只修正跨断边的空缺反查，右侧先分出两个表面并补远景。",
    ),
    "history": (
        "片尾复核",
        ["fixed", "held", "site"],
        "第 24–25 帧，左侧证据不足时光晕回来。中间保留前两帧的确认位置。右侧沿同一条断边传播这个判断。",
    ),
    "support": (
        "判断范围",
        ["motion_weight", "held_weight", "site_weight"],
        "白色表示使用新分层，黑色沿用原版。对比第 25 帧右侧带内的小孔。置信图不代表前景透明度。",
    ),
    "shape": (
        "厚度消融",
        ["flat", "deep", "collapse"],
        "同一运动判断和输入。左侧只学平面形状，中间另学深度方向厚度，右侧只压掉已学厚度。",
    ),
    "difference": (
        "差异放大",
        ["difference", "site", "transition"],
        "左图为修正与原版绝对差，右图为修正与逐像素延续绝对差。均放大四倍，黑色表示相同。",
    ),
}
READ = """<details class="notice"><summary>实验条件</summary>
<p>同一山羊片段的前 25 帧，输入控制画布 1280 × 720，成像 1024 × 576。画面裁块跟随岩石。两种先验共用 K=16 的控制设定，实际离焦半径可以不同。ATB 是视觉参照，实拍没有光学真值。</p>
<p>右侧斜边和石头上沿都在主体掩码以外。新版本只在深度与 RGB 都支持断边且运动有证据时启用。仅保留两帧判断，不沿用成片颜色。使用固定形状的高斯，未启用学习厚度。</p>
<p>按 Z 可放大，空格播放，左右键逐帧。旧页面仍可比较光圈增补、核形状、真实取色和变化焦点。</p></details>"""


def html():
    source = earlier_page()

    def sub(text, left, right, value):
        begin = text.index(left)
        return text[:begin] + value + text[text.index(right, begin) :]

    source = sub(source, "<title>", "</title>", "<title>岩石断边修正 · 实拍")
    source = sub(
        source,
        "<header>",
        '<button id="full">',
        '<header><h1>岩石断边 · 25 帧复核</h1><nav><a href="../visibility/index.html#ablation">光圈增补</a>'
        '<a href="../steps/index.html#layers">分层预测</a><a href="cards.html">已知答案</a>',
    )
    items = "".join(f'<button data-mode="{k}">{v[0]}</button>' for k, v in MODES.items())
    source = sub(source, '<button data-mode="result"', "</nav>", items)
    source = sub(source, "<details", "</main>", READ)
    labels = json.dumps(LABELS, ensure_ascii=False)
    presets = json.dumps({k: r[1:] for k, r in MODES.items()}, ensure_ascii=False)
    return sub(source, "const tags=", "const config=", f"const tags={labels};\nconst presets={presets};\n")


def small_blanks(accept, current):
    # Support diagnostic only. This is not a component count of visible artifacts.
    mask = (current.astype("f") < 0.05 * accept) & (accept >= 180)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    pts = [
        int(n)
        for x, y, w, h, n in stats[1:]
        if x > 0 and y > 0 and x + w < 260 and y + h < 180 and 3 <= n <= 180
    ]
    return len(pts), sum(pts)


def export(args, p, j):
    num = f"{j + 1:02}"
    info = read(args.rays / num / (p + ".json"))
    y, x = info["top"], info["left"]
    roi = np.s_[y : y + 180, x : x + 260]
    source = read_frames(args.real / p / "goat" / f"{j:05}.npz")
    ref = source["after"]
    frames, maps = load_pred(args, "goat", p, j, ref)
    ims = {k: im[roi] for k, im in {**frames, **maps}.items()}
    with np.load(args.steps / "checked" / p / "goat" / f"{j:05}.npz") as z:
        accept = z["accepted"][roi]
        ims["net"] = ref[roi] + z["net"][roi]
    with np.load(args.rays / num / (p + "-inputs.npz")) as f:
        ims.update(original=ref[roi], raw=f["raw"], atb=f["atb"])
        np.testing.assert_array_equal(ims["raw"], source["off"][roi])
    with np.load(args.rays / num / (p + "-one.npz")) as f:
        ims["diagnostic"] = f["redirect"]
        np.testing.assert_array_equal(ims["original"], f["normal"])
    for label, k in [("difference", "original"), ("transition", "held")]:
        ims[label] = (abs(ims["site"].astype("i2") - ims[k]) * 4).clip(0, 255).astype("uint8")
    assert set(ims) == set(LABELS)
    for label, img in ims.items():
        save_webp(args.web / f"{num}-{p}-{label}.webp", img[:, :, ::-1] if img.ndim == 3 else img)
    return {key: small_blanks(accept, ims[key]) for key in maps}


def cards(args):
    # These views only translate and juxtapose exact renderer outputs.
    head = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>已知答案 · 遮挡</title>
<link rel="stylesheet" href="../review/style.css"><style>
main{max-width:1240px}section{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}
img{display:block;width:100%;height:auto}section p{margin:4px 0;color:var(--accent)}
h2{margin:25px 0 6px;font-size:18px}h1{font-size:21px}p{line-height:1.5}
@media(max-width:700px){section{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style><main><header><h1>已知答案 · 遮挡</h1><a href="index.html">回到实拍</a></header>"""
    body = [head]
    for title, caption, src, cols, parts in [
        (
            "近焦 · 细杆",
            "相同的断边预测，比较显式分层与两种投影核。",
            "matched/near-11.png",
            8,
            [(1, "参考图"), (3, "现有分层"), (4, "分组高斯"), (5, "二维分组")],
        ),
        (
            "远焦 · 细杆",
            "中心杆变虚，右侧学习厚度可能影响原本清晰的背景。放大查看背景线条。",
            "matched/far-11.png",
            8,
            [(1, "参考图"), (4, "分组高斯"), (6, "二维累积"), (7, "学习厚度")],
        ),
        (
            "三层 · 次序交换",
            "这里提供每个表面的颜色和覆盖率。不同颜色的光线在物体交界处交换前后次序。",
            "three-rank/7-0.035.png",
            7,
            [(0, "连续光线参考"), (1, "全局固定层序"), (2, "只按深度差分组"), (4, "局部层号与排序")],
        ),
        (
            "三层 · 核对照",
            "同一组候选，用局部层号分开表面后，两种投影核的观感接近。",
            "three-rank/8-0.035.png",
            7,
            [(0, "连续光线参考"), (4, "分组高斯"), (5, "二维分组"), (6, "二维累积")],
        ),
    ]:
        image = cv2.imread(str(args.root / src))
        width = image.shape[1] // cols
        body.append(f"<h2>{title}</h2><p>{caption}</p><section>")
        for i, name in parts:
            url = "card-" + src.replace("/", "-").split(".png")[0] + f"-{i}.webp"
            save_webp(args.web / url, image[:, i * width : (i + 1) * width])
            body.append(f'<div><p>{name}</p><a href="{url}"><img alt="{name}" src="{url}"></a></div>')
        body.append("</section>")
    body.append("</main></html>")
    with (args.web / "cards.html").open("x") as f:
        f.write("".join(body))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("real", "rays", "steps", "root", "web"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    args.predicted = args.root / "motion-davis"
    args.remembered = args.root / "motion-hold"
    args.site = args.root / "motion-sites"
    args.web.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    rows = {}
    with ThreadPoolExecutor(4) as pool:
        for p in PRIORS:
            tasks = [pool.submit(export, args, p, j) for j in range(25)]
            rows[p] = [v.result() for v in tasks]
    cards(args)
    with (args.web / "index.html").open("x") as f:
        f.write(html())
    dump(args.root / "confidence_holes.json", rows)
    print(len(LABELS) * 50 + 16, "verified WebPs")
