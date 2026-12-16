"""Summarize trajectory and partial-coverage diagnostics without storing frame data in Git."""

import json

import cv2
import numpy as np
from route3_ff_flicker import OLD, OUT, ROOT, luma, raw, video_frames, zones

MODES = ("B", "direct", "matte", "guard")


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def high_frequency(masks, code):
    result = {}
    for label in ("input", "B", "guard"):
        frames = (
            raw(code, None)
            if label == "input"
            else video_frames(OUT / f"full-{label}-{code}/bokeh.mp4", len(masks))
        )
        stats = {}
        for mask, image in zip(masks, frames, strict=True):
            y = luma(image).astype("f")
            hf = abs(y - cv2.blur(y, (3, 3)))
            for k, roi in zones(mask, code).items():
                if k in ["neck_core", "core", "distant", "edge", "neck_edge"]:
                    stats.setdefault(k, []).append(float(hf[roi].mean()))
        result[label] = {k: float(np.mean(f)) for k, f in stats.items()}
    return result


def summarize(code):
    with np.load(OUT / f"full-B-{code}/track.npz") as f:
        masks = f["masks"]
    with np.load(OLD / f"extend-{code}/track.npz") as f:
        np.testing.assert_array_equal(masks[:22], f["masks"])
    motion = read(f"full-pairs-{code}")
    settings = read(f"full-B-{code}/render")
    assert len(settings["frames"]) == len(motion) == len(masks)
    for v, row in zip(settings["frames"], motion, strict=True):
        assert abs(v["raw_focus"] - row["focus"]) < 1.0e-6 and row["coverage"] <= row["proposed"]
    zeros = [v["zero"] for v in motion if v["zero"]]
    assert len(zeros) == 4 and min(z["visible"] for z in zeros) >= 50 and min(z["layers"] for z in zeros) >= 60
    archive = json.loads((OLD / f"extend-{code}/render.json").read_text())
    shift = [abs(v["fx"] * 0.025 / 1.4 * (1.0 / v["raw_focus"] - 1.0 / v["focus"])) for v in archive["frames"]]
    scores = {k: read(f"full-{k}-{code}") for k in MODES}
    zones_kept = list(scores["B"]["merged"])
    stats = {}
    pairs = {}
    for name in zones_kept:
        pairs[name] = {}
        for mode, data in scores.items():
            rows = [r for r in data["pairs"] if r["zone"] == name]
            assert len(rows) == len(masks) - 1
            for v, ref in zip(rows, [r for r in scores["B"]["pairs"] if r["zone"] == name], strict=True):
                assert v["source"] == ref["source"] and v["pair"] == ref["pair"]
            pairs[name][mode] = np.array([v["delta"]["mean"] for v in rows])
            assert np.isclose(
                np.average(pairs[name][mode], weights=[v["delta"]["n"] for v in rows]),
                data["merged"][name]["delta"]["mean"],
            )
    for s, sl in [("merged", slice(None)), ("prefix", slice(0, 21)), ("tail", slice(22, None))]:
        entry = {}
        for name in zones_kept:
            gap = (pairs[name]["guard"] - pairs[name]["B"])[sl]
            row = {
                "B_C_pairs": {
                    "lower": int((gap < 0).sum()),
                    "total": len(gap),
                    "median_diff_mean": float(np.median(gap)),
                },
                "source": scores["B"][s][name]["source"],
            }
            for m, data in scores.items():
                item = data[s][name]
                row[m] = {k: item[k] for k in ("delta", "temporal", "difference")}
                assert item["source"] == row["source"]
            entry[name] = row
        stats[s] = entry
    return {
        "frames": len(masks),
        "focus_xy": settings["focus_xy"],
        "track_matches_prefix": True,
        "zero": {
            "checks": len(zeros),
            "min_visible": min(z["visible"] for z in zeros),
            "min_layers": min(z["layers"] for z in zeros),
        },
        "sum_proposed": sum(x["proposed"] for x in motion),
        "sum_active": sum(x["coverage"] for x in motion),
        "hf": high_frequency(masks, code),
        "archived_max_subject_offset_px": max(shift),
        "archive_22": {
            name: read(f"{name}-{code}")["merged"] for name in ("natural", "extend", "direct", "matte")
        },
        "scores": stats,
    }


def run():
    data = {
        "date": "2026-12-16",
        "base": "d2b8c9c",
        "split": "DAVIS 2017 Full-Resolution, blackswan and dog. No synthetic test scenes or GT mattes.",
        "config": {
            "input": "RGB, single first-frame normalized (x,y), DA3 estimated cameras, SAM2.1 Hiera Large",
            "weights": "v3 step-2400, A 1b 30k EMA, tear 18k",
            "window": 11,
            "da3_resolution": 392,
            "predict_long_side": 512,
            "render_size": [1280, 720],
            "fps": 24,
            "focal_mm": 50,
            "stop": 1.4,
            "samples": 32,
            "subject_coc": 0.5,
            "extend_background": True,
            "bridge": False,
        },
        "modes": {
            "B": "subject protection + trailing 3-frame median focus, tracking default",
            "direct": "current-frame median focus",
            "matte": "direct + mixed coverage prior to donor reliability test",
            "guard": "C, matte with reliability gate. --smooth 1 --soft-silhouette",
            "natural": "A in archived 22 frames, --natural-subject",
        },
        "metric": {
            "delta": "abs(temporal output change - temporal input change), same input DIS medium flow, cycle <=1px. 8-bit luma from decoded videos. Lower is more faithful to input changes, not necessarily better blur.",
            "temporal": "abs(temporal output change)",
            "source": "abs(temporal input change)",
            "difference": "abs(output-input) at first endpoint",
            "hf": "frame mean of mean absolute luma minus 3x3 box average",
            "edge": "mask distance <=2 on either side in the first frame. core >3 inside, outside (2,12], distant >24 outside. Non-edge requires both endpoints.",
            "neck": "550<x<790, 110<=y-crown<240. Only used for reporting.",
            "segments": "Full rerender, prefix 1-22, tail 23-end. Crossing pair 22-23 included only in merged. Same video, not independent scenes. Percentiles pool valid pixels. Pair wins compare per-pair means.",
        },
        "scenes": {name: summarize(name) for name in ["swan", "dog"]},
        "decision": "Retain B for tracked autofocus, offer C for review. No training. C reduces excess edge variation, not a claim of absolute accuracy. Strong motion blur and background motion remain.",
        "artifacts": {
            "root": OUT.name,
            "views": ["web/index.html", "web/frames.html", "web/detail.png"],
            "details": "full-{B,direct,matte,guard}-{swan,dog}.json",
            "report": "汇总.md",
        },
    }
    lines = [
        "# 怎么读",
        "",
        "B 是用户偏好的主体保护。C 沿用同一组主体跟踪、前后两层预测和背景修补，渲染时改用当帧主体的对焦距离。前后景可以分开时，在轮廓窄带里估计同一像素中两层各占多少。原 A 仍可选。",
        "",
        "## 实拍复核",
        "",
        "在 [同步视频](web/index.html) 里先看天鹅颈部，再看跑犬转身时的尾巴和爪子。[逐帧页](web/frames.html) 可选原片或两组中间条件。",
        "",
        "下表统计沿原片运动轨迹，对比相邻两帧中成片与原片各自的亮度变化。两种变化之差取绝对值，再取全部有效像素的第 95 百分位。单位为 8 位亮度级。最后一列按每对相邻帧的平均值比较。",
        "",
        "| 区域 | 范围 | B | 只改对焦 | 再加入占比估计 | C 加回退 | C 下降的帧对 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for key, title, area in [
        ("swan", "天鹅颈部", "neck_edge"),
        ("swan", "天鹅全轮廓", "edge"),
        ("dog", "跑犬全轮廓", "edge"),
    ]:
        for section, desc in [("merged", "整段"), ("prefix", "前 22 帧"), ("tail", "第 23 帧起")]:
            r = data["scenes"][key]["scores"][section][area]
            wins = r["B_C_pairs"]
            scores = " | ".join(f"{r[label]['delta']['p95']:.2f}" for label in MODES)
            lines.append(f"| {title} | {desc} | {scores} | {wins['lower']}/{wins['total']} |")
    lines.extend(
        [
            "",
            "## 复核边界",
            "",
            "光流只从原片估计，前后往返误差超过 1 px 的点不参与统计。轮廓取前一帧掩码内外各 2 px，天鹅颈部按头顶向下 110 至 239 px 且横坐标 551 至 789 截取。跟踪和合成不使用这些区域。第 22 到 23 帧的过渡只算入整段。两段各自的前 22 帧用于定位与设计，剩余帧用于同片后段复核，不能代表新场景。全片重新自估相机和深度，前 22 帧的掩码逐元素相同，深度和编码存在小差别。",
            "",
            "直接贴回原图也能降低这项误差。为排查这种情况，另看成片本身的帧间变化、颈部内部和远处的纹理强度。以下为整段汇总。",
            "",
        ]
    )
    for key, title, area in [("swan", "天鹅颈部", "neck_edge"), ("dog", "跑犬全轮廓", "edge")]:
        scene = data["scenes"][key]
        r = scene["scores"]["merged"][area]
        lines.append(
            f"- {title}成片相邻亮度变化的第 95 百分位由 {r['B']['temporal']['p95']:.2f} 变为 {r['guard']['temporal']['p95']:.2f}，原片为 {r['source']['p95']:.2f}。"
        )
    hf = data["scenes"]["swan"]["hf"]
    far = data["scenes"]["dog"]["scores"]["merged"]["distant"]
    lines.extend(
        [
            f"- 颈部内部相对 3×3 邻域均值的绝对亮度差由 {hf['B']['neck_core']:.2f} 变为 {hf['guard']['neck_core']:.2f}，远处由 {hf['B']['distant']:.2f} 变为 {hf['guard']['distant']:.2f}。",
            f"- 跑犬远处背景的成片变化由 {far['B']['temporal']['p95']:.3f} 变为 {far['guard']['temporal']['p95']:.3f}。原片运动拖影仍在，C 也可能让背景跟随当前帧的深度估计波动。",
            "- 两段各抽第 1、22、23 帧和末帧，闭光圈可见层与完整合成均过线。完整合成与原路径逐元素一致。",
            "",
            "## 实现与判读",
            "",
            "B 先限制主体相对本帧中位深度的弥散半径，再用最近三帧的逆对焦距离中位数渲染。这个先后顺序会产生焦点偏移。C 消除这一步偏移，再用内外两侧超过 2 px 的颜色估计前后景两种成分，沿用每条光线原有的后层高斯颜色。离轮廓 4 px 及以上无此改动。前后景最大投影分离从 2 到 4 px 渐入，颜色差需要高于两侧局部波动。证据不足回到当帧跟焦。没有在相邻帧之间混合视频颜色。",
            "",
            "跑犬上未加回退的占比估计比 B 更不稳定。加入回退后，两段轮廓波动均降低。天鹅的无回退版本在本项读数上更低，但无法兼顾跑犬。B 保留默认，C 为可选实拍控制。没有重新训练，没有独立测试集结果。",
            "",
            "## 复现",
            "",
            "使用 route3_ff_video.py，输入 DAVIS 原分辨率 blackswan 和 dog，单点分别为 (0.4, 0.66) 和 (0.43, 0.4)。共同选项为 `--window 11 --resolution 392 --render-long-side 1280 --samples 32 --keep-layers`，使用 SAM 2.1 Hiera Large 跟踪。复现 B 使用 `--no-soft-silhouette --smooth 3`，C 使用 `--soft-silhouette --smooth 1`。A 使用 `--natural-subject`。",
            "",
            "两组共用缓存的消融由 route3_ff_track_pairs.py 生成。route3_ff_flicker.py 用 --full 和 --flow 评价，route3_ff_track_review.py 生成对照，route3_ff_track_report.py 汇总。逐对数据保留在本目录的 full-*.json。",
        ]
    )
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    assert len(payload.encode()) < 300000
    record = ROOT / "03_实验记录/records" / f"{OUT.name}.json"
    if record.exists():
        if json.loads(record.read_text()) != data:
            raise FileExistsError("Different run already recorded")
    else:
        with record.open("x") as handle:
            handle.write(payload)
    with (OUT / "汇总.md").open("x") as handle:
        handle.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    cv2.setNumThreads(2)
    run()
