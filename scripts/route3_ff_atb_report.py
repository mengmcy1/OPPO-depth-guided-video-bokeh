"""Measure appearance on the common grid and relate it to the estimated blur radius."""

import argparse
import json

import cv2
import numpy as np
from route3_ff_atb import OUT, ROOT, origin, put
from route3_ff_atb_review import LABELS, SIZES, TITLES, common, frames
from route3_ff_controlled import RADIUS


def contour(m):
    inner = cv2.distanceTransform(m.astype("uint8"), cv2.DIST_L2, 5)
    outer = cv2.distanceTransform((~m).astype("uint8"), cv2.DIST_L2, 5)
    return {"interior": inner > 4, "exterior": outer > 20}


def residual(rgb):
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f")
    return abs(y - cv2.blur(y, (3, 3)))


def diagnostics(code):
    source = origin(code)
    root = OUT / code
    n = SIZES[code]
    with np.load(source / "track.npz") as f:
        masks = f["masks"]
    with np.load(root / "input/controls.npz") as f:
        q, zf = f["q"], f["focus"]
    vda = json.loads((root / "vda/render.json").read_text())
    strong = json.loads((root / "strong/render.json").read_text())
    atb = json.loads((root / "atb/run.json").read_text())
    check = json.loads((source / "render.json").read_text())
    assert strong["pupil_gain"] == 3 and atb["K"] == 16
    assert len(vda["frames"]) == len(masks) == len(strong["frames"]) == atb["clip_frames"] == len(q) == n
    methods = ["raw", "atb", "C", "strong", "vda"]
    if code == "libby":
        methods.append("bridge")
    rows = []
    for j, row in frames(code, methods):
        i = j - 1
        a = strong["frames"][i]
        assert abs(a["focus"] - check["frames"][i]["raw_focus"]) < 1.0e-6
        mask = cv2.resize(masks[i].astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
        regions = contour(mask)
        scaled = common(row)
        hf = {}
        for method, rgb in scaled.items():
            h = residual(rgb)
            hf[method] = {key: float(h[sel].mean()) for key, sel in regions.items()}
        outside = regions["exterior"]
        with np.load(source / "gaussians" / f"{i:06d}.npz") as f:
            z = f["z"][112:400]
        projected = cv2.resize(z, (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT)
        rx = (1 / projected[outside] - 1 / a["focus"]) * a["fx"] * 0.025 / 1.4
        q8 = cv2.resize(q[i], (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT)
        vx = (q8[outside].astype("f") / 255 - zf[i]) * RADIUS
        rows.append(
            {
                "frame": j,
                "residual": hf,
                "C_radius": float(np.median(abs(rx))),
                "C_near_fraction": float((rx > 0).mean()),
                "vda_radius": float(np.median(abs(vx))),
                "vda_near_fraction": float((vx > 0).mean()),
            }
        )
    assert len(rows) == n
    put(root / "appearance.json", rows)
    stats = {
        k: float(np.median([r[k] for r in rows]))
        for k in ("C_radius", "vda_radius", "C_near_fraction", "vda_near_fraction")
    }
    for name in ("interior", "exterior"):
        means = {method: float(np.mean([r["residual"][method][name] for r in rows])) for method in methods}
        stats[name] = {method: val / means["raw"] for method, val in means.items()}
    stats.update(
        n=n,
        atb_seconds=atb["clip_render_s"],
        peak_reserved=atb["peak_reserved_gib"],
        max_control_error=max(x["max_error_px"] for x in vda["frames"]),
    )
    print(code, stats, flush=True)
    put(root / "summary.json", stats)


def report():
    scenes = {k: json.loads((OUT / k / "summary.json").read_text()) for k in SIZES}
    for k, stats in scenes.items():
        rows = json.loads((OUT / k / "appearance.json").read_text())
        assert len(rows) == stats["n"] == SIZES[k]
        for region in ["exterior", "interior"]:
            for method, value in stats[region].items():
                np.testing.assert_allclose(
                    value,
                    np.mean([r["residual"][method][region] for r in rows])
                    / np.mean([r["residual"]["raw"][region] for r in rows]),
                )
        run = json.loads((OUT / k / "atb/run.json").read_text())
        controls = json.loads((OUT / k / "input/vda.json").read_text())
        stats.update(atb_allocated_gib=run["peak_allocated_gib"], vda_seconds=controls["seconds"])
        assert run["clip_frames"] == controls["frames"] == stats["n"] and stats["max_control_error"] < 1.0e-4
    post = json.loads((OUT / "post-align.json").read_text())
    names = ["C", "bridge", "spatial", "temporal", "strong", "vda", "atb"]
    labels = dict(LABELS, spatial="C · 同帧两侧修正")
    detail = {
        m: {area: post["summaries"][area][m]["excess27"]["avg"] for area in ["centre", "left", "band"]}
        for m in names
    }
    rail = {method: [v[method] for v in post["radius"][3:6]] for method in ["C", "spatial", "temporal"]}
    assert [v["frame"] for v in post["radius"][3:6]] == [26, 27, 28]
    info = {
        "base": "8755cc6",
        "date": "2026-12-16",
        "device": "RTX 5090 32 GB, GPU 0",
        "input": "DAVIS full resolution RGB resized to 720p, same tracked subjects. No bokeh targets. Prior full clips from route3-ff-track and route3-ff-transfer.",
        "ATB": {
            "commit": run["commit"],
            "weights": "any-to-bokeh/checkpoints",
            "seed_per_clip": 0,
            "resolution": [1024, 576],
            "window": 4,
            "overlap": 2,
            "decode": 2,
            "K": 16,
            "VDA": controls["commit"],
            "control": "Video Depth Anything ViT-L 518. Each clip normalized as one unit, PNG8 truncation. Focus is the tracked-mask mean disparity rounded to five decimals.",
        },
        "C": "v3 720p, K32, 50mm f/1.4. Strong uses the same input geometry and focus with --pupil-gain 3. Effective f/0.467. The automatic in-focus correction can disengage.",
        "3DGS+VDA": {
            "radius_per_disparity_px_720p": RADIUS,
            "calibration": "W4/D2 plane 1.2487796264658388 px/native strength at 1024. Control sensitivity only, not equivalence to optical blur. Same VDA and focal disparity as ATB, cap subject to 0.5px. Retain v3 rear ratio and colour, extend rear alone. Not metric.",
        },
        "metric": "Common grid 1024x576. Each frame mean abs(8-bit luma - 3x3 box). Mean over frames then divide by the source value. Interior >4 px inside the original track, exterior >20 px outside. Texture and encoding affect this proxy. Median of median predicted radii (720p units), C before lift and correction, VDA plane calibration. Positive signed radius on the nearer side.",
        "scenes": scenes,
        "pole": {
            "region": "Post hoc. Geometric medians on 15x85 y420:505 near the pillar axis. For brightness, align the same raw patch at f027 via NCC, compare f026-027 and f027-028 on the aligned 720p sensor, ATB cubic resize. Mean absolute difference of signed luma steps vs raw. Left edge contains background and dog. Not pure flicker.",
            "median_radius_26_28": rail,
            "excess_luma": detail,
            "min_ncc_26_28": min(x[-1] for x in post["frames"][3:6]),
        },
        "decision": "Keep C, leave virtual pupil multiplier configurable. Prefer VDA controls for the next ablation. Neither correction solved the observed flicker. Do not promote on four clips.",
        "artifacts": {
            "root": str(OUT.relative_to(ROOT)),
            "web": "web/index.html",
            "report": "汇总.md",
            "frames": "{clip}/appearance.json",
            "pole": "post-align.json",
        },
    }
    lines = [
        "# 怎么读",
        "",
        "[打开同步复核页](web/index.html)。综合对照左上为原片，右上为 Any-to-Bokeh（ATB），左下为原 C，右下为 3DGS + VDA。光圈强度页下排比较 C 和虚拟光圈半径乘 3。两两放大可自由选择。栏杆局部默认停在第 27 帧。",
        "",
        "## 结果与判断",
        "",
        "山羊的远处山坡在 C 下仍然很清楚。三倍光圈有改善，但羊毛也开始变软。改用视频深度后，山坡更均匀地虚化，羊角和毛发仍较清楚。跑犬的地面在 C 和 VDA 下也有明显的前后关系差异。现有证据支持优先检查深度层间距、选焦和强度映射，不建议全局直接改三倍。",
        "",
        "## 条件",
        "",
        "四段共 176 帧。使用同一组 DAVIS 图像、单点主体跟踪和时间索引。ATB 和 C 各自按自己的深度选焦。所有方法都未根据这些视频重新训练。",
        "",
        "- C 使用原 v3、双层高斯、参考焦距 50 mm、f/1.4、32 个光圈采样点。三倍光圈以同样的几何与焦点运行，等效 f/0.467，是创作控制。原先只有在焦内启用的轮廓处理可能自动退出。",
        "- ATB 使用公开作者权重、VDA 视频深度和该帧跟踪区域内的平均视差选焦。K=16 是 ATB 强度。按项目低显存设置，每窗 4 帧、重叠 2 帧、每次解码 2 帧，区别于作者示例的 8 帧窗口。实测显存峰值预留 23.56 GiB，ATB 部分不含 VDA 和模型加载。",
        "- 3DGS + VDA 给高斯前层使用同一份 VDA 视差和焦点，沿用 v3 预测的前后深度比和后层颜色，保留主体 0.5 像素清晰保护。用早先的平面标定换算控制量，距离单位不作公制解释。没有验证和 ATB 的实际离焦强度等价，不能把两者的差距全归于渲染器。",
        "- ATB 输出为 1024×576，三维方法输出为 1280×720。整图比较按 1024×576，指标用原始导出的 PNG 和解码视频，未使用网页二次转码的画面。",
        "",
        "## 虚化强度与细节",
        "",
        "半径是按 720p 表示的控制量。每帧先在主体外取绝对值中位数，再跨帧取中位数。C 取自上采样和轮廓修补前，VDA 使用平面标定。",
        "",
        "| 视频 | 帧数 | C 半径 px | 三倍参考 px | VDA 参考 px | ATB 管线秒 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, v in scenes.items():
        lines.append(
            f"| {TITLES[k]} | {v['n']} | {v['C_radius']:.2f} | {3 * v['C_radius']:.2f} | {v['vda_radius']:.2f} | {v['atb_seconds']:.1f} |"
        )
    lines += [
        "",
        "表中为相对于原片的局部纹理量。每帧先算 8 位亮度与 3×3 均值的绝对差，再对区域、帧分别取平均，最后除以原片的结果。主体外是跟踪边界以外超过 20 像素的区域，可能含近处物体。主体内去除 4 像素边缘。数值偏低表示细节更少，编码、重建、噪声也会改变数值。不能当作质量排名。",
        "",
        "| 视频 | 范围 | 原 C | 三倍光圈 | 3DGS + VDA | ATB |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for k, v in scenes.items():
        for region, title in [("exterior", "主体外"), ("interior", "主体内")]:
            vals = " | ".join(f"{v[region][m]:.1%}" for m in ("C", "strong", "vda", "atb"))
            lines.append(f"| {TITLES[k]} | {title} | {vals} |")
    lines += [
        "",
        "## 隔栏奔跑第 27 帧",
        "",
        "按播放器从 1 开始计数。原片中浅色斜纹已经存在，位置随栏杆移动。杆中心在第 27 帧未被选作主体，也未触发焦内轮廓处理。跨窗融合到这里已接近原 C 的预测。两个新增修正只改主体外的近侧几何，分别依靠同帧两侧颜色与深度支持、前后两帧在运动搜索附近找到的相似颜色与一致深度。没有混合邻帧颜色。",
        "",
        "| 预测半径 px | 第 26 帧 | 第 27 帧 | 第 28 帧 |",
        "|---|---:|---:|---:|",
    ]
    for k, vals in rail.items():
        lines.append("| " + labels[k] + " | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    lines += [
        "",
        "几何取 y=420 至 504、杆中心 15 像素宽。成片则以第 27 帧相同的 15×85 像素原图块为参考，用原片相关性搜索对齐的栏杆位置。各方法用同一组位置，ATB 双三次放大。下表是两对相邻帧的亮度变化与原片之差的平均绝对值。较宽的区域会包含跑动的狗和背景，属于针对该处的诊断。",
        "",
        "| 方法 | 杆中心 | 杆左缘 | 含两侧的 41 px 宽带 |",
        "|---|---:|---:|---:|",
    ]
    for k, vals in detail.items():
        lines.append("| " + labels[k] + " | " + " | ".join(f"{x:.2f}" for x in vals.values()) + " |")
    lines += [
        "",
        "前后帧修正稳住了半径，但没有降低局部的额外亮度变化。三倍光圈使此处变化加大。VDA 对照有改善，仍可见轮廓误差。四段实拍没有虚化真值，单个栏杆也无法代表全部遮挡情况。两种局部修正和 VDA 都未替换默认 C。",
        "",
        "## 复现与产物",
        "",
        "在项目根目录显式选择获准设备并设置 PYTHONPATH 包含根目录与 scripts。上游缓存来自实拍主体跟焦与新片段迁移两轮。用 conda-magicbokeh 执行 route3_ff_atb.py vda，再用 conda-any2bokeh 执行同一脚本的 render。全程使用本地权重。",
        "",
        "其余使用 route3 环境。route3_ff_video.py 复用原跟踪和高斯预测，指定 --pupil-gain 3、--samples 32、--render-long-side 1280。route3_ff_controlled.py 使用 VDA 控制，route3_ff_rail.py 默认同帧修正，--temporal 启用前后帧修正。route3_ff_atb_report.py、route3_ff_atb_rail_score.py 分别计算整图和局部，route3_ff_atb_review.py 生成各场景、栏杆和页面。",
        "",
        "ATB 使用 [Any-to-Bokeh](https://github.com/vivoCameraResearch/any-to-bokeh) 本地公开实现及配套 [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything)。作者实现的许可见本地 LICENSE.txt。",
    ]
    return info, lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", choices=[*SIZES, "summary"])
    cv2.setNumThreads(1)
    key = parser.parse_args().code
    if key == "summary":
        result, body = report()
        put(ROOT / "03_实验记录/records" / f"{OUT.name}.json", result)
        with (OUT / "汇总.md").open("x") as f:
            f.write("\n".join(body) + "\n")
    else:
        diagnostics(key)
