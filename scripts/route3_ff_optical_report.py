"""Pool registered optical trials and keep labeled controls out of candidate selection."""

import csv
import json
from collections import defaultdict

import numpy as np
from route3_bokeh_pairs import (
    PAIR_COLUMNS,
    ROOT,
    ZONES,
    add,
    aggregate,
    flatten,
    initial,
    pair_line,
    paired,
    read,
    save,
)
from route3_ff_optical_cache import OUT, SPLIT

RECORD = ROOT / "03_实验记录/records/route3-ff-optical-2026-12-16.json"
EVALUATIONS = [
    ("evaluation", "v3", "base", ["layers", "plate", "direct", "gate", "oracle"]),
    ("evaluation", "focus", "focus", ["layers", "direct"]),
    ("evaluation", "paired", "paired", ["layers", "direct"]),
    ("center-eval", "v3", "base", ["local", "global", "pin", "pin_oracle"]),
    ("visibility-eval", "v3", "base", ["center", "common", "learned_center", "learned_common"]),
    ("sharp-eval", "v3", "base", ["sharp", "conditional", "confident"]),
]
DISPLAY = {
    "base-layers": "v3",
    "base-plate": "原图填透射",
    "base-gate": "直接成片损失",
    "base-direct": "透射混合系数",
    "base-oracle": "透射二选一上限",
    "base-local": "局部中心混合",
    "base-global": "全局中心混合",
    "base-center": "仅中心清晰度",
    "base-common": "仅多视角可见性",
    "base-learned_center": "学习混合 × 中心清晰度",
    "base-learned_common": "学习混合 × 共同可见性",
    "base-sharp": "焦内概率",
    "base-conditional": "条件混合",
    "base-confident": "条件混合高置信",
    "focus-layers": "跨焦点修正",
    "paired-layers": "跨焦点 + 帧间修正",
    "focus-direct": "跨焦点修正与透射混合",
    "paired-direct": "帧间修正与透射混合",
    "base-pin": "原始清晰输入",
    "base-pin_oracle": "清晰二选一上限",
}


def collect():
    table = initial()
    audit = {}
    temporal = {}
    coc = defaultdict(list)
    for dataset, geometry, prefix, names in EVALUATIONS:
        root = OUT / dataset / geometry
        paths = list(root.glob("*/*/report.json"))
        assert len(paths) == 45
        rows = [read(p) for p in paths]
        audit[dataset + "/" + geometry] = {
            "frames": len(rows),
            "max_db": max(r["max_archive_db"] or 0.0 for r in rows) if geometry == "v3" else None,
            "min_visible": min(r["zero"]["visible"] for r in rows),
            "min_full": min(r["zero"]["complete"] for r in rows),
        }
        for path, r in zip(paths, rows, strict=True):
            for v in r["scores"]:
                if v["variant"] in names:
                    arm = prefix + "-" + v["variant"]
                    add(table, arm, r["name"].split("-")[1], v)
                    if v["variant"] == "layers" and v["stop"] == 1.4:
                        d = read(path.parent / (v["key"] + ".json"))
                        zone = ZONES[v["plane"]]
                        coc[geometry + "/" + zone].append(d["coc"][zone]["abs50_90"])
        folder = "sequences" if dataset == "evaluation" else dataset.replace("-eval", "-sequences")
        clip = read(OUT / folder / geometry / "summary.json")
        for name in names:
            key = prefix + "-" + name
            if "P-" + name not in clip["all"]:
                continue
            temporal[key] = {
                group: {mode: values[mode + "-" + name] for mode in ("P", "fixed", "tracking")}
                for group, values in clip.items()
            }
    baseline = "base-layers"
    pairs = [(m, baseline) for m in DISPLAY] + [
        ("paired-layers", "focus-layers"),
        ("base-layers", "E1"),
        ("base-confident", "E1"),
        ("base-learned_center", "E1"),
    ]
    for m, _ in pairs:
        for stop in (1.4, 2.0):
            assert table[m, stop, "full_image"].keys() == table["E1", stop, "full_image"].keys()
    comparisons = aggregate(table, pairs)
    excluded = {m: paired(table, m, baseline, 1.4, ZONES[1], ("002", "004", "005")) for m in DISPLAY}
    return comparisons, temporal, audit, {k: np.median(v, axis=0).tolist() for k, v in coc.items()}, excluded


def training():
    metrics = {}
    for label in ("gate", "direct", "focus", "paired", "center", "sharp"):
        last = read(OUT / label / "history.json")[-1]
        item = last.copy()
        if label in ("focus", "paired"):
            item["initial"] = read(OUT / label / "history.json")[0]["holdout"]
        metrics[label] = item
    return metrics


def table(rows):
    return [*PAIR_COLUMNS, *[pair_line(k, r) for k, r in rows], ""]


def real_check():
    import cv2

    values = {}
    for code in ["swan", "dog"]:
        videos = [cv2.VideoCapture(str(OUT / (m + "-" + code) / "bokeh.mp4")) for m in ("lock", "extend")]
        masks = np.load(OUT / ("lock-" + code) / "track.npz")["masks"]
        numbers = []
        for mask in masks:
            d = cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 5)
            region = (d >= 2) & (d <= 10)
            if code == "swan":
                neck = np.zeros_like(region)
                neck[165:390, 565:795] = True
                region &= neck
            row = []
            for video in videos:
                ok, im = video.read()
                assert ok
                frame = im.astype("f")
                row.append(float(np.abs(frame - cv2.blur(frame, (3, 3)))[region].mean()))
            numbers.append(row)
        for video in videos:
            video.release()
        tracks = [read(OUT / (k + "-" + code) / "render.json") for k in ("natural", "extend")]
        assert [r["focus"] for r in tracks[0]["frames"]] == [r["focus"] for r in tracks[1]["frames"]]
        values[code] = {
            "frames": len(numbers),
            "border_residual": np.mean(numbers, axis=0).tolist(),
            "improved": sum(a > b for a, b in numbers),
        }
    return values


def main():
    stats, temporal, audit, coc, less = collect()
    models = training()
    real = real_check()
    seams = read(OUT / "seam/summary.json")
    seam_pairs = read(OUT / "seam/by-cut.json")
    check = read(OUT / "checks.json")
    with (OUT / "scenes.csv").open("x", encoding="utf-8-sig") as file:
        w = csv.writer(file)
        w.writerow(["comparison", "region", "scene", "pixels", "psnr", "reference", "delta", "saved_sse"])
        for k, groups in stats.items():
            for area, v in groups.items():
                for scene, r in v["by_scene"].items():
                    w.writerow(
                        [k, area, scene, r["pixels"], r["psnr"], r["baseline"], r["delta"], r["saved_sse"]]
                    )
    body = [
        "# 怎么读",
        "",
        "v3 是上轮前馈原型。每次只对照同一批光圈、主体和像素，焦点取对应预测深度中位数。近焦看清晰主体，远焦看有机会看到背景的遮挡区域。合并 PSNR 先相加显示色 RGB 平方误差，再除以三倍总像素数。胜负平按场景配对，差不超过百万分之一 dB 记平。",
        "",
        "## 结论",
        "",
        "保留 v3 为默认。直接监督后层混合系数可以挽回近焦，但损失远焦。直接引入原始清晰观测时这种代价更大。预估清晰范围并限制低置信区域后，远焦几乎不退，实际改动很少。跨焦点训练降低了内部留出集的误差，却没有稳定改善开发集成片。加入同表面时序项能改善单独几何修正，仍未超过 v3 的综合表现。",
        "",
        "同一画面的跨窗预测在逆深度域加权，降低了三场切换处的远焦闪烁。dev005 全图切换误差反而上升，且每个接缝需增加一次窗口推理，保留为开关。实拍跟焦和主体清晰度的取舍单独看视频。",
        "",
        "## 实拍复核",
        "",
        "review.html 可离线逐帧切换。tracking.mp4 同屏对照两段 720p 画面，subject.png 为相同局部放大。A 与 B 共用 v3、单点跟踪、相同焦点和外侧背景修补。A 修正明显深度离群点，保留主体内部深度起伏。B 另将主体对中位距离的弥散半径限制在 0.5 px（按 50 mm、f/1.4）。A 更容易虚化天鹅的眼睛与喙，B 能保住这些细节，但主动压缩了主体深度。B 无法恢复相机已经拍糊的毛发。",
        "",
        "颈外暗点在同帧从 32 提到 128 采样后仍可见。外侧背景修补只接受局部多数更远的观测，更新近侧误估深度并向轮廓内延伸后层颜色，属于空间估计。按 8 位编码视频统计轮廓外 2 至 10 px 的局部高频残差，黑天鹅在 x=565 至 794、y=165 至 389 的颈部区域由 1.59 降至 0.98，22 帧均下降。跑犬全轮廓约为 1.27，变化不明显。更平滑不代表真实度更高。",
        "",
        "## 数据和方法",
        "",
        "依赖 eb09507、原 v3 预测头、冻结 A 与撕裂头。视频按场景分割，沿用原 265 场训练、30 场内部验证，不用独立测试集。训练监督为 Cycles 原始颜色、真实深度和真实相机，正式前向只使用输入图像和预测量。开发集保持 15 场 45 帧、两档光圈、64 个孔径样本和传感器内参，跳过 dev010 近焦。公共 P 主体由评分脚本提供。各臂合计 174 个正式案例。",
        "",
        "基于同一 v3 几何，透射组混合两种后层填充结果。中心组在完整线性光积分和原始清晰输入之间混合，属于渲染后修正。两个真值上限逐像素选择误差较小的完整 RGB 端点，只针对该二选一问题。训练和评估都不向混合头提供近远焦标签。训练用 16 个样本，留出验证 64 个。",
        "",
        "强度由中心焦内程度控制时，1 px 以外不补清晰像素。共同可见性在每个子高斯的 RGB 以外附加焦内权重，按相同遮挡顺序积累，再取全光圈各视角中最小值。条件混合用真实焦内标签和线性颜色最小二乘混合系数的乘积监督，高置信版本只取预测概率超过一半的部分并线性映射到 0–1。",
        "",
        "几何修正增加 127,275 个参数。在 f026、f030、f035 的自估窗口训练，保持颜色和连接不变。对焦主体的稳健逆深度估计替代不可平滑求导的中位数，监督两档焦平面的带符号离焦。两组采用相同的 1,500 步和样本顺序，时序组额外监督物体编号一致且投影深度误差在 1% 内的对应点。训练用最近有效传感器像素，成片评测沿用归档的插值权重。",
        "",
    ]
    for stop in [1.4, 2]:
        for zone in ZONES:
            body.extend([f"### f/{stop:g} · {zone}，相对 v3", ""])
            body.extend(
                table(
                    [(title, stats[k + " vs base-layers"][f"{stop:g}/{zone}"]) for k, title in DISPLAY.items()]
                )
            )
    body.extend(
        [
            "## 连续帧",
            "",
            "dev004、005、010 各 11 帧。相邻帧在同表面对应位置相对 Cycles 的误差变化，取 RGB 通道绝对均值，p95 越小越好。固定焦和真值跟焦是诊断。与上轮相同的输入和帧序已核对 v3。",
            "",
            "| 方法 | 远焦 P dB | P 帧间 p95 | P 杆边 p95 | 固定焦 dB | 固定焦 p95 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key, values in temporal.items():
        p = values["all"]["P"]
        fixed = values["all"]["fixed"]
        body.append(
            f"| {DISPLAY[key]} | {p['far_db']:.2f} | {p['far']['p95']:.5f} | {p['rod_edge']['p95']:.5f} | {fixed['far_db']:.2f} | {fixed['far']['p95']:.5f} |"
        )
    body.extend(
        [
            "",
            "## 分窗交界",
            "",
            "另用 f020–041 形成两段 11 帧输入，观察 f025–035。直切位于 f030 和 f031 之间，额外窗口覆盖 f025–035。同一时刻的前后逆深度、颜色、归属概率和内参按余弦平方权重过渡，撕裂场取权重较高的预测。与单窗评测分开报告。",
            "",
            "| 条件 | 远焦 dB | 远焦全部 p95 | 跨缝远焦 p95 | 其余远焦 p95 | 跨缝全图 p95 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for group, items in seams.items():
        code = group.split("-")[1] if group != "all" else group
        for key in ["P-hard", "P-bridge"]:
            r = items[key]
            q = [seam_pairs[f"{code}/{key}/{s}"]["p95"] for s in ("far/cut", "far/other", "full/cut")]
            body.append(
                f"| {code} {key} | {r['far_db']:.2f} | {r['far']['p95']:.5f} | "
                + " | ".join(f"{v:.5f}" for v in q)
                + " |"
            )
    body.extend(
        [
            "",
            "## 检查和限制",
            "",
            "初版中心混合在关闭光圈时仍允许加入原图，且断言包含纯输入对照。已修正并复跑。每个正式方法逐帧验证可见层至少 50 dB、完整结果至少 60 dB，新增分支与闭光圈基线逐像素一致。对一帧扫描从零到 f/1.4 的 7 个孔径。",
            "",
            "720p 使用原始视频颜色与 512 长边预测，按去补边后的相机内参重建高斯。真实素材无虚化真值，分辨率提高不表示深度更准。SAM 跟踪依赖首帧一个提示点，主体保护主动收窄其深度，可能降低立体感。只在两段 DAVIS 各 22 帧检查，不外推到所有动态画面。",
            "",
            "## 复现与索引",
            "",
            "从独立工作区运行以下命令。保留旧目录，新的渲染使用新输出路径。重叠窗口在重新估计时启用，缓存换焦保留原有窗口。",
            "",
            "```bash",
            "export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda-12.8",
            'export PATH="$CUDA_HOME/bin:$PATH" PYTHONPATH="$PWD:$PWD/scripts"',
            "py=../envs/route3/bin/python",
            '"$py" scripts/route3_ff_video.py input.mp4 outputs/new-film --focus .40 .66 --f-number 1.4 --bridge --keep-layers --render-long-side 1280',
            '"$py" scripts/route3_ff_video.py input.mp4 outputs/new-film-refocus --reuse outputs/new-film --focus .70 .20 --f-number 2 --render-long-side 1280',
            "```",
            "",
            "网络依赖沿用前馈首轮环境和检查点。--track-sam 指定 SAM 2.1 Hiera Large 权重，--subject-coc 0.5 为主体保护，--track-file 可复用同一段视频的 track.npz，--extend-background 开启轮廓修补。720p 换焦时需要原视频，逐帧检查与缓存一致。示范使用原先 11 帧窗口，没有同时开启跨窗功能。--surface、--rear-gate 与 --center-blend 是独立实验。搭配 sharp/conditional.pt 和 --center-policy confident 可复查保守混合。",
            "",
            "scenes.csv 为逐场配对，scores.json 有所有汇总与分区。光学缓存、几何对照和后处理头分别由 route3_ff_optical_cache.py、route3_ff_pair_cache.py、route3_ff_surface_train.py、route3_ff_gate_train.py 与 route3_ff_center_train.py 生成。数据和模型产物留在本地。",
        ]
    )
    save(
        OUT / "scores.json",
        {
            "real": real,
            "aggregate": stats,
            "temporal": temporal,
            "checks": audit,
            "excluded": less,
            "defocus": coc,
            "training": models,
        },
    )
    (OUT / "汇总.md").write_text("\n".join(body) + "\n")
    config = {
        "baseline": "eb09507",
        "geometry": "v3",
        "train": len(SPLIT["train"]),
        "internal_validation": len(SPLIT["validation"]),
        "cases_train": read(OUT / "gate/config.json")["training_cases"],
        "cases_validation": read(OUT / "gate/config.json")["validation_cases"],
        "development_scenes": 15,
        "frames": 45,
        "skip": "dev010 near",
        "K": [16, 64],
        "stops": [1.4, 2.0],
        "active_frames": [26, 30, 35],
        "overlap": "020-030,031-041,bridge 025-035",
        "real": "DAVIS blackswan, dog, first 22 frames, 720p K32",
    }
    small = {
        "config": config,
        "real": real,
        "aggregate": flatten(stats),
        "checks": flatten(audit),
        "coefficient_errors": flatten(coc),
        "training": flatten(models),
        "exclude_three": flatten(less),
        "temporal": {k: flatten(v["all"]) for k, v in temporal.items()},
        "scene_deltas": {
            k: flatten(stats[k + " vs base-layers"]["1.4/far_recoverable"]["by_scene"])
            for k in ("base-direct", "base-global", "base-confident", "paired-layers")
        },
        "cut": flatten(seam_pairs),
        "hd": {k: v for k, v in check.items() if k != "scan"},
        "decisions": [
            "Keep v3 unchanged",
            "Bridge windows optional",
            "Tracked depth compression is an appearance control",
        ],
        "artifacts": [
            str(OUT.relative_to(ROOT) / p)
            for p in [
                "汇总.md",
                "scores.json",
                "scenes.csv",
                "seam",
                "checks.json",
                "review.html",
                "tracking.mp4",
            ]
        ],
    }
    size = len(json.dumps(small, ensure_ascii=False, separators=(",", ":")).encode())
    print("summary size", size)
    save(RECORD, small, small=True)


if __name__ == "__main__":
    main()
