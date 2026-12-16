"""Pool the fixed 15 development scenes, and separately the three temporal clips."""

import csv

from route3_bokeh_pairs import (
    FF,
    PAIR_COLUMNS,
    ROOT,
    STOPS,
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

RECORD = ROOT / "03_实验记录/records/route3-feedforward-2026-12-16.json"
FOLDERS = {
    "v1": "evaluation",
    "v2": "evaluation-v2",
    "v3": "evaluation-v3",
    "v4": "evaluation-v4",
    "g3": "gate-v3",
    "F2": "f2-v3",
    "r3": "relative-v3",
    "r4": "relative-v4",
}
NAMES = ["v1", "v2", "v3", "v4"]
ARMS = [
    "E0",
    "E1",
    "v1",
    "v2",
    "v3",
    "v4",
    "v3-plate",
    "v3-gated",
    "v3-F2",
    "v4-plate",
    "v4-gated",
    "v3-relative",
    "v4-relative",
]


def collect():
    table = initial()
    zeros = {}
    for version, folder in FOLDERS.items():
        rows = [read(p) for p in (FF / folder).glob("*/*/report.json")]
        assert len(rows) == 45, (version, len(rows))
        for row in rows:
            name = row["name"].split("-")[1]
            for case in row["scores"]:
                prefix = version if version in NAMES else ("v4" if version == "r4" else "v3")
                trial = prefix if case["variant"] == "layers" else prefix + "-" + case["variant"]
                add(table, trial, name, case)
        zeros[version] = {
            k: {
                "min_db": min(row["zero"][k] for row in rows),
                "pass_count": sum(row["zero"][k] >= (50 if k == "visible" else 60) for row in rows),
            }
            for k in rows[0]["zero"]
        }
    comparisons = [(m, "E1") for m in ARMS] + [(m + "-plate", "E1") for m in ("v1", "v2")]
    comparisons += [(m, m + "-plate") for m in NAMES] + [
        ("v3", "v3-F2"),
        ("v3-gated", "v3"),
        ("v4-gated", "v4"),
        ("v3", "v1"),
        ("v4", "v3"),
        ("v3-relative", "v3"),
        ("v4-relative", "v4"),
    ]
    for m, _ in comparisons:
        for n in STOPS:
            assert table[m, n, "full_image"].keys() == table["E1", n, "full_image"].keys(), (m, n)
    stats = aggregate(table, comparisons)
    less = {m: {a: paired(table, m, "E1", 1.4, a, ("002", "004", "005")) for a in ZONES} for m in ARMS}
    return stats, zeros, less


def trials():
    data = {}
    for m in NAMES:
        folder = FF / ("layers-" + m)
        row = read(folder / "metrics.json")[-1]
        cfg = read(folder / "config.json")
        assert row["step"] == cfg["steps"]
        data[m] = {"config": cfg, "final": row, "weights": f"layers-{m}/step-{row['step']}.pt"}
    return data


def make_report():
    stats, zero, less = collect()
    training = trials()
    clips = {
        "v1": read(FF / "sequences/summary.json"),
        "v3": read(FF / "sequences-v3/summary.json"),
        "v4": read(FF / "sequences-v4/summary.json"),
    }
    for version in ("v3", "v4"):
        scores = read(FF / ("sequences-relative-" + version) / "summary.json")
        for scene, rows in scores.items():
            clips[version][scene].update({k: v for k, v in rows.items() if k.endswith("-relative")})
    with (FF / "paired-scenes.csv").open("x", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "comparison",
                "stop/region",
                "scene",
                "method_db",
                "baseline_db",
                "delta_db",
                "pixels",
                "sse_saved",
            ]
        )
        for q, groups in stats.items():
            for group, r in groups.items():
                for name, v in r["by_scene"].items():
                    writer.writerow(
                        [
                            q,
                            group,
                            "dev" + name,
                            v["psnr"],
                            v["baseline"],
                            v["delta"],
                            v["pixels"],
                            v["saved_sse"],
                        ]
                    )
    config = {
        "base": "22e6bc3",
        "seed": 20261216,
        "training": "B registered training subset, f030, every tenth scene reserved for internal validation",
        "evaluation": "15 development scenes, 45 frames, 174 P cases per full variant, dev010 near skipped",
        "inference": "DA3NESTED-GIANT-LARGE-1.1 estimated, frozen A and d_full, RGB-D foreground and predicted rear Gaussian layer",
        "optics": "50 mm, K64, 5x5 visible and 1 rear Gaussian per pixel, no scene-specific fit",
        "metric": "total sRGB SSE divided by total RGB sample count; paired by scene; tie tolerance 1e-6 dB",
        "demo": "DAVIS blackswan, first 22 frames, K32, estimated intrinsics. v3 at two fixed sensor coordinates, v1 with SAM2.1 point (0.40,0.66) and 0.5 px subject control",
    }

    def outcome(m):
        near, far = [stats[m + " vs E1"]["1.4/" + a] for a in ZONES[:2]]
        return f"{m} 的近焦与远焦合并为 {near['psnr']:.2f}、{far['psnr']:.2f} dB，逐场配对中位为 {near['median']:+.2f}、{far['median']:+.2f} dB。远焦 {far['win']} 胜 {far['loss']} 负，去掉 dev002、004、005 后合并差 {less[m][ZONES[1]]['delta']:+.2f} dB。"

    lines = [
        "# 怎么读",
        "",
        "每列都使用同一组评分像素。近焦看主体应当清楚的区域，远焦看可从邻帧观察到的背景。边界和全图合并近远焦。PSNR 以显示 RGB 的总平方误差除以三倍总像素数计算，单位 dB，越高越好。两组对齐到同一场景、帧、焦点主体和光圈后再比较。",
        "",
        "## 结论",
        "",
        "在开发集 f/1.4 的统一主体 P 对焦下，相对 E1，" + outcome("v3"),
        "",
        outcome("v4"),
        "",
        "原型默认 v3。v4 的远焦逐场结果有所改善，但近焦代价与连续帧误差增加。两者均不替换项目登记主线。自动训练版本与 SAM 跟踪示范分开解读。所有方法都在开发过程中查看过开发样本，不能由此推断独立测试结果。",
        "",
        "在同一 v3 前景下，预测后层比原图填透射的远焦合并高 7.32 dB，近焦低 1.30 dB。与同一前景接回 F2 相比，远焦低 0.04 dB，近焦低 0.38 dB。当前后层是从观测证据预测的颜色，不能解释为经验证的真实跨帧背景。",
        "",
        "relative 在 v3 上提升近焦 1.29 dB，却让远焦下降 0.74 dB。逐场远焦 14 场下降。三段连续视频合并的远焦误差 p95 由 0.0401 升至 0.0441。该开关默认关闭。",
        "",
        "肉眼检查显示 dev002 摆件底座的模糊过强有所改善。dev004 网格仍偏锐，dev005 的杆没有消失，dev011 和 dev014 的前景保留了过多清晰纹理。下一步应优先约束前后层在多个焦点下的离焦差，并针对同表面对应监督。换焦后的一次改善不足以证明几何正确。",
        "",
        "## 输入、模型与限制",
        "",
        "15 场开发集的 45 帧，跳过 dev010 无效近焦，每个完整方法 174 个成片案例。E0 用给定相机。原 E1 和前馈各版都由 DA3 自估位姿与深度，后续用传感器内参。原 E0 与 E1 沿用注册 F2 v2 背景。正式成片的 P 焦点通过公共主体掩码取各组预测轴向深度中位数，主体属于评价控制。真实视频另用用户点选与预测内参。",
        "",
        "新方法使用冻结 A 和 18k 撕裂头，从 RGB、深度先验、预测几何和两邻帧重投影残差生成 16 通道特征。601,273 个参数的新增网络同时预测后层逆深度、表面间隔、归属概率和后层颜色。可见面逆深度等于后层逆深度加上非负间隔乘前景概率。前层沿用输入颜色，每像素 25 个子高斯，后层每像素一个高斯。尺度、朝向和不透明度按几何规则生成。先按可见层透射率合成后层，再对光圈内 64 个位置积分。未逐帧优化，尚未训练高斯形状或跨整段的动态场。",
        "",
        "plate 沿用新前景并用原图像素补剩余透射。gated 按前表面离焦半径降低清晰处的后层贡献。v3-F2 把原 F2 放回 v3 的前景，只用于归因。其他前馈版不读取 F2。relative 是新增推理对照，将焦点相对前表面的逆深度距离截断到每个像素的层间距，再按该间距做过原点的一元最小二乘估计，经平滑步函数得到全帧共用的混合权重。它只混合两种线性光积分结果，不使用近远焦标签。",
        "",
        "相关工作中，[Flash3D](https://www.robots.ox.ac.uk/~vgg/research/flash3d/) 已研究前馈三维重建。[Kim 等的掩码分层细化](https://openaccess.thecvf.com/content/CVPR2022/papers/Kim_Layered_Depth_Refinement_With_Mask_Guidance_CVPR_2022_paper.pdf) 讨论细杆和窄缝。上述背景只说明技术关联，本表全部来自本机实验。",
        "",
        "## 训练与内部验证",
        "",
        "从注册 B 训练分区每场取 f030，按场景名排序每十场保留第一场，共 265 场训练、30 场留出。留出仅针对新增预测头，前置模型沿用现有权重。未读取独立测试集。v1 为常规训练。v2 加随机细线、证据缺失与曝光扰动。v3 独立使用颜色通道重排、增益和偏移。v4 沿用 v3 的数据处理，从头按 7,200 步学习率计划运行。只评价各版预定末步，训练计时受同卡并行任务影响。",
        "",
        "| 版本 | 步数 | 平均绝对 log 深度误差 | 边缘平均绝对 log 深度误差 | 前景 IoU | 训练秒 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m, info in training.items():
        r = info["final"]
        q = r["validation"]
        lines.append(
            f"| {m} | {r['step']} | {q['full_net']:.4f} | {q['edge_net']:.4f} | {q['iou']:.4f} | {r['seconds']:.1f} |"
        )
    lines += [
        "",
        "## 开发集",
        "",
        "后表中去掉单场指绝对 SSE 变化最大的一场。配对差绝对值不超过 0.000001 dB 计平。每组完整案例和区域的同场差值见 paired-scenes.csv。",
        "",
    ]
    for n in STOPS:
        for a in ZONES:
            lines.extend([f"### f/{n:g} · {a}，相对原始 E1", "", *PAIR_COLUMNS])
            lines.extend(pair_line(m, stats[m + " vs E1"][f"{n:g}/{a}"]) for m in ARMS)
            lines.append("")
    lines += [
        "## 归因与敏感性",
        "",
        "| f/1.4 配对 | 近焦合并差 | 近焦中位差 | 远焦合并差 | 远焦中位差 |",
        "|---|---:|---:|---:|---:|",
    ]
    for title, d in stats.items():
        if not title.endswith(" vs E1"):
            v = [d["1.4/" + k][field] for k in ZONES[:2] for field in ("delta", "median")]
            lines.append("| " + title + " | " + " | ".join(f"{q:+.3f}" for q in v) + " |")
    lines += [
        "",
        "| 去掉 dev002、004、005 后相对 E1 | 近焦合并差 | 远焦合并差 | 远焦逐场中位差 |",
        "|---|---:|---:|---:|",
    ]
    for m in NAMES:
        q = less[m]
        lines.append(
            f"| {m} | {q[ZONES[0]]['delta']:+.3f} | {q[ZONES[1]]['delta']:+.3f} | {q[ZONES[1]]['median']:+.3f} |"
        )
    lines += [
        "",
        "## 闭光圈",
        "",
        "每版逐帧检查可见层 50 dB 与完整合成 60 dB。闭光圈强制新增后层的权重归零，并用原图填剩余透射。120 dB 是计算上限。",
        "",
    ]
    for m, rows in zero.items():
        lines.append(
            "- "
            + m
            + " "
            + "，".join(f"{k} {v['pass_count']}/45，最低 {v['min_db']:.2f} dB" for k, v in rows.items())
        )
    lines += [
        "",
        "## 连续帧",
        "",
        "dev004、005、010 各 f025 至 f035。每段 11 帧 RGB 经 8 位编码后一起推理，保留传感器内参。固定焦与真值跟焦是诊断，P 用同一主体的预测深度。沿既有真值同表面对应，以两帧相对 Cycles 的显示色误差变化绝对值衡量闪烁，p95 越低越好。原归档用给定相机、不同窗口和 F2，不能把差异都归给网络。plate 与 layers 是同前景对照。后层为稠密预测，无离散来源切换。",
        "",
        "| 版本 | 对焦与后层 | 远焦 dB | 远焦 p50 | 远焦 p95 | 杆边 p95 | 匹配覆盖 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for m, rows in clips.items():
        for label, r in rows["all"].items():
            if label.endswith("archive") and m != "v1":
                continue
            lines.append(
                f"| {m} | {label} | {r['far_db']:.2f} | {r['far']['p50']:.5f} | {r['far']['p95']:.5f} | {r['rod_edge']['p95']:.5f} | {r['far']['coverage']:.1%} |"
            )
    lines += [
        "",
        "## 视频复现",
        "",
        "从独立工作区根目录运行，选择本机已分配的 GPU。首条命令使用颜色增强 v3 和预测内参，关闭跟踪时无需 SAM。保留的表示在 gaussians 中，保存的是可重新生成高斯的深度、颜色、连接和相机。输入图像按比例缩放并补边，输出最长边 512 像素，无音轨。",
        "",
        "```bash",
        "export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/usr/local/cuda-12.8",
        'export PATH="$CUDA_HOME/bin:$PATH" PYTHONPATH="$PWD:$PWD/scripts"',
        "py=../envs/route3/bin/python",
        '"$py" scripts/route3_ff_video.py input.mp4 outputs/my-first-render --keep-layers --focus .4 .66 --f-number 1.4',
        '"$py" scripts/route3_ff_video.py input.mp4 outputs/my-refocus --reuse outputs/my-first-render --focus-m 14 --f-number 2',
        "```",
        "",
        "实拍均使用 DAVIS blackswan 前 22 帧，K32，DA3 边长 392，窗口 11。默认示范 v3 分别用归一化坐标 (0.4, 0.66) 与 (0.4, 0.1)，无分割。身体比较清楚，头和喙会发软。两个窗口之间未做位姿拼接，自动距离会有波动。跟踪示范使用 v1，另用首帧一点提示 SAM 2.1，主体内部用稳健逆深度筛除离群值，主体深度范围控制为固定 50 mm、f/1.4 下相对中值不超过 0.5 px。这是主动压缩主体深度的效果控制，不能当作真实深度提高的证明。素材没有真值虚化。",
        "",
        "## 复现条件",
        "",
        "主环境为 envs/route3，DA3 用独立的 envs/infinisplat-v2。推理依赖 DA3NESTED-GIANT-LARGE-1.1、dinov2-depthsplat-r13 与 OVG-Net 的 ViT-S/14 权重、A 的 step-030000.pt、撕裂头 step-018000.pt 和本轮预测头。更换权重可用 --weights，缩小光圈可用 --f-number 4，固定焦点可用 --focus-m。要生成视频示范中的跟踪掩码，需安装 SAM 2.1 并以 --track-sam 指定 hiera-large 权重，--subject-coc 0.5 控制主体深度范围。--gate 与 --relative-focus 分别为离焦门控和相对焦点启发式，两者在默认命令中关闭。",
        "",
        "运行 route3_ff_data.py 建立训练特征。route3_ff_train.py 使用默认参数生成 v1，--augment --name layers-v2 生成 v2，--recolor --name layers-v3 生成 v3，--recolor --steps 7200 --name layers-v4 生成 v4。route3_ff_evaluate.py 用 --model 和 --output 指定开发集版本，--replay 配合 --gate、--f2 或 --relative 复用预测。route3_ff_temporal.py prepare 导出三段 RGB，用视频入口 --prior-only 处理每段，再按版本运行 evaluate。正式目录保留，复跑应使用新输出目录。",
        "",
        "## 证据索引",
        "",
        "panels/automatic.mp4 为默认版，panels/refocus.mp4 为实拍跟踪近远焦，panels/subject.png 为头部复核，panels/hard.png 保留退化案例，panels/temporal.mp4 是门控慢放对照，panels/networks.mp4 对比不同训练。各训练目录保留模型和指标，evaluation、evaluation-v2、evaluation-v3、evaluation-v4、gate-v3、f2-v3 保留全部逐帧结果。sequences、sequences-v3 与 sequences-v4 保存连续帧数据。",
        "",
    ]
    save(FF / "pairs.json", {"pairs": stats, "excluded_three": less})
    (FF / "汇总.md").write_text("\n".join(lines))
    save(
        RECORD,
        {
            "config": config,
            "train": training,
            "zero": zero,
            "aggregate": flatten(stats),
            "exclude_three": flatten(less),
            "temporal": flatten(clips),
            "scene_deltas_f14": {
                m: {a: flatten(stats[m + " vs E1"]["1.4/" + a]["by_scene"]) for a in ZONES[:2]} for m in NAMES
            },
            "decisions": [
                "v3 as prototype default, registered A unchanged",
                "v4 increases near-focus and temporal errors",
                "relative focus mixing improves near focus but hurts far focus; opt-in only",
                "no independent test scenes",
            ],
            "artifacts": [
                str(FF.relative_to(ROOT)) + "/" + n
                for n in (
                    "汇总.md",
                    "panels",
                    "paired-scenes.csv",
                    "pairs.json",
                    "sequences",
                    "sequences-v3",
                    "sequences-v4",
                )
            ],
        },
        small=True,
    )
    print(RECORD.name, RECORD.stat().st_size)


if __name__ == "__main__":
    make_report()
