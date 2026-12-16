"""Compact H2 summaries. All frame and source data stay in the output folder."""

import csv
from collections import defaultdict
from statistics import median

from route3_bokeh_pairs import (
    H2,
    PAIR_COLUMNS,
    ROOT,
    STOPS,
    ZONES,
    add,
    aggregate,
    flatten,
    pair_line,
    read,
    save,
)

RECORD = ROOT / "03_实验记录/records/route3-v2data-h2-layered-2026-12-16.json"


def summary():
    table = defaultdict(dict)
    zero = []
    cross = []
    pairs = set()
    for path in sorted((H2 / "scores").glob("*/*/*/*/report.json")):
        row = read(path)
        code = row["name"].split("-")[1]
        arm = row["arm"]
        variant = row["variant"]
        zero.extend(row["zeros"].values())
        if variant == "GT" and row["max_archive_db"] is not None:
            cross.append(row["max_archive_db"])
        for r in row["scores"]:
            method = arm + "/" + r["mode"] + "/" + variant
            add(table, method, code, r)
            pairs.add((method, arm + "/" + r["mode"] + "/A"))
    assert len(cross) == 3 and max(cross) <= 0.001
    for m, base in pairs:
        expected = 6 if m.endswith(("/L0-ID", "/L0-BGlvl")) or "/A-focus/" in m else 87
        assert len(table[m, 1.4, "full_image"]) == expected, m
        if not m.endswith(("-b2", "-b5")):
            assert len(table[m, 2.0, "full_image"]) == expected
    assert sum("-b" in m and "/P/" in m for m, _ in pairs) == 8
    status = {
        "n": len(zero),
        "min_visible": min(v["visible"] for v in zero),
        "min_full": min(v["full"] for v in zero),
        "fail_visible": sum(v["visible"] < 50 for v in zero),
        "fail_full": sum(v["full"] < 60 for v in zero),
        "max_archive_difference": max(cross),
    }
    return aggregate(table, sorted(pairs)), status


def joint():
    table = defaultdict(dict)
    pairs = set()
    records = list((H2 / "joint").glob("*/*/*/*/report.json"))
    assert len(records) == 84
    for path in records:
        row = read(path)
        assert row["zero_max_delta"] == 0.0 and row["max_archive_db"] <= 0.001
        group = row["arm"] + "/" + row["variant"] + "/"
        for method, scores in row["scores"].items():
            add(
                table,
                group + method,
                row["name"].split("-")[1],
                {"stop": row["stop"], "key": row["key"], "scores": scores},
            )
            pairs.add((group + method, group + "H2-F2"))
        pairs.add((group + "H2", row["arm"] + "/A/H2-F2"))
    return aggregate(table, sorted(pairs))


def diagnostic():
    rows = [read(path) for path in (H2 / "diagnostic").glob("*/*.json")]
    assert len(rows) == 45
    instances = [o for r in rows for o in r["objects"]]
    small = [o for o in instances if o["median_diameter_px"] <= 4]
    sam = {"objects": len(instances), "thin": len(small)}
    for k in ("raw", "clean", "E0", "E1"):
        sam[k] = {
            "median_iou": median(o[k]["iou"] for o in instances),
            "median_boundary_f": median(o[k]["f2px"] for o in instances),
            "zero": sum(o[k]["iou"] == 0 for o in instances),
            "thin_hits": sum(o[k]["iou"] >= 0.5 for o in small),
        }
    depth = {}
    for arm in ["E0", "E1"]:
        sam[arm]["identity_screen"] = {
            k: sum(r[arm]["selection"][k] for r in rows) for k in rows[0][arm]["selection"]
        }
        for method in (
            "A",
            "GT",
            "GTband2",
            "L0-GT",
            "L0-SAM",
            "L0-GTlvl",
            "L0-SAM-b2",
            "L0-SAM-b5",
            "L0-GT-b2",
            "L0-GT-b5",
        ):
            vals = [v[arm]["depth"][method] for v in rows if method in v[arm]["depth"]]
            if not vals:
                continue
            for scale in vals[0]:
                rec = {}
                for area in ("rod", "gap", "boundary", "normal", "rim_rmse"):
                    observations = [v[scale][area] for v in vals if v[scale][area] is not None]
                    rec[area] = median(observations) if observations else None
                depth[arm + "/" + method + "/" + scale] = rec
    profile = defaultdict(list)
    with (H2 / "grid-profile.csv").open(encoding="utf-8-sig") as source:
        for r in csv.DictReader(source):
            if r["width10_90_px"]:
                profile[r["case"] + "/" + r["setting"]].append(
                    [float(r[k]) for k in ("width10_90_px", "peak", "integral")]
                )
    return sam, depth, {k: list(map(median, zip(*v))) for k, v in profile.items()}


def report():
    stats, zero = summary()
    bg = joint()
    sam, depth, signal = diagnostic()
    config = {
        "base": "22e6bc3",
        "frozen": ["A EMA 1b 30k", "18k d_full", "F2 v2", "K64"],
        "stops": list(STOPS),
        "frames": [1, 30, 60],
        "dev": 15,
        "skip": "dev010 near only",
        "boundary_width": 3,
        "sensitivity": [2, 5],
        "min_area": 30,
        "foreground_ratio": 1.03,
        "ring": 6,
        "back_tolerance": 0.05,
        "sam": read(H2 / "sam/config.json"),
        "joint": ["002", "004", "005"],
        "gate": "H1g times smoothstep(CoC/1px)",
    }
    lines = [
        "# 怎么读",
        "",
        "本轮先看可见面，再看背景检索。表内为显示 RGB 的合并 PSNR，单位 dB，越高越好。每组先加总平方误差，再除以 3 倍评分像素数。胜负平按场景配对，差的绝对值不超过 0.000001 dB 记平。去掉单场时按绝对 SSE 变化选场。",
        "",
        "## 条件",
        "",
        "15 个开发场景 45 帧，dev010 跳过近焦。E0 给定相机，E1 的 DA3 自估相机，下游保留传感器内参。A、18k 撕裂头、F2 v2 和 K64 冻结。P 在公共主体上取本组轴向深度中位数，fixed 使用 Cycles 的实际对焦距离。E1 另在三难例用原 A 的焦点复查。F2 有原尺度回退，结果不能作为从 RGB 直接前馈的成绩。",
        "",
        "GT 只换中心深度。GTband2 与 GTbandR 在物体编号或深度不连续处两侧换真值，宽度分别为 2 px 和当次最大弥散半径。L0-GT 用编号分块，L0-ID 强制放行主物体，GTlvl 和 BGlvl 分别按编号平移被选前景或剩余背景的逆深度中位数。所有用到标注的组只作诊断。L0-SAM 只用 RGB 自动掩码，细小掩码优先，未覆盖像素不分配。",
        "",
        "8 连通块至少 30 px，近侧逆深度中位数超过原始 6 px 环带的 1.03 倍才入选。按原 A 独立判断，近物体后写，任何后层不得覆盖已选前景。像素中心按欧氏距离计。3 px 内带用四邻域调和填充，域外零通量，未连到锚点的前景保留原值，后层标为无效。细物体用近半数样本拟合逆深度平面，Huber 阈值取 1.345 倍稳健标准差，迭代 10 次，秩不足回退。2 和 5 px 只作敏感性检查。",
        "",
    ]

    def table(group, labels):
        lines.extend(["### " + group, "", *PAIR_COLUMNS])
        for label, row in labels:
            lines.append(pair_line(label, row))
        lines.append("")

    for stop in STOPS:
        for area in ZONES:
            table(
                f"P 对焦 f/{stop:g} · {area}，相对各组 A",
                [
                    (k.split(" vs ")[0], v[f"{stop:g}/{area}"])
                    for k, v in stats.items()
                    if "/P/" in k and f"{stop:g}/{area}" in v and "-b" not in k
                ],
            )
    for area in ZONES[:2]:
        table(
            "固定 Cycles 焦点 f/1.4 · " + area,
            [
                (k.split(" vs ")[0], v["1.4/" + area])
                for k, v in stats.items()
                if "/fixed/" in k and "-b" not in k
            ],
        )
        table(
            "带宽敏感性 f/1.4 · " + area,
            [(k.split(" vs ")[0], v["1.4/" + area]) for k, v in stats.items() if "/P/" in k and "-b" in k],
        )
    lines.extend(
        [
            "## 掩码与深度",
            "",
            f"共 {sam['objects']} 个可见主体与帧的组合，原始最佳 IoU 中位 {sam['raw']['median_iou']:.3f}，有 {sam['raw']['zero']} 个与任何候选均无交集。中位内部距离的两倍不超过 4 px 的 {sam['thin']} 例中，IoU 达到 0.5 的有 {sam['raw']['thin_hits']} 例。前景筛选、分支、截断和完整覆盖统计见 diagnostic 与 layers。",
            "",
            "下表取逐帧区域绝对逆深度误差中位数的中位数，物体边缘另用 5×5 带的逐帧 RMSE 中位数。E1 的 clip 列共用尺度收尾轮每段视频的标尺，frame 为逐帧对齐，raw 为原始单位。对齐后单位为 m⁻¹，均不改渲染。",
            "",
            "| 条件 | 杆 | 缝 | 边界 | 普通区 | 边界 RMSE |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for k, v in depth.items():
        lines.append(
            "| " + k + " | " + " | ".join(f"{x:.5f}" if x is not None else "无" for x in v.values()) + " |"
        )
    lines.extend(
        [
            "",
            "## 三场背景交叉",
            "",
            "dev002、004、005 的 f030 共 84 组。除 A 外，每组在目标和 12 个来源帧同步改变深度。GT 同时替换来源端。A 的来源、颜色和投影与旧 A3 核对。修正后按 1.03 倍目标深度筛选，重新选层。D2 只在选中的前景内从逐来源 z 缓冲后的候选筛去与后层差异超过 5% 的点，再融合。无后层或无候选时回到 F2。shuffle 在融合后置换颜色。冻结 A3 仅作归因。S2 只在 E0 f/1.4 用已有真值缓存。",
            "",
            "所有新增背景沿用 H1g 的零偏移门控并乘前表面弥散半径的平滑门控，no-d 单独移除此项。背景权重按透射率、门控和候选不透明度之积统计。纯度为重投影落点误差不超过 2 px 且真值深度落在目标面后方 3% 的成员比例，真值仅用于审计。成员数量、同表面比例、重投影、按贡献加权的纯度、各组阈值和实际覆盖见 joint。",
            "",
        ]
    )
    for area in ZONES[:2]:
        table("三场 f/1.4 · " + area, [(k, v["1.4/" + area]) for k, v in bg.items() if "H2-F2 vs" not in k])
    lines += [
        "## 判读与复核",
        "",
        f"真值中心深度与 a73aeaa 的三场 P 和固定焦点最大分差 {zero['max_archive_difference']:.6f} dB。零光圈可见层最低 {zero['min_visible']:.2f}，完整合成最低 {zero['min_full']:.2f} dB。84 组背景分支的中心光线均精确回退。",
        "",
        "E0 在正确掩码下能从边界修正和真实背景中获益，E1 的自动分割没有给出稳定改善。细杆在最初的自动掩码里已经缺失，物体级深度和前景判定也会阻止修正。L0 与 A3 均不替换主线。",
        "",
        "dev004 剖面在竖线中心两侧各取 9 列，扣除两侧第 10 列的 R−G 基准，统计正信号的 10% 到 90% 累积宽度、峰值和积分。几何组对齐 Cycles，S2 和 F2 使用同一真值前景及其 P。列宽明细见 grid-profile.csv。",
        "",
        "## 索引",
        "",
        "panels 内为全场景成片、共同裁剪与误差图。pairs.json 含全部场景配对，scores 内保留每帧的零光圈和分区数据。阶段日志含用时，多实验并行，不能用作速度比较。未使用独立测试集。",
    ]
    save(H2 / "pairs.json", {"geometry": stats, "background": bg})
    (H2 / "汇总.md").write_text("\n".join(lines) + "\n")
    small = {
        "config": config,
        "geometry": flatten(stats),
        "background": flatten(bg),
        "zero": zero,
        "mask": flatten(sam),
        "inverse_depth": flatten(depth),
        "grid": flatten(signal),
        "decisions": ["L0-SAM and A3 not adopted", "GT-only improvements are diagnostic"],
        "artifacts": [
            str(H2.relative_to(ROOT)) + "/" + k
            for k in ("汇总.md", "panels", "grid-profile.csv", "pairs.json", "layers", "joint", "diagnostic")
        ],
    }
    save(RECORD, small, small=True)
    print(RECORD.name, RECORD.stat().st_size)


if __name__ == "__main__":
    report()
