"""Matched clip-level numbers for a self-contained browser plot. No recomputation of references."""

import json
from pathlib import Path

import numpy as np

from .inputs import DEST
from .stats import db, read, video_rows, with_extra_flow


def numbers(row):
    d = dict(row["mean"])
    if "boundary" in row["sse"]:
        d["边界 PSNR"] = db(*row["sse"]["boundary"])
    return d


def chart(label, entries, defaults, txt, first="PSNR"):
    ids = sorted(next(iter(entries.values())))
    if not all(sorted(v) == ids for v in entries.values()):
        raise ValueError(label)
    rows = {}
    for name, values in entries.items():
        keys = set.intersection(*(set(m) for m in values.values()))
        rows[name] = {}
        for k in sorted(keys):
            vals = [values[i][k] for i in ids]
            if all(v is not None and np.isfinite(v) for v in vals):
                rows[name][k] = [round(float(t), 9) for t in vals]
    if not all(v in rows and first in rows[v] for v in defaults):
        raise ValueError(defaults)
    return {"label": label, "arms": rows, "ids": ids, "defaults": defaults, "note": txt, "first": first}


def videos(task):
    spread = read(DEST / "subject-spread" / (task + ".json"))
    if task == "pull":
        source = video_rows(["more", "large", "semantic", "large-ATB", "stitched"])
        use = {
            "运动 Query · VDA": "mv",
            "ATB · VDA": "ATB-vda",
            "原拉焦版 · VDA": "auto",
            "运动 Query · L": "point-dpL-query",
            "ATB · L": "ATB-dpL",
            "原拉焦版 · L": "point-dpL-rack",
            "L 对齐两窗 · Query": "point-dpStable-query",
            "L 对齐两窗 · 原版": "point-dpStable-rack",
            "原拉焦版 · H+": "auto-dp",
            "ATB · H+": "ATB-dp",
            "原拉焦版 · 融合深度": "auto-mix",
            "自动主体 · VDA 与 Query": "rgb-vda-query",
            "自动主体 · VDA 与原版": "rgb-vda-rack",
            "换二维前投 · VDA": "mv-push",
            "均权读取 · VDA": "mv-uniform",
        }
        settings = {
            "运动 Query · 选深度": ("mv", "point-dpL-query"),
            "ATB · 选深度": ("ATB-vda", "ATB-dpL"),
            "原拉焦版 · 选深度": ("auto", "point-dpL-rack"),
        }
        if (DEST / "statistics/multiple.json").is_file():
            source.update(video_rows(["clustered"]))
            use.update(
                {
                    "自动多点 · VDA 与 Query": "cluster-vda-query",
                    "自动多点 · VDA 与原版": "cluster-vda-rack",
                }
            )
        source = with_extra_flow(source)
        name = "48 段 · 连续拉焦"
        note = "每段 25 帧。名称含“自动”的方法从 RGB 选主体，其余给一个首帧正点。选深度是事后提出的 1 像素回退规则。两窗对齐为独立诊断，未叠加回退。"
        if (DEST / "statistics/aperture-chart.json").is_file():
            k = read(DEST / "aperture-chart/choice.json")["K"]
            if k != 16:
                source.update(video_rows(["chart-ATB"]))
                use[f"ATB · VDA 独立标定 K{k}"] = "ATB-chart-vda"
                note += f"ATB 单列标定 K{k}，原值为 K16。"
    else:
        src = video_rows(["fixed", "fixed-atb", "sizes", "large-fixed", "request"])
        cmd = task == "request"
        pref = "request-" if cmd else ""
        old = "ATB-request-vda" if cmd else "ATB"
        use = {
            "原版 · VDA": pref + "vda",
            "ATB · VDA": old,
            "原版 · DP2 L": pref + "dpL",
            "ATB · DP2 L": "ATB-" + pref + "dpL",
            "原版 · DP2 H+": pref + "dp",
            "ATB · DP2 H+": "ATB-" + pref + "dp",
            "原版 · DP2 S": pref + "dpS",
            "原版 · DP2 B": pref + "dpB",
            "原版 · H+ 缩小": pref + "dp518",
            "原版 · DA3": pref + "da3",
            "原版 · 融合深度": pref + "mix",
        }
        source = src
        settings = {
            "原版 · 选深度": (pref + "vda", pref + "dpL"),
            "ATB · 选深度": (old, "ATB-" + pref + "dpL"),
        }
        name = "27 段 · " + ("指定目标半径" if cmd else "固定 K")
        note = "每段 11 帧。" + (
            "使用每段参考视频的背景半径指令，方法根据自己的估深换算 K。"
            if cmd
            else "所有视频使用 K = 16。不同深度先验会产生不同的模糊程度。"
        )
    out = {title: {k: numbers(r) for k, r in source[arm].items()} for title, arm in use.items()}
    for tag, (v, l) in settings.items():
        out[tag] = {
            key: numbers(source[l if row["primary"] == "dpL" else v][key]) for key, row in spread.items()
        }
    if task == "pull" and "cluster-vda-query" in source:
        guard = read(DEST / "guard-more.json")
        out["自动多点加保护 · Query"] = {
            k: numbers(source["cluster-vda-query" if row["use_expanded"] else "rgb-vda-query"][k])
            for k, row in guard.items()
        }
    return chart(name, out, list(out)[:2], note)


def historical():
    home = DEST / "proxy" / "regional" / "controlled"
    rows = {}
    for p in sorted(home.glob("*.json")):
        one = read(p)
        for arm, title in [
            ("ordered", "多层 Query + GS"),
            ("ATB", "ATB"),
            ("planar", "独立训练二维反采样"),
            ("ordered:preserve", "保留后层颜色"),
            ("native", "不做跨帧检索"),
            ("even", "均权读取"),
        ]:
            a = one["scores"][arm]
            vals = a["psnr"]
            rows.setdefault(title, {})[one["id"]] = {
                "PSNR": vals["full"],
                "边界 PSNR": vals["boundary"],
                "焦内 PSNR": vals["sharp"],
                "离焦 PSNR": vals["defocused"],
                "RM": a["rm"],
            }
    return chart(
        "200 段 · 给定视差",
        rows,
        ["多层 Query + GS", "ATB"],
        "开发资料，视差、焦点和强度已知。每段 25 帧。此处 RM 按区域核对脚本复算。",
    )


def real():
    root = DEST / "davis" / "metrics"
    base = DEST.parent / "davis-baselines-20260929" / "any2bokeh/evaluation/scores"
    rows = {}
    for arm, title in [
        ("trackedQ", "给定控制 · 运动 Query"),
        ("ATB", "ATB"),
        ("tracked", "给定控制 · 原拉焦版"),
        ("trackedPush", "给定控制 · 二维前投"),
        ("legacy", "焦点提示 · 中心选点"),
        ("guided", "焦点提示 · 运动辅助"),
        ("automatic", "自动选点 · VDA"),
        ("cluster", "自动多点 · VDA"),
        ("vda", "重估 · VDA"),
        ("dp", "重估 · H+"),
    ]:
        folder = base if arm == "ATB" else root / "vepi" / arm
        if arm == "cluster" and not folder.exists():
            continue
        for path in sorted(folder.glob("*.json")):
            a = read(path)
            rows.setdefault(title, {})[path.stem] = {
                "VEPI MP4": a["VEPI_public_mp4"],
                "VEPI PNG": a["VEPI_png"],
            }
    if "自动多点 · VDA" in rows:
        guard = read(DEST / "guard-davis.json")
        rows["自动多点加保护 · VDA"] = {
            k: rows["自动多点 · VDA" if row["use_expanded"] else "自动选点 · VDA"][k]
            for k, row in guard.items()
        }
    return chart(
        "50 段 · DAVIS 实拍",
        rows,
        list(rows)[:2],
        "没有光学真值。VEPI 主要反映焦内主体边缘的保留情况。自动选点没有读取标注焦点。",
        first="VEPI MP4",
    )


def no_click():
    rows = with_extra_flow(video_rows(["clustered", "auto-shared"]))
    entries = {}
    for prior, title in [("vda", "VDA"), ("dpL", "DP2 L")]:
        for k, method in [
            (f"cluster-{prior}-query", "运动 Query"),
            (f"ATB-cluster-{prior}", "ATB"),
            (f"cluster-{prior}-rack", "原拉焦版"),
        ]:
            entries[method + " · " + title] = {k: numbers(v) for k, v in rows[k].items()}
    return chart(
        "48 段 · 全自动拉焦",
        entries,
        list(entries)[:2],
        "完全移除首帧标注点。每种深度独立选主体并跟踪。同一先验内，ATB 和本方法共用预测镜头控制。",
    )


def split_lens():
    entries = {}
    rows = [read(p) for p in sorted((DEST / "pupil/scores").glob("training-*.json"))]
    if len(rows) != 30:
        raise ValueError("Incomplete split-pupil group")
    for suffix, local, project, title in [
        ("", "local_joint", "push_joint", "1217"),
        ("17", "local17", "push17", "17"),
    ]:
        for arm, legend in [
            ("coherent" + suffix, "三维高斯与 Query"),
            (project, "二维前投与 Query"),
            ("base" + suffix, "三维高斯，无 Query"),
            (local, "仅当前帧查询"),
            ("coherent" + suffix + "-round", "逐光线两轴均分"),
            ("coherent" + suffix + "-perp", "扩散方向旋转 90°"),
        ]:
            scenes = {}
            for r in rows:
                scores = r["results"][arm]["metrics"]
                result = {}
                for tag, display in [("near", "近焦"), ("middle", "中间"), ("far", "远焦")]:
                    d = scores[tag]
                    for zone, label in [
                        ("halves_edge", "半光圈轮廓 PSNR"),
                        ("individual_edge", "单视角轮廓 PSNR"),
                        ("integrated_edge", "合并轮廓 PSNR"),
                    ]:
                        result[display + " · " + label] = db(*d[zone])
                    n, e = d["response"]
                    result[display + " · 左右差 RMSE"] = np.sqrt(e / n)
                scenes[r["name"][:12]] = result
            entries[legend + " · " + title] = scenes
    return chart(
        "B 30 场 · 光圈两侧",
        entries,
        list(entries)[:2],
        "同一时刻，光圈位置左右各 8 个。中间为新焦点与 f/1.0。数字为场景等权，与正文的像素误差合并值不同。左右差按线性 RGB 计算。",
        first="近焦 · 半光圈轮廓 PSNR",
    )


def panel():
    inputs = [videos(k) for k in ("pull", "fixed", "request")] + [historical(), real()]
    assert [len(x["ids"]) for x in inputs] == [48, 27, 27, 200, 50]
    if (DEST / "statistics/pupil.json").is_file():
        inputs.insert(1, split_lens())
    if (DEST / "statistics/auto-shared.json").is_file():
        inputs.insert(1, no_click())
    body = Path(__file__).with_name("metric_panel.html").read_text()
    return body.replace(
        "__CLIP_PAIRS__",
        json.dumps(inputs, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace(
            "</", "<\\/"
        ),
    )
