"""Create the small records from the complete archived scores. Never write to Git paths."""

import json

import numpy as np

from route3_ff_optics.data import OUT, ROOT, split
from route3_ff_optics.flow_cases import CASES, average_check
from route3_ff_optics.stats import pairs, pooled, rows, summary

ARTIFACT = str(OUT.relative_to(ROOT))
MOTION = OUT.parent / "route3-ff-rack-2026-12-17/quality"
CODES = [f"sequence-{j:02}" for j in range(16)] + [f"tilt-{j:02}" for j in range(11)]


def load(path):
    return json.loads(path.read_text())


def compact(o):
    if isinstance(o, dict):
        return {k: compact(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [compact(x) for x in o]
    if isinstance(o, (np.floating, float)):
        return round(float(o), 8)
    if isinstance(o, np.integer):
        return int(o)
    return o


def write(path, obj):
    data = json.dumps(compact(obj), ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    if len(data.encode()) > 300000:
        raise ValueError((path, len(data.encode())))
    with path.open("x") as dest:
        dest.write(data)
    print(path.name, path.stat().st_size)


def flow_report():
    import cv2
    from route3_ff_motion.edge_validate import RADIUS, control, fields, source

    home = OUT / "flow"
    stats = average_check()
    cases = load(home / "distribution.json")
    fitted = load(home / "effective_radius.json")
    for code in CASES:
        case = cases[code]
        case["apparent_radius"] = fitted[code]["summary"]
        meta = load(home / code / "meta.json")
        delta = load(home / code / "replay.json")
        case["methods"] = {}
        for src in ("replay", "interventions", "gap"):
            for m, v in load(home / code / (src + ".json")).items():
                case["methods"][m] = {k: n for k, n in v.items() if not k.startswith("pair_")}
        case["sensitivity_fd"] = {
            trial: load(home / code / (trial + ".json"))["means"]
            for trial in ["freeze", "texture1", "texture1b", "texture2", "texture4"]
        }
        case["first_fd"] = delta["single"]["pair_fd"][0]
        case["peak_fd"] = max(delta["single"]["pair_fd"])
        case["true_radius_576"] = 0.8 * meta["scene"]["k"]
        case["nominal_radius_576"] = float(meta["radius"]) * 0.8
        case["focus_median"] = float(np.median([e["focus"] for e in meta["controls"]]))
        _, q, f, m = source(code)
        a = np.load(home / code / "alpha.npy", mmap_mode="r")
        medians = []
        for i, mask, z, _ in fields(q, m):
            _, adjusted = control(z, float(f[i]), mask, RADIUS * 0.8, meta["radius"] * 0.8, meta["ratio"])
            safe = cv2.distanceTransform((a[i] < 1.0e-4).astype("uint8"), cv2.DIST_L2, 5) > 32
            medians.append(float(np.median((f[i] - adjusted[safe]) * RADIUS * 0.8)))
        case["predicted_bg_radius_576_p50"] = np.median(medians)
        case["predicted_bg_radius_576_range"] = [min(medians), max(medians)]
    return {
        "date": "2026-12-18",
        "name": "固定跟焦汇报版光流差的空间归因",
        "reference": "route3-ff-full-review-2026-12-17/measured，single 对 ATB，27 段开发片，每段 11 帧，无损 1024×576，先逐片后等权",
        "code": "scripts/route3_ff_optics/flow_cases.py",
        "presentation": "5969604，固定跟焦的画质与开销",
        "method": "torchvision RAFT Large C_T_SKHT_V2，同一批处理参考和方法各一段，两个分量的平均绝对差。RM 是相邻帧 RGB 差分相对参考的平均绝对误差。均为越低越好。",
        "protocol": "全部片段为主表。两片由观测到的差值事后选定。置信区间按片等权有放回抽 10000 次，仅作描述。",
        "masks": "known_static 要求两帧均无主体且原片和参考在各自的相邻帧逐字节一致。static8 额外要求离两帧主体均超过 8 px。flat_static8 还要求汇报版逐像素不变。gap_share 是该区 FD 净差对全片 FD 净差的贡献比例。框选取峰值时仍完全静止的高差异局部。",
        "groups": stats,
        "case_summary": cases,
        "radius_note": "距原始参考主体覆盖区 32 像素以外，先按帧取局部调视差后的预测背景弥散圈半径中位数，再取全片中位数，单位为 576p 像素。nominal_radius 为生成局部补偿门控时使用的全片标量。",
        "apparent_radius_note": "共用 11 帧离主体和画边均超过约 32 px、原片和参考各自固定的背景。比较 0 至 25.6 px 圆盘模板，步长 0.4 px。分别最小化 RGB 与间隔三像素的水平垂直差分 MSE，得到等效半径。影像拟合只用于诊断，不是物理参数。temporal_8bit_mae 为同一区域相邻帧 RGB 绝对变化。",
        "perturbation": "逐对在可靠静止区同时给参考、ATB、高斯的两帧加相同空间纹理，保留逐像素方法差和时间差。freeze 把该区第二帧向第一帧靠拢。gap 诊断保留偏大的层距，将背景改成固定平面或继续随焦点变化。真值掩码、真值层距与改图只用于归因。",
        "conclusion": "FD 均值受两段影响。两段均能在真实静止背景观察到主体运动误分配。骆驼首帧有漏跟，背景虚化明显偏强。保留原均值，不能据 FD 推断普遍闪烁或宣布整体更稳。",
        "artifacts": [
            ARTIFACT + "/flow",
            ARTIFACT + "/flow/OPPO-flow-cases.mp4",
            ARTIFACT + "/flow/OPPO-flow-evidence.png",
            ARTIFACT + "/flow/OPPO-flow-optics.png",
            ARTIFACT + "/flow/effective_radius.json",
            ARTIFACT + "/OPPO-Review.html",
        ],
    }


def clip_scores(files, method, key="zones"):
    metric = [d[key] for d in files]
    sums = {}
    for zone in ("full", "edge", "boundary4"):
        if zone not in metric[0]:
            continue
        v = [m[zone][method] for m in metric]
        total = np.sum([np.array(x["totals"][zone])[[0, x["keys"].index(method) + 1]] for x in files], 0)
        sums[zone] = {
            "clip_db": float(np.mean([x[0] for x in v])),
            "rm255": float(np.mean([x[1] for x in v])),
            "pooled_db": 10 * np.log10(total[0] / total[1]),
        }
    return sums


def support_report():
    trials = {}
    for group in ["exterior", "extended", "travel"]:
        dest = OUT / group
        clips = [load(dest / "clips" / (code + ".json")) for code in CODES]
        body = {}
        for code in ("swan", "goat", "dog", "libby"):
            data = load(dest / code / "review.json")
            body[code] = {
                "n": data["frames"],
                "archived_crops": data["matched"],
                "pixels_mean": np.mean(data["delta"], 0),
                "summaries": {
                    m: {k: s[k] for k in ["temporal", "edge_excess", "core", "far"]}
                    for m, s in data["summary"].items()
                },
            }
        delta = np.array(
            [v["metrics"]["full"]["narrow"][0] - v["metrics"]["full"]["single"][0] for v in clips]
        )
        trials[group] = {
            "real": body,
            "methods": {m: clip_scores(clips, m, "metrics") for m in ["single", "narrow", "all"]},
            "per_clip_delta_db": dict(zip(CODES, delta)),
        }
    with np.load(OUT / "travel/goat/12.npz") as im:
        trace = {
            k: im[k][190 - 114, 820 - 534].tolist()
            for k in [
                "raw",
                "low",
                "single",
                "ATB",
                "narrow",
                "coc",
                "alpha",
                "distance",
                "coverage",
                "trust",
                "factor",
                "gate",
            ]
        }
    windows = load(OUT / "travel/goat/windows.json")
    return {
        "date": "2026-12-18",
        "name": "固定跟焦细结构外的背景残留",
        "source": "5969604 实拍视频对比页，DAVIS goat 第 12 帧。原片、ATB、single 的 720p MP4 解码裁块 (600,150,360,240) 与 PPT 三栏逐像素一致。",
        "code": "scripts/route3_ff_optics/protrusion.py",
        "input": "固定跟焦，真实视频 K32 720p，33＋60＋50＋33 帧。另按原始固定跟焦 27 段 297 帧 576p 开发集复算 PSNR 与帧间差分。",
        "pixel_before_codec": dict(x=820, y=190, **trace),
        "modes": "single 为原版。narrow 由细结构门控，all 为未限定细结构的对照。exterior 提取形态学开运算余量，extended 要求距主体内部超过 9 px，travel 再保留一像素与估计运动范围。pixels_mean 依次为每帧改变的像素数、最大通道差大于 10 的像素数、全图的平均最大通道差、逐帧峰差均值。",
        "mask_check": {
            "goat_frames": len(windows),
            "changed_track_pixels": sum(x["on_track"] for x in windows),
            "changed_annotation_core_by_gt5_in_review": sum(x["altered_inside"] for x in windows),
        },
        "results": trials,
        "conclusion": "清晰山坡主要由曝光分解的过高前景覆盖率带入。单帧修正有效，叠加运动保护后仍有山羊及天鹅时序代价。仅作可选研究，不改默认输出。",
        "artifacts": [
            ARTIFACT + "/" + s
            for s in [
                "exterior",
                "extended",
                "travel",
                "OPPO-horn.png",
                "OPPO-horn-travel.mp4",
                "OPPO-horn-travel.png",
            ]
        ],
    }


def motion_report():
    summary = {}
    for group in (
        "archive",
        "rack-B",
        "rack-cross",
        "rack-anchored",
        "rack-mixed",
        "rack-planes",
        "rack-local",
        "rack-query",
    ):
        if group == "archive":
            files = [load(MOTION / (k + "-areas.json")) for k in CODES]
        else:
            files = [load(OUT / group / (k + ".json")) for k in CODES]
        summary[group] = {k: clip_scores(files, k) for k in files[0]["keys"]}
    return summary


def visibility():
    result = {}
    for folder in ["vis-base", "vis-adaptive", "vis-mild", "vis-aq", "vis-supervised", "vis-vquery"]:
        data = load(OUT / folder / "rays.json")["rows"]
        assert len(data) == 30
        for method in data[0]["results"]:
            n, b, x, w = np.sum([np.array(r["results"][method]) for r in data], axis=(0, 1)).T
            result[method] = {
                "edge_brier": b[1] / n[1],
                "edge_misclass": w[1] / n[1],
                "residual_bg": x[2] / n[2],
                "excess_fg": x[3] / n[3],
            }
    return result


def hidden(folders):
    data = {}
    for folder in folders:
        cases = rows(folder)
        assert len(cases) == 30
        result = {}
        for method in cases[0]["results"]:
            fields = [r["results"][method] for r in cases]
            counts = np.sum([s["observed"]["n"] for s in fields], axis=0)
            sse = np.sum([s["observed"]["sse"] for s in fields], axis=0)
            near, far = 10 * np.log10(counts / sse)
            d = {
                "all": pooled(cases, method),
                "edge": pooled(cases, method, "edge"),
                "near": near,
                "far": far,
            }
            if "active_fraction" in fields[0]:
                d.update(
                    {
                        k: np.mean([s[k] for s in fields])
                        for k in ("active_fraction", "alpha", "weighted_gap_px")
                    }
                )
                d["fg_overflow_max"] = max(s["fg_overflow"] for s in fields)
            result[method] = d
        data[folder] = result
    return data


def hidden_pair(cases, a, b):
    out = {}
    for j, key in enumerate(["near", "far"]):
        delta = np.array(
            [
                10 * np.log10(r["results"][b]["observed"]["sse"][j] / r["results"][a]["observed"]["sse"][j])
                for r in cases
            ]
        )
        out[key] = {
            "mean_db": delta.mean(),
            "median_db": np.median(delta),
            "wins": int((delta > 0).sum()),
            "best": delta.max(),
            "worst": delta.min(),
        }
    return out


def optical_report():
    static = {}
    for path in sorted(OUT.iterdir()):
        if not path.is_dir() or not path.name.startswith(("ablate-", "end-", "control-", "ray-", "axial-")):
            continue
        if not (path / "scores.json").exists():
            continue
        data = load(path / "scores.json")
        cases = data["rows"]
        expected = 60 if path.name.startswith("end-") else 30
        assert len(cases) == expected
        values = {}
        for k in cases[0]["results"]:
            full = summary(cases, k)
            if not full:
                continue
            fields = ["n", "all", "edge", "edge_near", "edge_far", "zero_50", "zero_60"]
            values[k] = {name: full[name] for name in fields if name in full}
            if "closed_db" in full:
                values[k]["closed_byte_max"] = max(r["results"][k]["zero_byte_max"] for r in cases)
        static[path.name] = {"K": data["samples"], "arms": values}
    models = {}
    for file in sorted(OUT.glob("*/*/ema.pt")):
        parent = file.parent
        meta = load(parent / "config.json")
        timing = load(parent / "time.json")
        item = {
            k: meta[k]
            for k in (
                "steps",
                "seed",
                "method",
                "query",
                "params",
                "updated",
                "observations",
                "motion",
                "visibility",
            )
            if k in meta
        }
        if meta["query"] in ("delta", "select", "emit"):
            item["base"] = meta["base"]
        item["concurrent_s"] = timing["seconds"]
        models[str(parent.relative_to(OUT))] = item
    groups = {
        "level": (rows("ablate-ref", "ablate-other"), [("fixed", "layers")]),
        "ray": (
            rows("ablate-ref", "ablate-push", "ablate-ray", "ablate-thickness"),
            [
                ("ray", k)
                for k in ("push", "pull", "fixed", "ray:center", "ray:average", "ray:roll", "ray:push")
            ],
        ),
        "ray17": (rows("ablate-17"), [("ray", "push"), ("ray", "fixed")]),
        "adaptive": (
            rows("ablate-adaptive", "ablate-mild"),
            [
                ("adaptive", k)
                for k in (
                    "push",
                    "fixed",
                    "ray",
                    "adaptive:fixed",
                    "adaptive:push",
                    "adaptive:tangent",
                    "adaptive:aligned",
                )
            ],
        ),
        "adaptive17": (rows("ablate-adaptive17"), [("adaptive", "push"), ("adaptive", "adaptive:fixed")]),
        "emit": (rows("ablate-emit"), [("emit", "emit:collapse"), ("emit", "emit:adaptive:none")]),
    }
    comparisons = {}
    for label, (data, arms) in groups.items():
        comparisons[label] = {
            a + " vs " + b: {zone: pairs(data, a, b, zone) for zone in ("all", "edge")} for a, b in arms
        }
    body = groups["adaptive"][0]
    by_mask = {}
    for strong in (True, False):
        values = [r for r in body if (r["meta"]["actor_mask_iou"] >= 0.5) == strong]
        by_mask["iou_ge_50" if strong else "iou_lt_50"] = pairs(values, "adaptive", "push", "edge")
    anchors = rows("hidden-emit")
    for key in ("emit-control", "emit-next"):
        assert len(rows(key)) == 30
    compare = {}
    for folder, a, others in [
        (
            "hidden-emit",
            "palette:emit",
            ["palette:select:repeat", "palette:select", "palette:emit:collapse", "palette:emit:shift"],
        ),
        (
            "emit-control",
            "palette:emit",
            [
                "palette:emit:coplane",
                "palette:emit:thin_middle",
                "palette:emit:hidden_push",
                "palette:emit:hidden_pull",
            ],
        ),
        (
            "emit-next",
            "emit17:emit",
            ["mild17:adaptive", "emit17:emit:collapse", "emit17:emit:hidden_push"],
        ),
    ]:
        cases = rows(folder)
        compare[folder] = {a + " vs " + b: hidden_pair(cases, a, b) for b in others}
    scene = {}
    for r, a in zip(body, anchors):
        name = r["meta"]["scene"]
        assert name == a["meta"]["scene"]
        item = {k: r["meta"][k] for k in ("category", "strength", "actor_mask_iou")}
        item["edge_db"] = {
            k: pooled([r], k, "edge")
            for k in ("adaptive", "fixed", "push", "adaptive:fixed", "adaptive:push")
        }
        item["hidden_far_db"] = {}
        for k in ("palette:select:repeat", "palette:emit", "palette:emit:collapse"):
            v = a["results"][k]["observed"]
            item["hidden_far_db"][k] = 10 * np.log10(v["n"][1] / v["sse"][1])
        scene[name] = item
    trial = load(OUT / "context/availability.json")
    real = {}
    for folder in ("review", "review-local"):
        for code in ("swan", "goat", "dog", "libby"):
            report = load(OUT / folder / (code + ".json"))
            target = real.setdefault(code, {})
            for k, s in report["metrics"]["full"].items():
                target[k] = {
                    "temporal": s["temporal"],
                    "near_bg": report["metrics"]["near"][k]["far"],
                    "far_bg": report["metrics"]["far"][k]["far"],
                }
    assert set(scene) == set(split()[1])
    return {
        "date": "2026-12-17",
        "name": "多光圈成片监督、视线方向高斯与跨帧 Query",
        "root": ARTIFACT,
        "code": ["src/ff_optical_gs.py", "scripts/route3_ff_optics"],
        "provenance": "开始于 7b82908，已同步 5969604 的汇报修改。只用 B training 内部 265/30 与原有开发素材，不使用独立测试。原推理默认不变。",
        "training": {
            "model": "冻结 VDA、SAM2.1，快门分解 U-Net 从已归档 AM-2K 训练权重初始化。训练从分层到 gsplat 的光圈积分。短查询观察第 27、34 帧，长查询增加第 1、60 帧及一个 13 帧 VDA 窗口。没有公制姿态输入。",
            "conditions": "目标 f030，Cycles 近远两焦、f/1.4 与 f/2。预测一次。同一训练步选近远各一、采用不同光圈。另在同一 30 场的 f001 与 f060 检查迁移。",
            "patch": 128,
            "inner": 88,
            "K": 12,
            "optimizer": "AdamW",
            "lr": 0.00045,
            "main_steps": 2650,
            "full_frame": 512,
            "seed": 1217,
            "extra": "mixed 为 5300 步交替使用 B 和 AM-2K 静止相机的运动曝光训练块共 2868 个，沿用原有 717 个主体。",
        },
        "protocol": "静态按 RGB 总平方差与元素总数合并 PSNR，edge 为深度边界与前景轮廓附近各 4 像素的并集。渲染器使用预定的焦点间隔，结果不能证明盲估真实距离。相同主干后的冒号为推理消融。模型耗时以 cost 字段为准，训练并发时间不用于速度对比。",
        "models": models,
        "static": static,
        "comparisons": comparisons,
        "segmentation_groups": by_mask,
        "per_scene": scene,
        "visibility_note": "f/1.4 原生 K16，已核对帧、相机、焦距和采样偏移。前层覆盖率的 Brier 分数、0.5 判错率、应挡光线上背景残留及应露出时多余的前景权重。",
        "visibility": visibility(),
        "hidden_note": "近、远焦均为 f/1.4。评分像素条件为至少一条原生 K16 已知射线露出且在整段 60 帧内有其他观测，并不保证检索窗口覆盖。truth_bg、closest 只做隐藏像素颜色替换，含真值。emit 的新增高斯使用独立不透明度，合成顺序仍为分层固定。",
        "candidate": {k: trial[k] for k in ("n", "rmse", "summary")},
        "hidden": hidden(
            [
                "hidden",
                "hidden-control",
                "hidden-visible",
                "hidden-aq",
                "hidden-palette",
                "hidden-emit",
                "emit-control",
                "emit-next",
            ]
        ),
        "hidden_pairs": compare,
        "motion_note": "连续拉焦开发集 27 段 297 帧。各段合并 PSNR 再等权，另报像素合并。edge 为原 720p 主体 ±8 区。局部方案与固定跟焦表分开。实拍无光学真值，near_bg、far_bg 是远离主体处的相对高频强度。rack-query 使用四个互异来源帧与冻结的 11 帧输入视差。",
        "motion": motion_report(),
        "real": real,
        "cost": load(OUT / "cost.json"),
        "decisions": [
            "成片监督改善明显。高斯相对普通前投的提升小于同模型禁用属性时的降幅。",
            "跨帧 Query 直接生成带独立深度的隐藏高斯，在可恢复遮挡区有收益，但不保证全图改善。普通前投可达到相近局部成绩。",
            "混合训练的连续拉焦版本有压平实拍背景的风险。保留现行主线，优先验证真实层次与时序一致性。",
        ],
        "files": [
            "汇总.md",
            "OPPO-Review.html",
            "review/OPPO-optical-GS.mp4",
            "review-local/OPPO-optical-GS.mp4",
            "cost.json",
        ],
    }


if __name__ == "__main__":
    dest = OUT / "records"
    dest.mkdir(exist_ok=True)
    write(dest / "route3-ff-optical-gs-2026-12-17.json", optical_report())
    write(dest / "route3-ff-thin-support-2026-12-18.json", support_report())
    write(dest / "route3-ff-motion-flow-2026-12-18.json", flow_report())
