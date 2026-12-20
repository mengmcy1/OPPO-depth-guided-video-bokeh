"""Export the per-scene rows referenced by the 2026-12-20 research summary.

Every file belongs to the local analysis folder. Never include frame-level
or pixel-level measurements in the small versioned records.
"""

import csv
import io

import numpy as np

from .inputs import DEST as Q
from .stats import by_scene, db, paired, read, video_rows, with_extra_flow

destination = Q / "analysis"


def write_csv(name, fields, rows):
    destination.mkdir(exist_ok=True)
    path = destination / name
    with io.StringIO(newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)
        raw = f.getvalue().encode("utf-8-sig")
    if path.exists():
        assert path.read_bytes() == raw
    else:
        with path.open("xb") as out:
            out.write(raw)
    print(name, len(rows), path.stat().st_size)


def numeric(x):
    return "" if x is None else round(float(x), 8)


def full_data(tag, targets, count):
    names = []
    for folder in targets:
        source = Q / "metrics" / folder
        if not source.is_dir():
            raise FileNotFoundError(source)
        files = sorted(source.glob("*.json"))
        assert len(files) == count, (folder, len(files))
        names.append(folder)
    data = video_rows(names)
    if tag == "motion48":
        data = with_extra_flow(data)
    rows = []
    for method, clips in data.items():
        for clip, tests in sorted(clips.items()):
            values = tests["mean"]
            sq = tests["sse"]
            scores = [values.get(k) for k in ["PSNR", "SSIM", "LPIPS", "RM", "FD"]]
            scores.extend(
                db(*sq[k]) if k in sq else None
                for k in ["boundary", "core", "background", "noncut_boundary", "contact_boundary"]
            )
            rows.append([clip, method, len(tests["frame_mse"]), *[numeric(v) for v in scores]])
    write_csv(
        tag + ".csv",
        [
            "视频",
            "方法和条件",
            "帧数",
            "PSNR_dB",
            "SSIM",
            "LPIPS",
            "RM",
            "FD",
            "边界_dB",
            "主体内部_dB",
            "背景_dB",
            "排除裁边_dB",
            "裁边及遮挡_dB",
        ],
        rows,
    )


def proxy():
    rows = []
    d = Q / "proxy" / "regional"
    for path in sorted((d / "controlled").glob("*.json")):
        r = read(path)
        assert r["id"] == path.stem
        for k, record in r["scores"].items():
            m = record["psnr"]
            rows.append(
                [
                    path.stem,
                    r["k"],
                    k,
                    r["previous_video"],
                    *[
                        numeric(m[z])
                        for z in ["full", "noncentral", "boundary", "inside", "sharp", "defocused"]
                    ],
                    numeric(record["rm"]),
                ]
            )
    assert len(rows) == 200 * 6
    write_csv(
        "proxy200-controls.csv",
        [
            "视频",
            "K",
            "方法",
            "有过整段历史试验",
            "全图_dB",
            "除中心帧_dB",
            "边界_dB",
            "边界内侧_dB",
            "焦内_dB",
            "离焦_dB",
            "RM",
        ],
        rows,
    )


def pulls():
    rows = []
    for n, groups in [
        (
            27,
            [
                "main",
                "motion27",
                "protected27",
                "matched27",
                "original-ord",
                "original-depth",
                "original-two",
                "consensus",
            ],
        ),
        (
            48,
            [
                "additional",
                "additional-dp",
                "additional-mix",
                "matched48",
                "more-ord",
                "more-depth",
                "more-two",
            ],
        ),
    ]:
        for g in groups:
            files = sorted((Q / "pulls" / g).glob("*.json"))
            assert len(files) == n, (n, g, len(files))
            for item in files:
                row = read(item)
                for arm in row["args"]["arms"]:
                    result = [
                        numeric(t)
                        for z in ["full", "edge", "interior", "background"]
                        for t in row["scores"].get(z, {}).get(arm, [None, None])
                    ]
                    rows.append([n, item.stem, g, row["args"].get("prior", "vda"), arm, *result])
    for path in sorted((Q.parent / "route3-ff-rack-2026-12-17" / "quality").glob("*-areas.json")):
        z = read(path)["zones"]
        r = [
            numeric(t)
            for name in ["full", "edge", "interior", "background"]
            for t in z.get(name, {}).get("ATB", [None, None])
        ]
        rows.append([27, path.stem.removesuffix("-areas"), "archive", "vda", "ATB", *r])
    write_csv(
        "focus-pulls.csv",
        [
            "组",
            "片段",
            "实验",
            "先验",
            "方法",
            "全图_dB",
            "全图变化_灰阶",
            "轮廓±8_dB",
            "轮廓变化_灰阶",
            "主体_dB",
            "主体变化_灰阶",
            "背景_dB",
            "背景变化_灰阶",
        ],
        rows,
    )


def static():
    rows = []
    for g in [
        "links",
        "links17",
        "coherent-v1",
        "endpoints",
        "bank",
        "reduction",
        "protected",
        "dp-cross",
        "only-dp",
        "only-dpL",
        "polished",
        "angles",
        "oblique-safe",
        "joint-compare",
        "covariance",
        "union",
    ]:
        p = Q / "static" / g / "scores.json"
        s = read(p)["rows"]
        for k in s[0]["results"]:
            r = [
                by_scene(s, k, tag) for tag in ["all", "edge", "near", "far", "n_edge", "f_edge", "backing"]
            ]
            for scene in sorted(r[0]):
                rows.append(
                    [
                        scene,
                        g,
                        k,
                        *[numeric(db(*a[scene])) if a[scene][1] else "" for a in r],
                        int(r[3][scene][0] // 3),
                    ]
                )
    write_csv(
        "B-scenes.csv",
        [
            "场景",
            "实验",
            "方法",
            "全图_dB",
            "轮廓_dB",
            "近焦可恢复_dB",
            "远焦可恢复_dB",
            "近焦轮廓_dB",
            "远焦轮廓_dB",
            "隐藏层颜色_dB",
            "远焦有效像素",
        ],
        rows,
    )


def real():
    current = Q / "davis" / "metrics"
    base = Q.parent / "davis-baselines-20260929/any2bokeh/evaluation/scores"
    rows = []
    for arm in [
        "ATB",
        "legacy",
        "guided",
        "vda",
        "dp",
        "tracked",
        "trackedQ",
        "trackedPush",
        "automatic",
        "cluster",
    ]:
        src = base if arm == "ATB" else current / "vepi" / arm
        files = sorted(src.glob("*.json"))
        assert len(files) == 50, (arm, len(files))
        for f in files:
            m = read(f)
            track = (
                "cluster"
                if arm == "cluster"
                else "semantic"
                if arm == "automatic"
                else "track"
                if arm == "legacy"
                else "motion"
            )
            missing = (
                len(read(Q / "davis" / "controls" / f.stem / (track + ".json"))["lost"])
                if arm != "ATB"
                else ""
            )
            rows.append([f.stem, arm, numeric(m["VEPI_public_mp4"]), numeric(m["VEPI_png"]), missing])
    write_csv("DAVIS-50.csv", ["片段", "条件", "VEPI_MP4", "VEPI_PNG", "跟踪为空的帧数"], rows)


def automatic_report():
    results = []
    for group in ("davis", "more"):
        data = read(Q / "davis/metrics" / f"cluster-{group}.json")["clips"]
        fallback = read(Q / f"guard-{group}.json")
        assert len(data) == (50 if group == "davis" else 48)
        for name, v in sorted(data.items()):
            d = fallback[name]
            results.append(
                [
                    group,
                    name,
                    v["n"],
                    numeric(v["single"]),
                    numeric(v["multi"]),
                    v["lost_single"],
                    v["lost_multi"],
                    numeric(d["retained"]),
                    int(d["use_expanded"]),
                    numeric(v["multi"] if d["use_expanded"] else v["single"]),
                ]
            )
    write_csv(
        "automatic.csv",
        [
            "数据",
            "片段",
            "正点数",
            "单点交并比",
            "多点交并比",
            "单点空帧",
            "多点空帧",
            "多点对单点的覆盖比例",
            "保护后用多点",
            "保护后交并比",
        ],
        results,
    )


def scale_export():
    rows = []
    videos = video_rows(["large", "more", "stitched"])

    def get(target, c, quantity):
        return videos[target][c]["mean"][quantity]

    for kind in ("fixed", "request", "pull"):
        d = read(Q / "subject-spread" / f"{kind}.json")
        for c, r in sorted(d.items()):
            a = [
                kind,
                c,
                numeric(r["cost_px"]["vda"]),
                numeric(r["cost_px"]["dpL"]),
                r["primary"],
                r["secondary"],
            ]
            if kind == "pull":
                root = Q / "more" / c
                z = read(root / "dpStable.json")
                with np.load(root / "camera-dpL.npz") as w:
                    q = w["q"]
                a += [
                    numeric(z["ratio"]),
                    numeric(z["p10"]),
                    numeric(z["p90"]),
                    z["max_byte"],
                    numeric(np.mean((q == 0) | (q == 255))),
                    numeric(z["clipped_after"]),
                ]
                for method in ("mv", "point-dpL-query", "point-dpStable-query"):
                    a.extend([numeric(get(method, c, field)) for field in ("PSNR", "FD")])
            else:
                a.extend([""] * 12)
            rows.append(a)
    write_csv(
        "scale.csv",
        [
            "组",
            "片段",
            "VDA主体预测离焦_px",
            "L主体预测离焦_px",
            "一像素回退",
            "取较小风险",
            "重叠窗比例",
            "比例p10",
            "比例p90",
            "官方复现最大字节差",
            "原控制端点比例",
            "对齐控制端点比例",
            "VDA_PSNR",
            "VDA_FD",
            "L_PSNR",
            "L_FD",
            "L对齐_PSNR",
            "L对齐_FD",
        ],
        rows,
    )


def timings():
    d = Q / "profile"
    rows = []
    from route3_ff_optics.data import ROOT

    for name in ("atb4", "ordered", "planar"):
        info = read(d / name / "results.json")
        clips = read(ROOT / "configs/efficiency-track-a.json")["scenes"]
        for clip in clips:
            for r in read(d / name / (clip + ".json")):
                rows.append(
                    [
                        name,
                        clip,
                        r["K"],
                        r["rep"] + 1,
                        r["seconds"],
                        r["core"],
                        r["adaptation"],
                        r["allocated"],
                        r["reserved"],
                        r["device_sample"],
                        info["runtime"]["params_active"],
                    ]
                )
    for name in ("auto", "mv", "mv-reuse", "mv-compact", "ATB-vda"):
        sample = read(d / "motion" / (name + ".json"))
        for item in sample["measurements"]:
            rows.append(
                [
                    name,
                    sample["clip"],
                    16,
                    item["repeat"] + 1,
                    item["seconds"],
                    "",
                    "",
                    item["allocated"],
                    item["reserved"],
                    item["device_sample"],
                    "",
                ]
            )
    write_csv(
        "cost.csv",
        [
            "方法",
            "片段",
            "K",
            "重复编号",
            "25帧秒",
            "模型秒",
            "适配秒",
            "峰值已分配GiB",
            "峰值预留GiB",
            "设备采样峰值GiB",
            "实际调用参数",
        ],
        rows,
    )


def rates():
    rows = []
    for path in sorted((Q / "priors").glob("*/profile.json")):
        r = read(path)
        for j, x in enumerate(r["repeats"]):
            rows.append(
                [
                    path.parent.name,
                    r["clip"],
                    j + 1,
                    r["frames"],
                    "×".join(str(x) for x in x["inference_hw"][::-1]),
                    x["seconds"],
                    x["seconds"] * 1000 / r["frames"],
                    x["peak_allocated_gib"],
                    x["peak_reserved_gib"],
                    x["max_byte_delta"],
                ]
            )
    write_csv(
        "depth-cost.csv",
        [
            "先验",
            "片段",
            "重复编号",
            "帧数",
            "实际处理输入宽高",
            "整段秒",
            "每帧毫秒",
            "峰值已分配GiB",
            "峰值预留GiB",
            "复跑最大字节差",
        ],
        rows,
    )


def viewpoint():
    rows = []
    for p in sorted((Q / "camvfx").glob("*/render-32/scores.json")):
        data = read(p)
        met = read(p.with_name("meta.json"))
        for m in data["full"]:
            v = [p.parents[1].name, m]
            for key in ("full", "variable", "other"):
                r = data[key][m]
                v.extend([r["n"], numeric(r["psnr"]), numeric(r["rm"])])
            v.append(max(met["centre_checks"][m]) if m != "raw" else "")
            rows.append(v)
    assert len(rows) == 6 * 7
    write_csv(
        "CamVFX.csv",
        [
            "机位",
            "方法",
            "全图颜色数",
            "全图dB",
            "全图RM",
            "变化区颜色数",
            "变化区dB",
            "变化区RM",
            "其他区颜色数",
            "其他区dB",
            "其他区RM",
            "针孔抽查最大差",
        ],
        rows,
    )


def directions():
    rows = []
    root = Q / "static"
    sets = [
        ("f030", root / "orientation"),
        ("split", root / "orientation-time"),
        ("no_query", root / "orientation-time/without"),
    ]
    for step, folder in sets:
        files = sorted(folder.glob("*.json"))
        sizes = {"f030": 30, "split": 66, "no_query": 42}
        if len(files) != sizes[step]:
            raise ValueError((folder, len(files)))
        for path in files:
            rec = read(path)
            label = rec["category"] if "category" in rec else rec["meta"]["category"]
            for model in rec["results"]:
                data = []
                for tag in ("all", "n_edge", "f_edge", "edge", "near", "far"):
                    n, v = by_scene([rec], model, tag)[rec["name"]]
                    data.append(numeric(db(n, v)) if n > 0 else "")
                values = rec["results"][model]
                rows.append([step, rec["name"], label, rec.get("frame", 30), model, *data, values["zero"]])
    write_csv(
        "angular.csv",
        [
            "分组",
            "场景",
            "构造类别",
            "时刻",
            "投影",
            "全图",
            "近焦轮廓",
            "远焦轮廓",
            "轮廓",
            "近焦可恢复",
            "远焦可恢复",
            "零光圈最大误差",
        ],
        rows,
    )


def refocus_pilot():
    rows = []
    for p in sorted((Q / "proxy/regional/RAV4").glob("*.json")):
        v = read(p)
        for method, q in v["scores"].items():
            a = q["sums"]
            ratio = a["sharp"][1] / a["full"][1] if a["full"][1] > 0 else None
            rows.append(
                [
                    p.stem,
                    method,
                    v["k"],
                    *[numeric(q["psnr"][zone]) for zone in ["full", "boundary", "sharp", "defocused"]],
                    *a["full"],
                    *a["sharp"],
                    numeric(ratio),
                ]
            )
    if len(rows) != 16:
        raise ValueError("Expected four clips and four methods")
    write_csv(
        "refocusing-pilot.csv",
        [
            "固定片段",
            "方法",
            "名义 K",
            "全图_dB",
            "轮廓_dB",
            "清晰区_dB",
            "虚化区_dB",
            "全图像素",
            "全图SSE_三通道8位",
            "清晰区像素",
            "清晰区SSE_三通道8位",
            "清晰区SSE占比",
        ],
        rows,
    )


def source_correspondence():
    records = []
    probabilities = []
    for item in sorted((Q / "identity").glob("training*.json")):
        alt = read(Q / "identity-plane" / item.name)
        votes = read(Q / "trust" / "measurements" / item.name)
        total = 0
        for i, trial in enumerate([read(item), alt]):
            n = trial["n"]
            assert n == votes["pixels"]
            total += n if not i else 0
            c = trial["availability"]
            for seed, k in [(1217, "coherent"), (17, "coherent17")]:
                stats = trial["selection"][k]
                records.append(
                    [
                        trial["name"],
                        trial["category"],
                        seed,
                        "plane" if i else "long",
                        n,
                        trial["counts"]["visible"],
                        trial["counts"]["raw_color"],
                        c["color"],
                        c["one"],
                        c["two"],
                        c["four"],
                        c["color_and_two"],
                        stats["won"],
                        *[stats["checks"][u]["won_and_hit"] for u in ("color", "two", "color_and_two")],
                    ]
                )
        for key, s in votes["scores"].items():
            probabilities.append(
                [
                    votes["name"],
                    key,
                    total,
                    s["selected"],
                    s["two_won"],
                    s["color_won"],
                    s["both_won"],
                    numeric(s["amount"]),
                    numeric(s["two_mass"]),
                    numeric(s["color_mass"]),
                    numeric(s["both_mass"]),
                ]
            )
    assert len(records) == 120 and len(probabilities) == 180
    write_csv(
        "identity.csv",
        [
            "训练分区内部留出",
            "类别",
            "种子",
            "观测",
            "像素数",
            "四来源合计可见",
            "颜色接近",
            "可用且颜色接近",
            "几何_1px",
            "几何_2px",
            "几何_4px",
            "同一个候选颜色和几何均符合",
            "邻帧得分超过回退",
            "胜出且颜色命中",
            "胜出且几何命中",
            "胜出且双命中",
        ],
        records,
    )
    write_csv(
        "votes.csv",
        [
            "训练分区内部留出",
            "读出与监督",
            "区域像素",
            "邻帧得分超过回退",
            "胜出且位置命中",
            "胜出且颜色命中",
            "胜出且双命中",
            "后层混合系数和",
            "位置命中的混合系数和",
            "颜色命中的混合系数和",
            "两者命中的混合系数和",
        ],
        probabilities,
    )


def value_intervention():
    batch = read(Q / "static/geometric-vote/scores.json")
    rows = []
    for rec in batch["rows"]:
        for model, v in rec["results"].items():
            scores = []
            for k in ("all", "edge", "near", "far", "backing"):
                q = by_scene([rec], model, k)[rec["name"]]
                scores.append(numeric(db(*q)))
            rows.append([rec["name"], rec["meta"]["category"], model, *scores, v["zero"]])
    assert len(rows) == 240
    write_csv(
        "value-render.csv",
        [
            "场景",
            "类别",
            "干预",
            "全图",
            "轮廓",
            "近焦可恢复",
            "远焦可恢复",
            "剥离区域后层",
            "针孔最大误差",
        ],
        rows,
    )


def effects_by_lens():
    gs = {}
    rowsA = read(Q / "static/links/scores.json")["rows"]
    rowsB = read(Q / "static/links17/scores.json")["rows"]
    rowsC = [read(p) for p in sorted((Q / "static/orientation").glob("training-*.json"))]
    for name, block, a, b in [
        ("query", rowsA, "coherent", "base"),
        ("query17", rowsB, "coherent17", "base17"),
        ("shape", rowsA, "coherent", "push_joint"),
        ("shape17", rowsB, "coherent17", "push17"),
        ("aligned", rowsC, "coherent-original", "coherent-round"),
        ("aligned17", rowsC, "coherent17-original", "coherent17-round"),
    ]:
        groups = {}
        for typ in ["all", "thin_structure"]:
            selected = [v for v in block if typ == "all" or v["meta"]["category"] == typ]
            assert len(selected) == (30 if typ == "all" else 6)
            groups[typ] = {}
            for zone in ["all", "edge"]:
                x, y = [np.array([v["results"][key][zone]["sse"] for v in selected]) for key in [a, b]]
                d = 10 * np.log10(y / x)
                beta = 10 * np.log10(y.sum(0) / x.sum(0))
                gain = {}
                for k, j in [("near", 0), ("far", 2)]:
                    gain[k] = {
                        "wide": beta[j],
                        "medium": beta[j + 1],
                        "differential": paired(d[:, j], d[:, j + 1], bootstrap=True),
                    }
                groups[typ][zone] = gain
        gs[name] = groups
    return gs


def aperture_strength():
    rows = []
    for key, measure in effects_by_lens().items():
        for typ, record in measure.items():
            for area, setting in record.items():
                for lens, row in setting.items():
                    f = row["differential"]
                    rows.append(
                        [
                            key,
                            typ,
                            area,
                            lens,
                            f["n"],
                            numeric(row["wide"]),
                            numeric(row["medium"]),
                            numeric(f["mean"]),
                            numeric(f["median"]),
                            f["greater"],
                            f["less"],
                            f["tie"],
                            *map(numeric, f["ci95_mean"]),
                        ]
                    )
    write_csv(
        "aperture-effect.csv",
        [
            "配对试验",
            "样本",
            "区域",
            "对焦位置",
            "片段数",
            "f1.4合并增量",
            "f2合并增量",
            "逐场景增量差均值",
            "逐场景增量差中位",
            "f1.4增量更大",
            "f2增量更大",
            "平",
            "配对均值区间低",
            "配对均值区间高",
        ],
        rows,
    )


if __name__ == "__main__":
    refocus_pilot()
    source_correspondence()
    aperture_strength()
    value_intervention()
    directions()
    static()
    automatic_report()
    pulls()
    real()
    scale_export()
    rates()
    viewpoint()
    full_data("proxy200", ["proxy"], 200)
    proxy()
    full_data("fixed27", ["fixed", "request", "sizes", "fixed-atb", "large-fixed"], 27)
    full_data("motion48", ["more", "large", "semantic", "large-ATB", "stitched", "clustered"], 48)
    timings()
