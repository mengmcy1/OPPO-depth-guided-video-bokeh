"""Report the short pre-encode rim probes separately from the full sequences."""

import json
from pathlib import Path

import cv2
import numpy as np
from route3_ff_atb import ROOT, origin, put
from route3_ff_edge_review import EDGE, WINDOWS
from route3_ff_visuals import grid

SCENES = [
    ("dog", 2, 34, "跑犬 · 小腿", "先看白爪左上方那一小段亮线，再看脚趾是否分得开。"),
    ("dog", 0, 14, "跑犬 · 后腿", "比较后腿和肚子下缘。原片中腿和草地都有运动拖影。"),
    ("dog", 1, 24, "跑犬 · 身侧", "沿右侧背毛观察虚化过渡，特别看动起来时会不会出现一圈硬边。"),
    ("goat", 0, 18, "山羊 · 背毛", "先看原片背部灰色毛束的走向，再看轮廓最外一两像素是否自然。"),
    ("swan", 0, 16, "天鹅 · 颈部", "观察颈部台阶、眼睛与喙尖。这个部位用于检查新规则是否损伤深色轮廓。"),
    ("libby", 0, 27, "隔栏 · 立柱", "画面按栏杆位置取相同裁块，原片第 27 帧已有浅色斜纹。"),
]
NAMES = ["输入原片", "ATB", "3DGS + VDA · 当前版", "3DGS + VDA · 柔边候选"]
METHODS = ["raw", "atb", "hq", "bounded"]


def highpass(gray):
    return gray - cv2.blur(gray, (3, 3))


def measure(d, code, j, previous, *, extra_methods=()):
    y, x, h, w = d["box"]
    dist = d["distance"]
    band = np.abs(dist) <= 2
    fur = (dist > 4) & (dist <= 16)
    methods = [
        k
        for k in [
            *METHODS,
            "both",
            "texture",
            "nomatte",
            "rim",
            "blur",
            "learned",
            "guard",
            "binary",
            *extra_methods,
        ]
        if k in d
    ]
    gray = {k: cv2.cvtColor(d[k].astype("f"), cv2.COLOR_RGB2GRAY) for k in methods}
    if previous is not None:
        a, b, prior, zone = previous
        with np.load(origin(code).parent / ("flow-" + code) / f"{j - 1:02d}.npz") as flow:
            p = flow["p"][a : a + h, b : b + w].copy()
            valid = flow["valid"][a : a + h, b : b + w]
        p -= [x, y]
        valid = valid & zone & (p[..., 0] >= 1) & (p[..., 0] < w - 1) & (p[..., 1] >= 1) & (p[..., 1] < h - 1)
    raw = gray["raw"]
    base = highpass(raw)
    stats = {}
    for k, v in gray.items():
        hp = highpass(v)
        excess = np.maximum(0, hp - np.maximum(0, base))
        row = {
            "excess": float(excess[band].mean()),
            "edge_mae": float(abs(v - raw)[band].mean()),
            "interior_hp_error": float(abs(hp - base)[fur].mean()),
            "vs_hq": float(abs(v - gray["hq"])[band].mean()),
        }
        if previous is not None and k in prior and valid.any():
            delta = (prior[k] - prior["raw"]) - cv2.remap(v - raw, p, None, cv2.INTER_LINEAR)
            row["temporal"] = float(abs(delta)[valid].mean())
        stats[k] = row
    return stats, (y, x, gray, band)


def leg_profile():
    """A row chosen to illustrate the observed rim, not an independent quality test."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from route3_ff_visuals import FONT

    d = dict(np.load(EDGE / "dog/34.npz"))
    y0, x0, _, _ = d["box"]
    rows = np.arange(369, 382)
    inside = d["distance"] > 0
    x = 516 + np.argmax(inside[rows - y0, 516 - x0 : 561 - x0], axis=1)
    pairs = (rows[:, None] - y0, x[:, None] - x0 + [-1, 0])
    assert (inside[pairs] == [False, True]).all() and x[6] == 533
    rad = abs(d["unprotected"])
    protected = np.where(inside, np.minimum(rad, 0.5), rad)
    m = ["raw", "hq", "nomatte", "rim", "atb"]
    gray = {k: cv2.cvtColor(d[k], cv2.COLOR_RGB2GRAY).astype("f") for k in m}
    val = {k: v[pairs].astype(int) for k, v in gray.items()}
    put(
        EDGE / "profile.json",
        dict(
            zip(
                rows.astype(str).tolist(),
                [
                    {"x": int(x[i]), "y": int(y), "values": {k: v[i].tolist() for k, v in val.items()}}
                    for i, y in enumerate(rows)
                ],
            )
        ),
    )
    print({k: (v[6].tolist(), float(np.median(np.diff(v)))) for k, v in val.items()})
    font = FontProperties(fname=str(FONT))
    fig = plt.figure(figsize=(13.8, 8.1), facecolor="#f7f9fb")

    def msg(x, y, s, size=13, color="#203847", **kw):
        fig.text(x, y, s, fontsize=size, fontproperties=font, color=color, **kw)

    msg(0.045, 0.94, "跑犬第 34 帧    /    为什么小腿左侧出现一条白线？", 21)
    msg(0.045, 0.892, "同一段小腿的编码前画面。黄色短线标出取样位置，比较腿外和腿内相邻的两个像素。", 13)
    for i, (k, title) in enumerate(
        zip(["raw", "hq", "rim", "atb"], ["原片", "当前 3DGS + VDA", "只放松轮廓内侧保护", "ATB"])
    ):
        a = fig.add_axes([0.043 + i * 0.234, 0.533, 0.215, 0.286])
        a.imshow(d[k][331 - y0 : 425 - y0, 484 - x0 : 604 - x0], interpolation="bilinear")
        a.axis("off")
        a.set_title(title, fontproperties=font, fontsize=14, color="#193c52")
        for start, end in [(31, 43), (54, 68)]:
            a.plot([start, end], [44, 44], color="#ffe26a", lw=2)
        left, right = val[k][6]
        msg(
            0.15 + i * 0.234,
            0.495,
            f"{left} → {right}     相差 {right - left} 级",
            14,
            "#b94126" if k == "hq" else "#213442",
            ha="center",
        )
    xs = np.arange(527, 541)
    s = np.s_[375 - y0, xs - x0]
    colors = ["#50677f", "#cd4e31", "#078679"]
    for ax, labels, series, title, ylim in [
        (
            fig.add_axes([0.068, 0.135, 0.395, 0.26]),
            ["原始预测", "主体保护后"],
            [rad, protected],
            "虚化半径（像素）",
            (0, 5.8),
        ),
        (
            fig.add_axes([0.559, 0.135, 0.398, 0.26]),
            ["原片", "当前版", "放松保护"],
            [gray[k] for k in ("raw", "hq", "rim")],
            "亮度（0 至 255）",
            (85, 176),
        ),
    ]:
        ax.axvspan(532.5, 541, color="#e2f1ed", alpha=0.7)
        ax.axvline(532.5, color="#647d8b", lw=1, ls="--")
        for j, v in enumerate(series):
            ax.plot(
                xs,
                v[s],
                marker="o",
                markersize=4,
                color=colors[j],
                ls="--" if j == 0 else "-",
                lw=2,
                label=labels[j],
            )
        ax.set_xlim(526.7, 540.3)
        ax.set_ylim(*ylim)
        ax.set_xticks([527, 529, 532, 533, 536, 538, 540])
        ax.grid(axis="y", alpha=0.16)
        ax.set_title(title, fontproperties=font, fontsize=13, loc="left")
        ax.tick_params(colors="#415765", labelsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper left", ncol=len(labels), prop=font, frameon=False)
    msg(
        0.045,
        0.047,
        "横轴为原片横坐标，绿底表示主体掩码内。第 375 行这两个点的轮廓混合权重都为零。此图仅用于解释局部现象。",
        12,
    )
    fig.savefig(EDGE / "leg-profile.png", dpi=140)
    plt.close(fig)


def main():
    leg_profile()
    web = EDGE / "review"
    web.mkdir()
    meta = []
    scenes = {}
    details = {}
    for code, index, key, name, note in SCENES:
        start, end, _ = WINDOWS[code][index]
        tag = f"{code}{key}"
        meta.append({"id": tag, "name": name, "note": note, "first": start, "last": end, "initial": key})
        prev = None
        rows = {}
        pics = []
        for j in range(start, end + 1):
            with (
                np.load(EDGE / code / f"{j:02}.npz") as z,
                np.load(EDGE / "bounded" / code / f"{j:02}.npz") as newer,
            ):
                d = {**z, **newer}
            rows[j], prev = measure(d, code, j, prev)
            items = [d[k] for k in METHODS]
            if abs(j - key) <= 1:
                pics.append(items)
            if not cv2.imwrite(str(web / f"{tag}-{j}.png"), np.hstack(items)[:, :, ::-1]):
                raise OSError(tag)
        assert len(pics) == 3
        panel = grid(
            f"{name}    /    第 {key - 1}、{key}、{key + 1} 帧",
            NAMES,
            pics,
            w=355,
            sub="上下为相邻时刻。高斯两版取自编码前的局部重渲染，ATB 统一到 720p 后裁切。",
        )
        panel.save(EDGE / f"{tag}.png")
        details[tag] = rows
        summary = {}
        for k in [*METHODS, "texture", "both"]:
            summary[k] = {
                item: float(np.mean([row[k][item] for row in rows.values() if item in row[k]]))
                for item in rows[end][k]
            }
        scenes[tag] = {"frames": [start, end], "averages": summary}
        print(
            tag,
            [
                (
                    k,
                    round(v["excess"], 3),
                    round(v["interior_hp_error"], 3),
                    round(v["temporal"], 3),
                    round(v["vs_hq"], 3),
                )
                for k, v in summary.items()
            ],
        )
    put(EDGE / "measurements.json", details)
    info = {
        "base": "45c5b28",
        "date": "2026-12-16",
        "frames": 22,
        "scope": "Post-hoc DAVIS review. Windows chosen from feedback. 720p pre-encode RGB crops with 32 px margin, original ATB output cubic upsampled from 1024x576. No bokeh ground truth, no training or change to defaults.",
        "methods": "hq = existing K96 3DGS+VDA correction before video encoding. both = relax inner 6px track CoC clamp, disable matte. texture = relax both according to internal image texture. bounded adds a signed defocus and local pupil reach gate. No scene indices or labels in relaxation rule. Numerical settings chosen on these clips.",
        "metrics": "Equal frame means, gray units 0-255. edge = +/-2 px from input track, hp = gray minus its 3x3 mean. excess = mean positive part of hp_out - max(hp_input,0) in edge, narrow bright-detail proxy only. edge_mae vs input. interior_hp_error = mean abs hp change at 4 to 16 px inside. vs_hq on edge. temporal = average pairwise DIS-warped absolute change of (result - input) on valid source edges, independent of persistent detail, includes blur and scene motion.",
        "windows": scenes,
        "decision": "Bounded variant for human review only. Texture alone damages swan. Can reduce narrow edges while softening toes. Cannot certify naturalness, temporal stability or segment accuracy from these selected clips.",
        "artifacts": str(EDGE.relative_to(ROOT)),
    }
    put(ROOT / "03_实验记录/records/route3-ff-rim-2026-12-16.json", info)
    page = Path(__file__).with_suffix(".html").read_text()
    (web / "index.html").write_text(page.replace("__META__", json.dumps(meta, ensure_ascii=False)))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    main()
