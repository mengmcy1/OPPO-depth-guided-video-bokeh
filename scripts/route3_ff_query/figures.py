"""Reader-facing figures from stored measurements, with clip and scene units kept separate."""

import argparse
import subprocess

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import font_manager as fm
from matplotlib import pyplot as plt

from .inputs import DEST
from .stats import by_scene, read

INK = "#152c45"
DIM = "#496176"
GREEN = "#007968"
BLUE = "#4164bb"
PINK = "#c04b34"
GRID = "#dfe7ee"


def style():
    path = subprocess.check_output(["fc-match", "Noto Sans CJK SC", "--format=%{file}"], text=True)
    font = fm.FontProperties(fname=path)
    fm.fontManager.addfont(path)
    plt.rcParams.update(
        {
            "font.family": font.get_name(),
            "axes.edgecolor": GRID,
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": DIM,
            "ytick.color": DIM,
            "axes.unicode_minus": False,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "figure.dpi": 130,
        }
    )


def header(title, subtitle):
    fig = plt.figure(figsize=(12.6, 6.4))
    fig.text(0.065, 0.942, title, ha="left", va="top", fontsize=21, weight="bold")
    fig.text(0.065, 0.86, subtitle, ha="left", va="top", fontsize=13, color=DIM)
    return fig


def save(fig, name):
    folder = DEST / "figures"
    folder.mkdir(exist_ok=True)
    with (folder / (name + ".png")).open("xb") as f:
        fig.savefig(f, dpi=152, format="png", facecolor="white")
    plt.close(fig)


def scene_effect(key, a, b, region):
    data = read(DEST / "static" / key / "scores.json")["rows"]
    x, y = [by_scene(data, k, region) for k in [a, b]]
    assert list(x) == list(y)
    return np.array(
        [10 * np.log10(y[k][1] / x[k][1]) if x[k][0] > 0 and x[k][1] * y[k][1] > 0 else np.nan for k in x]
    )


def visibility():
    fig = header(
        "跨帧信息和高斯投影分别改善了哪些区域",
        "B 内部留出 30 场，目标帧 f030。每个点代表一个场景，同场景的两次训练用线相连。",
    )
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.08, right=0.964, bottom=0.18, top=0.696, wspace=0.19)
    for i, (ax, region, title) in enumerate(
        zip(
            axes,
            ["far", "edge"],
            ["加入跨帧 Query　·　远焦可恢复区", "高斯与独立训练的二维前投　·　轮廓区"],
            strict=True,
        )
    ):
        comps = [
            ("links", "coherent", "base" if i == 0 else "push_joint"),
            ("links17", "coherent17", "base17" if i == 0 else "push17"),
        ]
        x, y = [scene_effect(*pair, region) for pair in comps]
        ind = np.arange(len(x)) + 1
        delta = [
            read(DEST / "static" / k / "scores.json")["summary"][a][region]
            - read(DEST / "static" / k / "scores.json")["summary"][b][region]
            for k, a, b in comps
        ]
        ax.axhline(0, color=DIM, lw=1.0)
        ax.grid(axis="y", color=GRID, zorder=0)
        ax.vlines(ind, x, y, color="#b3c2cf", lw=1.6)
        for data, colour, n, overall in zip(
            [x, y], [GREEN, BLUE], ["种子 1217", "种子 17"], delta, strict=True
        ):
            ax.scatter(
                ind,
                data,
                s=37,
                c=colour,
                edgecolors="white",
                linewidths=0.65,
                zorder=4,
                label=f"{n}　合并 {overall:+.2f} dB",
            )
        ax.set_title(title, pad=15, loc="left")
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        ax.set_xlabel("场景序号")
        ax.set_xlim(0, 31)
        ax.set_ylabel("PSNR 差值（dB）")
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(-0.04, -0.32),
            ncol=2,
            handletextpad=0.1,
            columnspacing=0.8,
            fontsize=10.5,
        )
    save(fig, "visibility")


def proxy():
    path = DEST / "proxy/regional/primary"
    rows = [read(p) for p in sorted(path.glob("*.json"))]
    if len(rows) != 200:
        raise ValueError(len(rows))
    x, y = [np.array([r["scores"][k]["psnr"]["full"] for r in rows]) for k in ("ATB", "ordered")]
    keys = np.array([r["k"] for r in rows])
    fig = header(
        "给定离散视差时的同片比较",
        "200 段 × 25 帧，1024 × 576，按片计算 PSNR。参考图使用 sRGB 积分，颜色协议保持一致。",
    )
    ax = fig.add_axes([0.08, 0.145, 0.49, 0.61])
    ax.plot([30, 54], [30, 54], c=DIM, ls="--", lw=1.0, zorder=1)
    ax.set_xlim(34, 45)
    ax.set_ylim(30, 54)
    ax.set_xlabel("ATB（dB）")
    ax.set_ylabel("多层 Query + 高斯（dB）")
    ax.grid(color=GRID, zorder=0)
    for k, c in [(4, "#083f72"), (8, "#4c77cf"), (16, GREEN), (32, "#ce7328")]:
        m = keys == k
        ax.scatter(
            x[m], y[m], s=36, c=c, alpha=0.85, edgecolor="white", lw=0.5, zorder=3, label="K=" + str(k)
        )
    ax.legend(loc="lower right", ncol=2, fontsize=10, handletextpad=0.1)
    for n in np.flatnonzero(y < x):
        ax.annotate(
            rows[n]["id"][-3:], (x[n], y[n]), (6, -3), textcoords="offset points", fontsize=10, color=PINK
        )
    b = fig.add_axes([0.64, 0.16, 0.315, 0.585])
    b.axis("off")
    for i, (tag, v, extra) in enumerate(
        [
            ("片均 PSNR 差", f"{(y - x).mean():+.2f} dB", f"{y.mean():.2f} 对 {x.mean():.2f} dB"),
            ("逐片差值中位数", f"{np.median(y - x):+.2f} dB", f"{(y > x).sum()} / {len(rows)} 段高于 ATB"),
            ("例外", "054　068　106", "三段都保留在统计内"),
        ]
    ):
        z = 1 - 0.37 * i
        b.text(0, z, tag, va="top", color=DIM, fontsize=13)
        b.text(
            0,
            z - 0.084,
            v,
            va="top",
            color=GREEN if i < 2 else PINK,
            fontsize=22 if i < 2 else 19,
            weight="bold",
        )
        b.text(0, z - 0.216, extra, va="top", color=DIM, fontsize=12)
    save(fig, "proxy")


def prior():
    p = read(DEST / "statistics/sizes.json")
    speeds = p["timings"]
    table = p["quality"]["metrics"]
    fig = header(
        "深度先验的表现随虚化指令改变",
        "相同 27 段、主体掩码和 1024 × 576 成片。右图额外给出目标虚化半径，两图均为片均 PSNR。",
    )
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.17, right=0.966, bottom=0.15, top=0.713, wspace=0.12)
    mapping = {
        "vda": "VDA",
        "dpS": "Depth Pro 2 S",
        "dpB": "Depth Pro 2 B",
        "dpL": "Depth Pro 2 L",
        "dp": "Depth Pro 2 H+",
        "dp518": "H+ 缩小输入",
        "da3": "DA3 Nested",
        "da504": "DA3 Nested",
    }
    names = [k for k in mapping if k in speeds]
    for j, (key, ax) in enumerate(zip(["", "request-"], axes, strict=True)):
        ys = np.arange(len(names))
        scores = np.array([table[key + k]["mean"]["PSNR"] for k in names])
        lo = np.floor(scores.min()) - 0.3
        ax.barh(
            ys,
            scores - lo,
            left=lo,
            color=[INK if i == "vda" else GREEN if i == "dp" else "#a0b9cd" for i in names],
            height=0.56,
            zorder=3,
        )
        ax.set_xlim(lo, scores.max() + 1.18)
        ax.set_yticks(ys, [mapping[k] if j == 0 else "" for k in names])
        ax.invert_yaxis()
        ax.set_xlabel("PSNR（dB）")
        ax.set_title("固定强度档位 K = 16" if j == 0 else "指定目标虚化半径", pad=12, loc="left")
        ax.grid(axis="x", color=GRID, zorder=0)
        ax.tick_params(axis="y", length=0)
        for y, v in zip(ys, scores, strict=True):
            ax.text(v + 0.08, y, f"{v:.2f}", va="center", ha="left", fontsize=11)
    save(fig, "priors")


def prompts():
    import cv2

    from .davis import RUN, SOURCE

    shots = [
        ("blackswan", "天鹅"),
        ("libby", "隔栏奔跑"),
        ("parkour", "跑酷"),
        ("motocross-bumps", "越野摩托"),
        ("kite-surf", "风筝冲浪"),
        ("rollerblade", "轮滑"),
    ]
    fig = plt.figure(figsize=(13.0, 7.45))
    fig.text(0.045, 0.948, "自动选择主体时，第一帧选到了哪里", color=INK, size=21, weight="bold")
    fig.text(
        0.045,
        0.89,
        "DAVIS 50 段，在 VDA 深度上比较。上排为三个实拍例子，下排为三段新选点未命中的视频。",
        size=13,
        color=DIM,
    )
    legend = [
        (0.045, PINK, "×  仅深度与运动    30 / 50"),
        (0.338, GREEN, "○  加入图像特征    47 / 50"),
        (0.662, DIM, "白线为评价标注，仅用于复核"),
    ]
    for x, c, word in legend:
        fig.text(x, 0.836, word, size=13, color=c)
    for i, (name, title) in enumerate(shots):
        row, col = divmod(i, 3)
        folder = SOURCE / "eval" / name
        points = read(RUN / "clicks" / "vda" / (name + ".json"))["subject"]
        ax = fig.add_axes([0.045 + col * 0.308, 0.477 - 0.374 * row, 0.298, 0.33])
        a = cv2.resize(cv2.imread(str(folder / "rgb/00000.jpg")), (1280, 720), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(
            cv2.imread(str(folder / "mask/00000.png"), 0),
            (1280, 720),
            interpolation=cv2.INTER_NEAREST_EXACT,
        )
        ax.imshow(a[:, :, ::-1])
        ax.contour(mask, [127], colors=["white"], linewidths=0.65, alpha=0.88)
        for method, marker, c in [("motion", "x", "#ff9266"), ("joint", "o", "#36f1d1")]:
            x, y = points[method]
            for lw, color in [(4.0, INK), (2.25, c)]:
                ax.plot(
                    x,
                    y,
                    marker=marker,
                    mec=color,
                    mfc="none",
                    markersize=11,
                    markeredgewidth=lw,
                    linestyle="none",
                )
        ax.set_xlim(0, 1280)
        ax.set_ylim(720, 0)
        ax.set_axis_off()
        ax.text(0.00, -0.115, title, transform=ax.transAxes, size=12, color=INK)
    fig.text(
        0.045, 0.022, "点落在标注内只表示初始化成功，还要检查跟踪、焦点和离焦效果。", size=11, color=DIM
    )
    save(fig, "subject")


def behind():
    from route3_ff_optics.data import DATA, OUT

    from src.ff_gs_scene import LocalGS
    from src.ff_optical_gs import display

    fig = plt.figure(figsize=(12.5, 7.65))
    fig.text(0.055, 0.95, "遮挡背后的颜色来自哪里", size=21, weight="bold", color=INK)
    fig.text(
        0.055,
        0.896,
        "照亮区域为中心像素后方存在另一表面的位置。评价后用合成标签划区，其余区域压暗。",
        size=12,
        color=DIM,
    )
    for row, idx in enumerate([285, 203]):
        p = DEST / "lens" / str(idx)
        scene = read(p / "export.json")["scene"]
        frame = OUT / "batch" / scene
        image = np.load(frame / "x.npy")[:, :, :3]
        d = np.load(frame / "labels.npy").astype("f")
        m = (d[:, :, 0] > 0.98) & (d[:, :, 2] > 0) & (d[:, :, 2] < 0.97 * d[:, :, 1])
        rgb = []
        for name in ("base", "query"):
            plate = LocalGS.load(p / (name + ".npz"), device="cpu")
            rgb.append(display(plate.rear.texture).permute(1, 2, 0).numpy())
        with np.load(DATA / "units/training" / scene / "labels/f030-peeled-color.npz") as z:
            a = z["rgb_linear"].astype("f").clip(0, 1)
        truth = np.where(a < 0.0031308, 12.92 * a, 1.055 * a ** (1 / 2.4) - 0.055)
        fields = [image / 255.0, rgb[0], rgb[1], truth]
        for j, (x, title) in enumerate(
            zip(
                fields,
                ["输入帧", "原高斯背景层", "跨帧 Query 后的背景层", "剥离第一层后的参考颜色"],
                strict=True,
            )
        ):
            y = 0.51 - row * 0.39
            axis = fig.add_axes([0.05 + j * 0.229, y, 0.219, 0.326])
            if j:
                x = np.where(m[:, :, None], x, image / 255.0 * 0.32)
            axis.imshow(x.clip(0, 1))
            axis.set_axis_off()
            if not row:
                axis.set_title(title, size=12, color=INK, pad=6)
        fig.text(
            0.055,
            y - 0.036,
            "285  玩具架左右立柱后的墙面有部分恢复，动物轮廓仍有残留。"
            if row == 0
            else "203  大块前景仍留在背景层。远焦局部改善不能证明恢复了整块遮挡。",
            size=12,
            color=DIM,
        )
    fig.text(
        0.055,
        0.026,
        "两组均为 B 内部留出样例。图中为合成前的背景层，最终输出还受前景遮挡和光圈积分影响。",
        size=11,
        color=DIM,
    )
    save(fig, "plates")


def pressure():
    from .defocus import summary

    data = summary()
    plan = read(DEST / "more/plan.json")
    fig = header(
        "额外遮挡层对拉焦的影响",
        "48 段合成运动。左图每种场景 12 段，右图为渲染之前根据深度推算的离焦误差。",
    )
    left = fig.add_axes([0.09, 0.225, 0.375, 0.48])
    right = fig.add_axes([0.58, 0.225, 0.35, 0.48])
    left.set_title("加入运动 Query 后的轮廓增量", loc="left", pad=15, color=INK)
    right.set_title("各层的弥散圈半径误差", loc="left", pad=15, color=INK)
    labels = ["主体平移", "镜头横移", "近处细杆", "中间遮挡"]
    x = np.arange(len(labels))
    left.axhline(0, color=DIM, lw=0.9)
    for j, tag in enumerate(["translation", "pan", "front", "middle"]):
        subset = [
            read(DEST / "pulls/additional" / (v["code"] + ".json"))["scores"]["edge"]
            for v in plan
            if v["kind"] == tag
        ]
        y = np.array([v["mv"][0] - v["auto"][0] for v in subset])
        left.scatter(
            j + np.linspace(-0.18, 0.18, len(y)),
            y,
            s=24,
            facecolors="#87b4c6",
            edgecolors="#ffffff",
            lw=0.6,
            zorder=3,
        )
        left.plot([j - 0.3, j + 0.3], [y.mean()] * 2, color=GREEN, lw=3, zorder=4)
        left.text(j, max(y.max() + 0.28, 0.85), f"{y.mean():+.2f}", ha="center", color=GREEN, weight="bold")
    left.set_ylim(top=left.get_ylim()[1] + 0.6)
    left.set_xticks(x, labels)
    left.set_ylabel("PSNR 变化（dB）")
    left.grid(axis="y", color=GRID)
    right.grid(axis="y", color=GRID)
    for i, (key, legend, c) in enumerate(
        [("vda", "VDA", INK), ("dp", "DP2 H+", BLUE), ("dpL", "DP2 L", GREEN)]
    ):
        mean = [data[v]["pooled"][key]["mae_px"] for v in ("subject", "far", "front", "middle")]
        right.bar(x + (i - 1) * 0.23, mean, color=c, width=0.208, label=legend, zorder=3)
    right.set_xticks(x, ["主体", "远背景", "近处细杆", "中间遮挡"])
    right.set_ylabel("平均绝对误差（px）")
    right.set_ylim(0, 8.0)
    right.legend(loc="upper left", fontsize=10)
    fig.text(0.09, 0.094, "短线为片均增量，圆点为逐段结果。轮廓宽度 ±8 px。", color=DIM, fontsize=10)
    fig.text(0.58, 0.094, "按输入像素统计，排除各层交界的混合像素。", color=DIM, fontsize=10)
    save(fig, "pressure")


def swapping():
    from .stats import video_rows

    table = video_rows(["more", "large", "large-ATB"])
    fixed = video_rows(["fixed", "sizes", "request", "large-fixed", "fixed-atb"])
    fig = header(
        "更换深度先验对两种渲染器的影响",
        "每个点是一段视频，横纵轴均为从 VDA 换到 DP2 L 的全图 PSNR 变化。灰色虚线表示两种方法变化相同。",
    )
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.072, right=0.978, bottom=0.222, top=0.718, wspace=0.23)
    for j, (ax, title, source, a, b, c, d) in enumerate(
        [
            (axes[0], "27 段 · 固定 K", fixed, "ATB-dpL", "ATB", "dpL", "vda"),
            (
                axes[1],
                "27 段 · 指定半径",
                fixed,
                "ATB-request-dpL",
                "ATB-request-vda",
                "request-dpL",
                "request-vda",
            ),
            (axes[2], "48 段 · 连续拉焦", table, "ATB-dpL", "ATB-vda", "point-dpL-query", "mv"),
        ]
    ):
        keys = sorted(source[a])
        x, y = [
            np.array([source[top][k]["mean"]["PSNR"] - source[base][k]["mean"]["PSNR"] for k in keys])
            for top, base in [(a, b), (c, d)]
        ]
        pos = (x > 0) & (y > 0)
        neg = (x < 0) & (y < 0)
        other = ~(pos | neg)
        ax.set_title(title, fontsize=13, pad=12)
        limit = max(2, int(np.ceil(np.abs(x).max() * 1.05)))
        bound = int(np.ceil(np.abs(y).max() * 1.11))
        lo = min(-1.0, float(np.floor(y.min() * 1.14)))
        ax.set_xlim(-limit, limit)
        ax.set_ylim(lo, bound)
        ax.axhline(0, color=DIM, lw=0.8)
        ax.axvline(0, color=DIM, lw=0.8)
        ax.plot([-limit, limit], [-limit, limit], lw=0.7, color=DIM, linestyle="--")
        for name, mask, color in [
            ("共同提高", pos, GREEN),
            ("共同下降", neg, PINK),
            ("方向不同", other, BLUE),
        ]:
            ax.scatter(
                x[mask], y[mask], color=color, edgecolor="white", linewidth=0.6, s=39, zorder=2, label=name
            )
        if j == 2:
            for key, loc in [("take-46", (6, -1)), ("take-19", (6, 3)), ("take-20", (-14, 4))]:
                h = keys.index(key)
                ax.annotate(key[-2:], (x[h], y[h]), loc, textcoords="offset points", fontsize=9)
        ax.grid(color=GRID, alpha=0.75, zorder=0)
        ax.set_xlabel(f"ATB 变化（dB）　同向 {sum(pos | neg)}/{len(x)}", labelpad=8, fontsize=11)
        ax.tick_params(labelsize=10)
    axes[0].set_ylabel("本方法变化（dB）", labelpad=8)
    axes[0].legend(loc="upper left", fontsize=9, handlelength=0.9, labelspacing=0.4)
    fig.text(
        0.07,
        0.061,
        "左、中两图为固定跟焦的原版。右图为运动 Query。子图按数据范围采用不同刻度。",
        color=DIM,
        fontsize=11,
    )
    save(fig, "paired-priors")


def optical_pairs():
    from matplotlib.lines import Line2D

    d = read(DEST / "statistics/pupil.json")
    fig = header(
        "光圈一分为二，画面边界的误差如何变化",
        "左右分别对 8 个位置求平均，再合并左右两图的边界误差。每对点对应两次训练，横线是场景重采样 95% 区间。",
    )
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(top=0.71, left=0.155, right=0.965, bottom=0.197, wspace=0.25)
    tests = [
        ("跨帧相对单帧取色", ["local_joint", "local17"]),
        ("三维相对二维前投", ["push_joint", "push17"]),
        ("原方向相对两轴均分", ["coherent-round", "coherent17-round"]),
    ]
    levels = [(key, phase) for key in ("all", "thin") for phase in ("near", "middle", "far")]
    for col, (title, controls) in enumerate(tests):
        ax = axes[col]
        ax.axhspan(2.5, 5.65, fc="#f5f8fa", lw=0)
        ax.axvline(0, color=DIM, lw=0.9)
        ax.grid(axis="x", color=GRID)
        for idx, (group, focus) in enumerate(levels):
            for j, (test, ctrl, color) in enumerate(
                zip(("coherent", "coherent17"), controls, (BLUE, GREEN), strict=True)
            ):
                res = d[group]["pair"][focus][test + " minus " + ctrl]["halves_edge"]
                y = idx + (-0.118 if j == 0 else 0.118)
                lo, hi = res["ci"]
                ax.plot([lo, hi], [y, y], color=color, lw=1.5)
                ax.scatter(res["gain"], y, color=color, s=38, zorder=3, edgecolors="white", linewidths=0.6)
        ax.set_title(title, pad=10, fontsize=13)
        ax.set_xlabel("PSNR 增量（dB）")
        ax.set_yticks(np.arange(6))
        ax.set_yticklabels(
            ["30 场　近焦", "中间", "远焦", "细结构 6 场　近焦", "中间", "远焦"] if col == 0 else [""] * 6
        )
        ax.set_ylim(5.55, -0.55)
        ax.tick_params(axis="both", labelsize=11)
    fig.legend(
        handles=[
            Line2D([], [], marker="o", color=c, lw=0, label=t)
            for c, t in [(BLUE, "训练 1217"), (GREEN, "训练 17")]
        ],
        loc="lower left",
        bbox_to_anchor=(0.105, 0.017),
        ncol=2,
        fontsize=11,
    )
    fig.text(0.48, 0.047, "中间焦点为逆深度中点，f/1.0。两端为 f/1.4。", fontsize=11, color=DIM)
    save(fig, "off-axis")


def optical_crops():
    import cv2

    fig = plt.figure(figsize=(13, 8.92))
    fig.text(0.05, 0.971, "同一位置从光圈左侧和右侧观察", va="top", weight="bold", fontsize=20)
    fig.text(
        0.05,
        0.909,
        "远焦 f/1.4。逐场选择参考画面中左右颜色变化较大的 132 × 132 像素区域，所有方法用同一裁块。",
        va="top",
        color=DIM,
    )
    axes = fig.subplots(3, 5)
    fig.subplots_adjust(left=0.082, right=0.978, top=0.813, bottom=0.072, wspace=0.044, hspace=0.068)
    for j, num in enumerate(["091", "224", "285"]):
        file = next((DEST / "pupil/examples").glob("training-" + num + "-*.npz"))
        with np.load(file) as v:
            a = v["truth"][1].transpose(0, 2, 3, 1)
            b = v["coherent"][1].transpose(0, 2, 3, 1)
            x = v["input"].transpose(1, 2, 0).copy()
        change = np.mean(abs(a[1].astype("f") - a[2]), axis=-1)
        score = cv2.boxFilter(change, -1, (132, 132))
        valid = score[66:-65, 66:-65]
        top, left = np.unravel_index(valid.argmax(), valid.shape)
        cv2.rectangle(x, (int(left), int(top)), (int(left + 131), int(top + 131)), (251, 82, 28), 5)
        for col, img in enumerate([x, a[1], a[2], b[1], b[2]]):
            ax = axes[j, col]
            ax.imshow(img if col == 0 else img[top : top + 132, left : left + 132], interpolation="nearest")
            if col == 0:
                ax.text(
                    -0.06,
                    0.5,
                    num,
                    ha="right",
                    va="center",
                    transform=ax.transAxes,
                    color=INK,
                    fontsize=13,
                    weight="bold",
                )
            ax.set_axis_off()
    for ax, title in zip(
        axes[0], ["输入", "参考 · 左半", "参考 · 右半", "高斯 · 左半", "高斯 · 右半"], strict=True
    ):
        ax.set_title(title, fontsize=14, pad=8)
    fig.text(
        0.08,
        0.026,
        "橙色框标注取样位置。目标帧与表面预测固定，变化来自光圈中参与成像的位置。",
        fontsize=11,
        color=DIM,
    )
    save(fig, "opposite-crops")


def spatial_identity():
    """Separate a rough colour match from recovering the same surface."""
    import cv2
    import torch
    from route3_ff_optics.data import split

    from .identity import label_checks, sensors, target

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    examples = ("091", "224", "255")
    names = {n[9:12]: n for n in split()[1]}
    fig = plt.figure(figsize=(12.6, 9.2))
    fig.text(0.055, 0.975, "较近的颜色不一定来自同一背景位置", va="top", fontsize=20, weight="bold")
    fig.text(
        0.055,
        0.919,
        "30 场中选三场。百分数以各场被挡住的边界像素为分母，浅色区域不计分。",
        va="top",
        color=DIM,
    )
    axes = fig.subplots(len(examples), 4)
    fig.subplots_adjust(top=0.825, left=0.078, right=0.989, bottom=0.065, wspace=0.035, hspace=0.19)
    colors = np.array([[37, 55, 77], [214, 97, 56], [3, 139, 116]], "uint8")
    for j, key in enumerate(examples):
        name = names[key]
        for plen in [False, True]:
            inp, pkt, xy, _ = sensors(name, plen)
            index, checks, _, visible, *_ = label_checks(name, inp, pkt, xy, plen)
            p = DEST / ("identity-plane" if plen else "identity") / (name + ".json")
            record = read(p)
            yes = checks["two"].any(-1)
            assert yes.sum() == record["availability"]["two"]
            if not plen:
                ax = axes[j, 0]
                ax.imshow(inp[:, :, :3])
                ax.text(
                    -0.025,
                    0.5,
                    key,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=13,
                    color=INK,
                    weight="bold",
                )
                idx, _, _, color, _ = target(name)
                np.testing.assert_array_equal(idx, index)
                bg = inp[:, :, :3].astype("f") / 255 * 0.15 + 0.80
                bg[index] = color
                axes[j, 1].imshow(np.clip(bg, 0.0, 1.0))
                axes[j, 1].set_xlabel(f"颜色接近　{100 * checks['color'].any(-1).mean():.1f}%", labelpad=1)
            plate = (inp[:, :, :3] * 0.13 + 208).astype("uint8")
            plate[index] = colors[visible.any(-1).astype(int) + yes.astype(int)]
            ax = axes[j, 2 + int(plen)]
            ax.imshow(plate, interpolation="nearest")
            ax.set_xlabel(f"位置命中　{100 * yes.mean():.1f}%", labelpad=1)
    for i, title in enumerate(("输入画面", "剥离前景后的参考色", "当前八候选", "替换四个全局候选")):
        axes[0, i].set_title(title, fontsize=14, pad=10)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    for i, label in enumerate(
        ("四个来源都未看到", "来源看到，候选未命中", "同物体与深度，位置偏差 ≤ 2 px")
    ):
        fig.text([0.14, 0.384, 0.657][i], 0.012, "■  " + label, color=colors[i] / 255.0, fontsize=12)
    save(fig, "identity-map")


def real_pipeline():
    """One real exported scene with an explicit separation of estimation and replay."""
    import cv2

    from .natural_lens import ROOT as DEMO

    p = DEMO / "blackswan"
    cfg = read(p / "verified.json")
    fig = plt.figure(figsize=(14.3, 8.1))
    fig.text(0.046, 0.922, "一帧的高斯预测与两次改焦", weight="bold", fontsize=23)
    fig.text(
        0.046,
        0.863,
        f"DAVIS 天鹅第 {cfg['frame']} 帧。自动选主体，输出 1024 × 576。两次渲染读取同一份局部高斯文件。",
        color=DIM,
        fontsize=13,
    )
    axes = fig.subplots(2, 4)
    fig.subplots_adjust(top=0.777, bottom=0.098, left=0.045, right=0.956, wspace=0.045, hspace=0.5)
    for ax, label, path in zip(
        axes.flat,
        [
            "原片",
            "VDA 相对视差",
            "SAM 2.1 主体跟踪",
            "前层连续覆盖率",
            "后层颜色",
            "针孔重放",
            "主体对焦",
            "背景对焦",
        ],
        ["pin", "depth", "track", "opacity", "backing", "pin", "images/1-00", "images/1-16"],
        strict=True,
    ):
        im = cv2.imread(str(p / (path + ".png")))
        if im is None or im.shape != (576, 1024, 3):
            raise ValueError(path)
        ax.imshow(im[:, :, ::-1])
        ax.set_axis_off()
        ax.set_title(label, fontsize=13, pad=7)
    data = (
        ("跨帧候选", "4 个来源帧 · 8 个候选"),
        ("查询与回退", "8 维相似度 · 可保留当前帧"),
        ("分层高斯", f"{cfg['layers']} 层 · {cfg['gaussians']:,} 个高斯"),
        ("光圈积分", "32 个光圈位置 · 线性光"),
    )
    for j, (title, body) in enumerate(data):
        x = 0.154 + 0.230 * j
        fig.text(x, 0.502, title, color=GREEN, fontsize=15, weight="bold", ha="center")
        fig.text(x, 0.457, body, color=DIM, fontsize=12, ha="center")
        if j < 3:
            fig.text(x + 0.116, 0.48, "→", color=GREEN, fontsize=19, ha="center")
    fig.text(
        0.046,
        0.041,
        "后层图包含当前帧不可见区域的估计。改焦只重新投影与积分，固定帧不表示跨帧稳定性。",
        color=DIM,
        fontsize=12,
    )
    save(fig, "natural-scene")


def background_examples():
    import cv2
    from matplotlib.patches import Rectangle

    from src.ff_disparity import RADIUS

    fig = plt.figure(figsize=(13.2, 8.75))
    fig.text(0.054, 0.961, "主体跟踪准确，背景深度仍会改变比较结果", fontsize=20, weight="bold")
    fig.text(
        0.054,
        0.905,
        "自动 VDA，K16。分别取相对 ATB 全图提升和下降最大的片段。两组的合成背景都只有一个深度。",
        color=DIM,
    )
    axes = fig.subplots(4, 4, gridspec_kw={"height_ratios": [1, 0.74, 1, 0.74]})
    fig.subplots_adjust(top=0.805, left=0.098, right=0.962, bottom=0.084, hspace=0.06, wspace=0.037)
    for j, (key, frame, x, y) in enumerate([("take-29", 3, 640, 251), ("take-33", 23, 153, 360)]):
        area = DEST / "more" / key
        frame0 = frame - 1
        raw = cv2.imread(str(area / f"input/{frame:05}.png"))
        raw = cv2.resize(raw, (1024, 576), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        pictures = [
            raw,
            *[
                np.load(area / (n + ".npy"), mmap_mode="r")[frame0]
                for n in ("target", "ATB-cluster-vda", "cluster-vda-query")
            ],
        ]
        with np.load(area / "camera-cluster-vda.npz") as z:
            blur = abs(z["q"][frame0].astype("f") / 255 - z["focus"][frame0]) * (RADIUS * 0.8)
            blur = cv2.resize(blur, (1024, 576), interpolation=cv2.INTER_AREA)
        h, w = 152, 360
        for c, im in enumerate(pictures):
            top = axes[j * 2, c]
            bottom = axes[j * 2 + 1, c]
            top.imshow(im)
            top.set_axis_off()
            bottom.set_axis_off()
            if c == 0:
                top.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#f15b23", lw=1.6))
                top.text(
                    -0.06,
                    0.5,
                    key[-2:] + " 段\n第 " + str(frame) + " 帧",
                    fontweight="bold",
                    ha="right",
                    va="center",
                    color=INK,
                    transform=top.transAxes,
                )
                bottom.text(
                    -0.06,
                    0.5,
                    "名义半径",
                    ha="right",
                    va="center",
                    fontsize=11,
                    color=DIM,
                    transform=bottom.transAxes,
                )
                scale = bottom.imshow(blur, cmap="inferno", vmin=0, vmax=9.6, aspect="equal")
            else:
                bottom.imshow(im[y : y + h, x : x + w], interpolation="nearest")
        for line in axes[2 * j + 1]:
            line.set_anchor("N")
    for ax, title in zip(axes[0], ("原片", "独立合成参考", "ATB", "运动 Query"), strict=True):
        ax.set_title(title, pad=9, fontsize=14)
    cb = fig.colorbar(scale, cax=fig.add_axes([0.099, 0.045, 0.21, 0.012]), orientation="horizontal")
    cb.set_ticks([0, 3.2, 6.4, 9.6], labels=["0", "3.2", "6.4", "≥9.6 px"])
    cb.ax.tick_params(labelsize=10)
    fig.text(
        0.35,
        0.044,
        "左下为从预测视差与焦点换算的半径。其余三列下方为橙框内的同一区域。",
        fontsize=11,
        color=DIM,
    )
    save(fig, "lens-difference")


def measured_radius():
    """Optical settings are compared at the same positions on the same textures."""
    fit = read(DEST / "statistics/radius-given.json")["all"]
    sweep = read(DEST / "statistics/aperture-chart.json")
    level = sweep["chart"]["K"]
    fig = header(
        "同一指令下的实际虚化范围",
        "48 段，VDA 与给定首帧点。只看远离轮廓的纹理，用圆盘模板拟合对比度。点为片段中位数。",
    )
    panels = fig.subplots(1, 3)
    fig.subplots_adjust(top=0.71, left=0.082, right=0.967, bottom=0.203, wspace=0.28)
    for ax, (field, title) in zip(
        panels[:2], [("background", "背景内部"), ("subject", "主体内部")], strict=True
    ):
        keys = [field + "_" + str(j) for j in (3, 13, 23)]
        curves = [
            ("目标", INK, [fit[k]["expected"] for k in keys], "--", "_"),
            ("运动 Query", GREEN, [fit[k]["metrics"]["mv"]["median"][1] for k in keys], "-", "o"),
            ("ATB  K16", BLUE, [fit[k]["metrics"]["ATB-vda"]["median"][1] for k in keys], "-", "s"),
            (f"ATB  K{level}", PINK, [sweep["radius"][k]["median"] for k in keys], "-", "^"),
        ]
        for j, (label, colour, y, line, marker) in enumerate(curves):
            ax.plot(
                np.arange(3) + (j - 1.5) * 0.032,
                y,
                label=label,
                color=colour,
                linestyle=line,
                marker=marker,
                markersize=12 if not j else 6,
                lw=1.8,
                alpha=0.95,
            )
        ax.set_ylim(-0.28, 8)
        ax.set_xticks(range(3), ["3 · 近焦", "13 · 中间", "23 · 远焦"])
        ax.set_yticks([0, 1.6, 3.2, 4.8, 6.4, 8])
        ax.set_title(title, pad=11)
        ax.grid(axis="y", color=GRID)
    panels[0].set_ylabel("拟合半径（像素）")
    chart = sweep["chart"]["candidates"]
    ax = panels[2]
    x = sorted(map(int, chart))
    y = [chart[str(k)]["rmse"] for k in x]
    ax.plot(x, y, marker="o", lw=1.7, color=DIM)
    ax.scatter([level], [chart[str(level)]["rmse"]], color=PINK, s=82, zorder=4)
    ax.set_title("独立标定图的半径误差", pad=11)
    ax.set_xticks(x)
    ax.set_ylim(0, max(y) * 1.14)
    ax.set_xlabel("ATB 强度参数 K")
    ax.grid(axis="y", color=GRID)
    ax.annotate(
        f"K{level}",
        xy=(level, min(y)),
        xytext=(0, -22),
        textcoords="offset points",
        ha="center",
        color=PINK,
        weight="bold",
    )
    fig.legend(
        *panels[0].get_legend_handles_labels(),
        loc="lower left",
        bbox_to_anchor=(0.056, 0.02),
        ncol=4,
        fontsize=11,
    )
    fig.text(0.55, 0.05, "右图只用独立图样选一个 K，未逐段调整。", fontsize=11, color=DIM)
    save(fig, "effective-radius")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "figures",
        choices=[
            "visibility",
            "proxy",
            "prior",
            "subject",
            "plates",
            "pressure",
            "identity",
            "swapping",
            "off-axis",
            "opposite",
            "effective-radius",
            "background-examples",
            "natural-scene",
        ],
        nargs="+",
    )
    style()
    for k in p.parse_args().figures:
        {
            "visibility": visibility,
            "proxy": proxy,
            "prior": prior,
            "subject": prompts,
            "plates": behind,
            "pressure": pressure,
            "identity": spatial_identity,
            "swapping": swapping,
            "off-axis": optical_pairs,
            "opposite": optical_crops,
            "effective-radius": measured_radius,
            "background-examples": background_examples,
            "natural-scene": real_pipeline,
        }[k]()
