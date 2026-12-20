"""Paired offline review with a common, seekable frame for all four panes.

All numerical results are computed from the originally stored tensors or PNG
files, never from these lossy previews. A single WebP supplies the complete
comparison for a frame, so there is no video decoder or stream clock drift.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from route3_ff_motion.rack_atb import path_specs
from route3_ff_optics.data import OUT

from src.camvfx4d import read_rgb

from .cam import PATH, TIMES
from .davis import RUN, SOURCE
from .davis_score import BASE
from .inputs import DEST
from .planes import ARCHIVE, WORK
from .stats import read

ROOT = DEST / "review"
REAL = {"swan": "天鹅", "goat": "山羊", "libby": "隔栏奔跑", "dog": "跑犬"}
NOTE = {
    "swan": "比较颈部和头顶过渡，也注意主体变虚后水面的清晰程度。",
    "goat": "观察第 12、13 帧的石边，以及角下的山坡。运动和毛发会同时影响轮廓。",
    "libby": "观察第 27 帧前柱的亮度变化。原片已有运动模糊。",
    "dog": "对比身侧和小腿。原片本身有拖影，没有实拍光学真值。",
}
EXTRA = {"take-00": "平移", "take-01": "横移镜头", "take-02": "前景细杆", "take-03": "中间遮挡"}
GROUPS = (
    "real",
    "seed",
    "paired",
    "extra",
    "proxy",
    "failure",
    "geometry",
    "thin",
    "davis",
    "camvfx",
    "prior",
)


def load(x):
    return np.load(x, mmap_mode="r")


def input_frames(root, count):
    return [
        cv2.resize(
            cv2.imread(str(root / f"input/{j + 1:05}.png")), (1024, 576), interpolation=cv2.INTER_AREA
        )[:, :, ::-1]
        for j in range(count)
    ]


def info(group, slug, title, labels, note, sensor, start=0, per_frame=None):
    spec = {
        "group": group,
        "slug": slug,
        "title": title,
        "labels": labels,
        "note": note,
        "sensor": sensor,
        "start": start,
    }
    if per_frame is not None:
        spec["info"] = per_frame
    return spec


def cases(kind):
    if kind == "seed":
        panels = [[], [], [], []]
        for col, version in enumerate(("automatic", "semantic")):
            folder = DEST / "verify" / version
            meta = read(folder / "run.json")
            with np.load(folder / "controls.npz", allow_pickle=False) as archive:
                masks = archive["masks"]
            px, py = [round(v * 0.8) for v in meta["click"]]
            for j, mask in enumerate(masks):
                raw = cv2.imread(str(folder / f"take-01/{j:05}.png"))
                photo = cv2.imread(str(folder / f"take-00/{j:05}.png"))
                surface = cv2.resize(
                    mask.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT
                )
                contour = cv2.findContours(surface, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                cv2.drawContours(raw, contour, -1, (65, 227, 201), 2)
                if not j:
                    cv2.drawMarker(raw, (px, py), (10, 108, 255), cv2.MARKER_CROSS, 24, 4)
                panels[col].append(raw[:, :, ::-1])
                panels[col + 2].append(photo[:, :, ::-1])
        yield (
            info(
                "自动主体",
                "automatic-swan",
                "天鹅与倒影",
                ["旧选点和跟踪", "图像特征与运动联合选点", "旧选点拉焦", "新选点拉焦"],
                "DP2 S，从原视频开始，无人工提示。左上选中了倒影。新规则抓住了身躯，再用同一网络拉焦。此处截取 25 帧。",
                "1280 × 720 输入，1024 × 576 输出",
            ),
            panels,
        )
    elif kind in ("real", "prior"):
        for k, title in REAL.items():
            root, _, _, _, focus, t, _ = path_specs(k, "profile")
            folder = DEST / "real-rack" / k
            base = load(folder / "auto.npy")
            if kind == "real":
                atb = load(OUT / "real-atb" / (k + ".npy"))
                np.testing.assert_allclose(
                    read(OUT / "real-atb" / (k + ".json"))["focus"], focus, rtol=0, atol=1.0e-8
                )
                own = load(folder / "mv.npy")
                methods = [atb, base, own]
                cols = ["原片", "ATB", "原拉焦版", "运动 Query"]
                group = "实拍拉焦"
                note = NOTE[k]
            else:
                methods = [base, load(folder / "auto-dp.npy"), load(folder / "light.npy")]
                cols = ["原片", "原拉焦版 · VDA", "原拉焦版 · Depth Pro 2", "多层 Query · VDA"]
                group = "实拍先验"
                note = "同一主体跟踪和拉焦指令。比较结构起伏与前后层交界。没有实拍光学真值。"
            meta = info(
                group,
                kind + "-" + k,
                title,
                cols,
                note,
                "1280 × 720 输入，1024 × 576 输出",
                per_frame=[f"近焦 → 远焦  {round(i * 100)}%" for i in t],
            )
            yield meta, [input_frames(root, len(base)), *methods]
    elif kind == "pupil":
        labels = ["近焦  f/1.4", "中间  f/1.0", "远焦  f/1.4"]
        offsets = ["左侧 8 点", "合并 16 点", "右侧 8 点"]
        for number in ["091", "061", "224", "255", "285"]:
            path = next((DEST / "pupil/examples").glob("training-" + number + "-*.npz"))
            with np.load(path) as pack:
                rgb = pack["input"].transpose(1, 2, 0)
                views = [[rgb] * 9]
                for mode in ("truth", "push_joint", "coherent"):
                    x = pack[mode].transpose(0, 1, 3, 4, 2)
                    views.append([x[q, j] for q in (0, 2, 1) for j in (1, 0, 2)])
            yield (
                info(
                    "左右光圈",
                    "pupil-" + number,
                    number + " · 光圈两侧",
                    ["输入", "Cycles 独立渲染", "二维前投 · 独立训练", "三维高斯 · 同一查询架构"],
                    "同一时刻，固定各自的表面预测。左右是按虚拟光圈位置分组，未使用真实双像素传感器。滑条第 4 至 6 格使用训练时没有的中间焦点与光圈。",
                    "512 × 512，B 训练分区内部留出",
                    per_frame=[a + "　" + b for a in labels for b in offsets],
                ),
                views,
            )
    elif kind == "real-matched":
        from .davis import rgb_only

        shared = read(DEST / "statistics/davis-matched.json")["clips"]
        examples = {
            "blackswan": "天鹅",
            "goat": "山羊",
            "dog": "跑犬",
            "libby": "隔栏奔跑",
        }
        for name, title in examples.items():
            row = shared[name]
            baseline = "cluster" if row["track"] == "cluster" else "automatic"
            clip = rgb_only(name)
            h, w = clip[0].shape[:2]
            views = [[cv2.resize(x, (1024, 576), interpolation=cv2.INTER_LINEAR)[:, :, ::-1] for x in clip]]
            for arm in ["autoATB", "autoRack", "autoQuery", baseline, "autoPush"]:
                frames = RUN / "renders" / arm / name
                views.append([cv2.imread(str(frames / f"{j:05}.png"))[:, :, ::-1] for j in range(25)])
            ref = row["methods"]["autoATB"]["VEPI_public_mp4"]
            gs = row["methods"]["autoQuery"]["VEPI_public_mp4"]
            case = info(
                "实拍同控制",
                "real-matched-" + name,
                title,
                [
                    "原片",
                    "ATB",
                    "关 Query · 高斯",
                    "开 Query · 高斯",
                    "原固定跟焦版",
                    "运动 Query · 二维前投",
                ],
                f"共用自动 VDA 视差和跟踪焦点，K16。VEPI 为 ATB {ref:.4f}、跨帧高斯 {gs:.4f}。另看背景是否足够虚化。实拍无虚化真值。",
                f"{w} × {h} 原片，1024 × 576 输出，DAVIS 25 帧",
            )
            case["options"] = [
                "高斯 · Query 开关",
                "固定跟焦版与二维",
                "高斯与二维",
                "两个基础版本",
                "四个本地版本",
            ]
            yield case, views
    elif kind == "calibrated":
        strength = read(DEST / "aperture-chart/choice.json")["K"]
        if strength == 16:
            raise ValueError("The chart selected nominal K, use the original comparison.")
        controls = read(DEST / "more/plan.json")
        for code, label in {**EXTRA, "take-19": "黑熊", "take-46": "鹿和前杆"}.items():
            folder = DEST / "more" / code
            pos = next(r["t"] for r in controls if r["code"] == code)
            case = info(
                "光圈强度",
                "calibrated-" + code,
                code[-2:] + " · " + label,
                [
                    "输入",
                    "快门与光圈参考",
                    f"ATB · 独立标定 K{strength}",
                    "运动 Query",
                    "ATB · 原始 K16",
                    "原拉焦版",
                ],
                "使用同一首帧点、VDA 深度与焦点。标定只改变 ATB 强度，所有片段共用一个标定值。观察背景纹理、主体外侧与前方遮挡物。",
                "1280 × 720 输入，1024 × 576 输出",
                per_frame=[f"向远处移焦　{100 * v:.0f}%" for v in pos],
            )
            case["options"] = [
                "标定强度与 Query",
                "默认强度与原版",
                "原版与 Query",
                "ATB 两档强度",
                "四种成片",
            ]
            views = [input_frames(folder, 25)]
            views.extend(
                load(folder / (tag + ".npy"))
                for tag in ["target", "ATB-chart-vda", "mv", "ATB-vda", "auto"]
            )
            yield case, views
    elif kind in ("matched", "automatic-match"):
        automatic_subject = kind == "automatic-match"
        from .metrics import DATA, load_fixed, result

        choices = {**EXTRA, "take-19": "黑熊与窗口接缝", "take-46": "鹿和前杆"}
        if automatic_subject:
            choices.update({"take-29": "羊驼与雪山", "take-33": "狮子与招牌"})
        for code, label in choices.items():
            folder = DEST / "more" / code
            t = next(r["t"] for r in read(DEST / "more/plan.json") if r["code"] == code)
            note = "从近到远移焦，第 5 至 21 帧。"
            if code == "take-19":
                note += "观察第 13、14 帧。此页为原始 L，未做窗口尺度对齐。"
            if code == "take-46":
                note += "远处天空被误认为前景，单独调整尺度无法修正。"
            assets = [input_frames(folder, 25), load(folder / "target.npy")]
            arms = ["ATB-vda", "mv", "ATB-dpL", "point-dpL-query"]
            if automatic_subject:
                arms = ["ATB-cluster-vda", "cluster-vda-query", "ATB-cluster-dpL", "cluster-dpL-query"]
                note = "从 RGB 自动选主体。同一深度下两种渲染器共用视差、焦点与强度。"
                if code == "take-33":
                    note += " 远焦时注意招牌的文字。参考背景只有一个平面，预测深度把招牌和门板拆开了。"
                if code == "take-29":
                    note += " 近焦时比较雪山和树木的模糊范围。主体下方的裁切边在原片中已经存在。"
            for key in arms:
                assets.append(load(folder / (key + ".npy")))
            yield (
                info(
                    "自动选主体" if automatic_subject else "连续拉焦",
                    ("auto-compare-" if automatic_subject else "prior-compare-") + code,
                    code[-2:] + " · " + label,
                    [
                        "输入",
                        "快门与光圈参考",
                        "ATB · VDA",
                        "运动 Query · VDA",
                        "ATB · DP2 L",
                        "运动 Query · DP2 L",
                    ],
                    note + " 切换下拉框时保留当前帧和放大位置。",
                    "1280 × 720 输入，1024 × 576 输出",
                    start={"take-19": 12, "take-33": 22, "take-29": 2}.get(code, 0),
                    per_frame=[f"向远处移焦　{100 * v:.0f}%" for v in t],
                ),
                assets,
            )
        if automatic_subject:
            return
        for code in ["sequence-00", "sequence-13", "tilt-10"]:
            folder = DEST / "fixed" / code
            raw = DATA / ("tilt" if code.startswith("tilt") else "movies") / code
            reference = load_fixed(code)[0]
            inputs = input_frames(raw, 11)
            for option in ["", "request-"]:
                group = "指定半径" if option else "固定 K"
                arms = [prefix + option + k for k in ["vda", "dpL"] for prefix in ["ATB-", ""]]
                data = [read(folder / (option + k + ".json")) for k in ["vda", "dpL"]]
                explanation = (
                    f"参考给出背景半径 {data[0]['request']:.0f} px。"
                    if option
                    else "两种深度均使用 K = 16。"
                )
                explanation += (
                    f" VDA 与 L 的实际 K 分别为 {data[0]['k']}、{data[1]['k']}。焦点按各自视差计算。"
                )
                yield (
                    info(
                        group,
                        "prior-compare-" + option + code,
                        code,
                        ["输入", "固定焦点参考", "ATB · VDA", "原版 · VDA", "ATB · DP2 L", "原版 · DP2 L"],
                        explanation,
                        "1280 × 720 输入，1024 × 576 输出",
                    ),
                    [
                        inputs,
                        reference,
                        *[result("fixed", code, "ATB" if k == "ATB-vda" else k) for k in arms],
                    ],
                )
    elif kind in ("paired", "extra"):
        selected = (
            EXTRA
            if kind == "paired"
            else {
                "take-33": "文字背景与狮子",
                "take-34": "黄花与前杆",
                "take-35": "中间层遮挡",
                "take-28": "移动大象",
            }
        )
        for k, title in selected.items():
            root = DEST / "more" / k
            t = next(r["t"] for r in read(DEST / "more" / "plan.json") if r["code"] == k)
            m = info(
                "合成运动" if kind == "paired" else "运动难例",
                k,
                title,
                ["输入", "联合光圈与快门参考", "ATB", "运动 Query"],
                "新增压力样本。第 5 至 21 帧拉焦，部分动物素材边缘有裁切。两种方法使用相同的 VDA 控制。"
                if kind == "paired"
                else ("按成片结果选取。前 3 段的片均 PSNR 低于 ATB。大象为相反例子。注意人工裁边。"),
                "1280 × 720 输入，1024 × 576 输出",
                per_frame=[f"近焦 → 远焦  {round(v * 100)}%" for v in t],
            )
            yield (
                m,
                [
                    input_frames(root, 25),
                    load(root / "target.npy"),
                    load(root / "ATB-vda.npy"),
                    load(root / "mv.npy"),
                ],
            )
    elif kind in ("proxy", "failure"):
        for n, z in [(0, 0), (6, 0)] if kind == "proxy" else [(54, 15), (68, 24), (106, 15)]:
            name = f"repro_{n:03}"
            root = ARCHIVE / name
            f = WORK / "renders" / name

            def sequence(layer, root=root):
                return [cv2.imread(str(root / layer / f"{i:05}.png"))[:, :, ::-1] for i in range(25)]

            output = load(f / "ordered.npy")
            if kind == "proxy":
                pictures = [
                    sequence("rgb"),
                    sequence("gt_mpib_public_srgb"),
                    sequence("pred_any2bokeh"),
                    output,
                ]
                labels = ["输入", "光线追踪参考", "ATB", "多层 Query + GS"]
                text = "旧代理集使用给定的离散视差。主体与背景均来自合成图层，参考图在 sRGB 中积分。"
                group = "给定视差"
            else:
                pictures = [
                    sequence("rgb"),
                    sequence("gt_mpib_public_srgb"),
                    output,
                    load(f / "ordered-preserve.npy"),
                ]
                labels = ["输入", "光线追踪参考", "原多层模型", "保留遮挡色"]
                text = (
                    "原模型落后 ATB 的案例。"
                    + {
                        54: "观察黑衣下沿和右边的亮底。",
                        68: "观察斑马条纹下方与画幅边缘。",
                        106: "熊身后的颜色与占据范围都存在误差。",
                    }[n]
                )
                group = "案例复盘"
            strength = read(f / "ordered.json")["strength"]
            yield info(group, name, name, labels, text, f"1024 × 576，K = {strength}", start=z), pictures
    elif kind in ("geometry", "thin"):
        subjects = [(285, "玩具架"), (203, "墨滴"), (152, "多层遮挡"), (121, "色块交界")]
        if kind == "thin":
            subjects = [(91, "金属方格"), (81, "粉色细杆"), (111, "白色线束"), (71, "绿色网格")]
        for i, title in subjects:
            views = next((DEST / "static" / "fair" / "views").glob(f"training-{i:03}-*"))
            src = OUT / "batch" / views.name
            codes = [0, 1, 2, 3]
            ref = load(src / "optics.npy").reshape(512, 512, 4, 3).transpose(2, 0, 1, 3)
            frames = [ref[codes]] + [
                load(views / (arm + ".npy"))[codes].transpose(0, 2, 3, 1)
                for arm in ("base", "coherent", "push_joint")
            ]
            text = "同一时刻的四个镜头设置。前两幅为近焦，后两幅为远焦。二维前投使用相同类型的取色网络并独立训练。"
            meta = info(
                "细结构" if kind == "thin" else "遮挡消融",
                f"holdout-{i}",
                title,
                ["Cycles 参考", "原高斯", "高斯 + Query", "二维前投 + Query"],
                text,
                "512 × 512，B 内部留出",
                start=2,
                per_frame=["近焦 f/1.4", "近焦 f/2", "远焦 f/1.4", "远焦 f/2"],
            )
            yield meta, frames
    elif kind == "davis":
        for name, title in [("car-turn", "汽车转弯"), ("boat", "行船"), ("parkour", "跑酷")]:
            raw = [
                cv2.resize(
                    cv2.imread(str(SOURCE / f"eval/{name}/rgb/{j:05}.jpg")),
                    (1024, 576),
                    interpolation=cv2.INTER_LINEAR,
                )[:, :, ::-1]
                for j in range(25)
            ]
            methods = [
                [cv2.imread(str(folder / name / f"{j:05}.png"))[:, :, ::-1] for j in range(25)]
                for folder in (BASE / "predictions", RUN / "renders/legacy", RUN / "renders/guided")
            ]
            caption = (
                "同一视差和对焦距离。运动辅助只改变初始化位置，第一帧可能选错主体，边缘分数不代表虚化强度。"
            )
            yield (
                info(
                    "DAVIS 选点",
                    "davis-" + name,
                    title,
                    ["原片", "ATB", "中心与焦点选点", "运动辅助选点"],
                    caption,
                    "统一输出 1024 × 576",
                ),
                [raw, *methods],
            )
    elif kind == "points":
        protected = read(DEST / "guard-davis.json")
        for name, title in [
            ("dog-agility", "越障犬"),
            ("bus", "大巴"),
            ("motocross-bumps", "越野摩托"),
            ("swing", "秋千"),
            ("blackswan", "黑天鹅"),
            ("goat", "山羊"),
        ]:
            src = SOURCE / "eval" / name / "rgb"
            raw = [
                cv2.resize(
                    cv2.imread(str(src / f"{j:05}.jpg")), (1024, 576), interpolation=cv2.INTER_LINEAR
                )[:, :, ::-1]
                for j in range(25)
            ]
            methods = [
                [cv2.imread(str(folder / name / f"{j:05}.png"))[:, :, ::-1] for j in range(25)]
                for folder in (BASE / "predictions", RUN / "renders/automatic", RUN / "renders/cluster")
            ]
            reminder = (
                "启用保护时保留多点。" if protected[name]["use_expanded"] else "启用保护时回退到单点。"
            )
            text = (
                "原片用于定位主体。ATB 使用给定视差与焦点。C、D 在同一 VDA 估深上各自按跟踪结果选焦。"
                + reminder
            )
            yield (
                info(
                    "实拍选点",
                    "multi-" + name,
                    title,
                    ["原片", "ATB · 给定控制", "自动单点", "自动多点"],
                    text,
                    "25 帧，统一成片 1024 × 576",
                ),
                [raw, *methods],
            )
    elif kind == "window":
        for j, title in [(19, "黑熊与中间层"), (46, "鹿和前杆"), (12, "相邻窗口差异"), (41, "横移镜头")]:
            code = f"take-{j:02}"
            path = DEST / "more" / code
            text = "近焦到远焦，共用同一个首帧点。请检查第 12 到 17 帧。"
            k = read(path / "dpStable.json")["ratio"]
            seq = [
                input_frames(path, 25),
                *[load(path / (arm + ".npy")) for arm in ("mv", "point-dpL-query", "point-dpStable-query")],
            ]
            yield (
                info(
                    "深度窗口",
                    "scale-" + code,
                    title,
                    ["输入", "VDA", "DP2 L", "DP2 L · 两窗对齐"],
                    text + f"第二窗倍率 {k:.3f}。",
                    "1280 × 720 输入，1024 × 576 输出",
                    start=11,
                ),
                seq,
            )
    elif kind == "rav":
        for j in (4, 6, 3, 0):
            code = f"repro_{j:03}"
            root = ARCHIVE / code
            frames = [
                [cv2.imread(str(root / s / f"{i:05}.png"))[:, :, ::-1] for i in range(25)]
                for s in ("rgb", "pred_any2bokeh")
            ]
            out = WORK / "renders" / code
            versions = sorted(out.glob("rav-d*.npy"))
            if not versions:
                raise FileNotFoundError(code)
            path = versions[0]
            k = read(path.with_suffix(".json"))["coc"]
            note = "四段先导试验。视差、焦点及名义强度相同。RAV 仅运行重新虚化阶段，各模型到物理光圈的映射不同。"
            yield (
                info(
                    "扩散模型对照",
                    "pilot-" + code,
                    code,
                    ["输入", "ATB", "RAV · VBR", "多层 Query + GS"],
                    note,
                    f"1024 × 576，K = {k:g}",
                ),
                [*frames, load(path), load(out / "ordered.npy")],
            )
    elif kind == "camvfx":
        for scene, v, title in [("plant", 0, "绿植"), ("cat", 16, "猫")]:
            dest = DEST / "camvfx" / f"{scene}-{v:02}" / "render-32"
            rgb = [
                [
                    np.rint(255 * read_rgb(PATH / scene / side / str(v) / f"{t:06}.png")).astype("uint8")
                    for t in TIMES
                ]
                for side in ("pinhole", "dof")
            ]
            m = info(
                "固定相机",
                f"{scene}-{v}",
                title,
                ["针孔输入", "光圈参考", "单深度反投", "双层高斯 + Query"],
                "三个机位中选一个展示。各帧是稀疏采样时刻，使用标注光圈和焦距以及 Depth Pro 2 预测深度。",
                "512 × 512，f/0.5",
                per_frame=[f"原第 {i} 帧" for i in TIMES],
            )
            yield m, [*rgb, load(dest / "depth_pull.npy"), load(dest / "reader.npy")]


def encode(path, images):
    img = np.ascontiguousarray(
        np.vstack([np.hstack(images[i : i + 2]) for i in range(0, len(images), 2)])[:, :, ::-1]
    )
    if not path.is_file():
        ok, buf = cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, 92])
        if not ok:
            raise OSError(path)
        with path.open("xb") as f:
            f.write(buf)
    d = cv2.imread(str(path))
    if d is None or d.shape != img.shape:
        raise ValueError(path)
    return path.stat().st_size


def save_group(kind, workers):
    meta = []
    for case, images in cases(kind):
        case["count"] = len(images[0])
        if (
            len(images) not in (4, 6)
            or len(images) != len(case["labels"])
            or not all(len(t) == case["count"] for t in images)
        ):
            raise ValueError(case)
        folder = ROOT / case["slug"]
        folder.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(workers) as pool:
            jobs = [
                pool.submit(encode, folder / f"{i:03}.webp", views)
                for i, views in enumerate(zip(*images, strict=True))
            ]
            sizes = [work.result() for work in jobs]
        print(case["slug"], case["count"], sum(sizes), flush=True)
        meta.append(case)
    f = ROOT / (kind + ".json")
    if f.is_file():
        if read(f) != meta:
            raise ValueError(f)
    else:
        with f.open("x") as out:
            json.dump(meta, out, ensure_ascii=False, indent=2)


def inline_frame(url):
    import base64

    image = cv2.imread(str(ROOT / url))
    if image is None:
        raise FileNotFoundError(url)
    h, w = image.shape[:2]
    if w > 1280:
        image = cv2.resize(image, (1280, 2 * round(h * 640 / w)), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".webp", image, [cv2.IMWRITE_WEBP_QUALITY, 85])
    if not ok:
        raise ValueError(url)
    return url, "data:image/webp;base64," + base64.b64encode(encoded).decode("ascii")


def write_page(parts, filename, inline=False, select=None):
    clips = [q for part in parts for q in read(ROOT / (part + ".json"))]
    if select is not None:
        available = {q["slug"]: q for q in clips}
        if len(select) != len(set(select)) or not set(select).issubset(available):
            raise ValueError("Each selected preview must have been exported exactly once")
        clips = [available[key] for key in select]
    for c in clips:
        if c["slug"].startswith("holdout-"):
            c["note"] = "同一时刻的四种镜头设置。滑条第 1、2 格为近焦，第 3、4 格为远焦。二维前投独立训练。"
    if not clips:
        raise ValueError("No comparison clips found")
    doc = Path(__file__).with_name("review.html").read_text()
    payload = json.dumps(clips, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    images = None
    if inline:
        urls = [f"{s['slug']}/{j:03}.webp" for s in clips for j in range(s["count"])]
        with ThreadPoolExecutor(5) as pool:
            images = dict(pool.map(inline_frame, urls))
        doc = doc.replace("开发集实验", "开发集实验 · 缩小预览")
    with (ROOT / filename).open("x") as f:
        f.write(
            doc.replace("__CLIPS__", payload).replace(
                "__EMBEDDED__", json.dumps(images, separators=(",", ":"))
            )
        )
    print(len(clips), sum(c["count"] for c in clips))


def movie(parts, filename):
    """Create a short synchronous 2×2 h264 viewing copy directly from the sources."""
    import subprocess

    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    cfg = subprocess.check_output(
        ["fc-match", "Noto Sans CJK SC:style=Regular", "--format=%{file}|%{index}"], text=True
    )
    path, index = cfg.rsplit("|", 1)
    font = ImageFont.truetype(path, 23, index=int(index))
    sub = ImageFont.truetype(path, 19, index=int(index))
    bg = (12, 20, 26)
    hi = (139, 225, 207)
    white = (234, 242, 245)
    dest = DEST / filename
    if dest.exists():
        raise FileExistsError(dest)
    fps = 12
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-s",
        "1536x984",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-preset",
        "fast",
        "-threads",
        "5",
        "-g",
        "12",
        "-movflags",
        "+faststart",
        "-n",
        str(dest),
    ]
    count = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        try:
            for part in parts:
                for case, images in cases(part):
                    n = len(images[0])
                    for i, views in enumerate(zip(*images, strict=True)):
                        board = Image.new("RGB", (1536, 984), bg)
                        draw = ImageDraw.Draw(board)
                        draw.text(
                            (14, 20),
                            case["title"] + "  /  " + case["group"],
                            font=font,
                            fill=hi,
                            anchor="lm",
                        )
                        label = (
                            case["info"][i] + "     " if case.get("info") else ""
                        ) + f"{i + 1:02d} / {n:02d}"
                        draw.text((1522, 20), label, font=sub, fill=white, anchor="rm")
                        draw.rectangle((0, 40, 1536, 42), fill=(49, 64, 77))
                        draw.rectangle((0, 40, round(1536 * (i + 1) / n), 42), fill=hi)
                        for j, (view, title) in enumerate(zip(views, case["labels"], strict=True)):
                            x = (j % 2) * 768
                            y = 44 + (j // 2) * 470
                            draw.text((x + 14, y + 18), "ABCD"[j], font=sub, fill=hi, anchor="lm")
                            draw.text((x + 44, y + 18), title, font=sub, fill=white, anchor="lm")
                            h, w = view.shape[:2]
                            if w / h < 16 / 9:
                                width = round(432 * w / h)
                                im = cv2.resize(view, (width, 432), interpolation=cv2.INTER_AREA)
                            else:
                                im = cv2.resize(view, (768, 432), interpolation=cv2.INTER_AREA)
                            board.paste(Image.fromarray(im), (x + (768 - im.shape[1]) // 2, y + 38))
                        proc.stdin.write(board.tobytes())
                        count += 1
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")
    test = cv2.VideoCapture(str(dest))
    total = 0
    try:
        while True:
            present, frame = test.read()
            if not present:
                break
            if frame.shape != (984, 1536, 3):
                raise ValueError(frame.shape)
            total += 1
    finally:
        test.release()
    if total != count:
        raise ValueError((count, total))
    print("decoded", total, "frames", dest.stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "parts",
        nargs="+",
        choices=[
            *GROUPS,
            "points",
            "window",
            "rav",
            "matched",
            "pupil",
            "automatic-match",
            "calibrated",
            "real-matched",
            "all",
        ],
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--inline", action="store_true", help="Embed all thumbnails for a single-file contact sheet"
    )
    p.add_argument("--movie", help="Write an MP4 comparison copy into the results directory")
    p.add_argument("--page", help="Write the web player from previously exported groups")
    p.add_argument("--select", nargs="+", help="Include only these clip slugs in the player")
    args = p.parse_args()
    if args.select and (not args.page or args.movie):
        p.error("Selection is only supported for a web page")
    cv2.setNumThreads(1)
    batch = GROUPS if args.parts == ["all"] else args.parts
    t0 = time.monotonic()
    if args.movie:
        if any(x in batch for x in ("matched", "pupil", "automatic-match", "calibrated", "real-matched")):
            p.error("Matched depth controls need the interactive page.")
        movie(batch, args.movie)
    elif args.page:
        write_page(batch, args.page, args.inline, args.select)
    else:
        for kind in batch:
            save_group(kind, args.workers)
    print(round(time.monotonic() - t0, 2))
