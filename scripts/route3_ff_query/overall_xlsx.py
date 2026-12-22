"""Build the presentation workbook from the archived aggregate and exact clip rows."""

import argparse
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.page import PageMargins

from .stats import read

PRIORS = {"vda": "VDA", "dpL": "DP2 L"}
TITLES = {
    "ATB": "ATB",
    "previous": "上版",
    "step": "通用修正",
    "latest": "含绕杆专项",
    "cover": "运动遮挡",
    "query": "初版 Query",
    "no_query": "关闭 Query",
}
KINDS = {"front": "前遮挡", "middle": "中间遮挡", "pan": "平移相机", "translation": "主体平移"}
SYN = ["PSNR", "full", "boundary", "visible", "core", "SSIM", "LPIPS", "RM", "FD"]
SHEAD = [
    "片均 PSNR ↑",
    "合并 PSNR ↑",
    "轮廓 ↑",
    "可露出区 ↑",
    "主体内部 ↑",
    "SSIM ↑",
    "LPIPS ↓",
    "RM ↓",
    "FD ↓",
]
RKEYS = [
    "VEPI_public_mp4",
    "VEPI_png",
    "boundary_change",
    "core_texture",
    "exterior_texture",
    "exterior_change",
]
RHEAD = ["VEPI 视频 ↑", "VEPI PNG ↑", "边界残差 ↓", "主体纹理比", "远景纹理比", "远景残差 ↓"]
CLR = "17413F"
TEAL = "067563"


def sheet(book, title, subtitle, head, widths, body, *, digits=4, freeze=2, wrap=False):
    ws = book.create_sheet(title)
    ws.sheet_view.showGridLines = False
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.page_margins = PageMargins(left=0.25, right=0.25, top=0.5, bottom=0.5, header=0.25, footer=0.25)
    ws.sheet_properties.tabColor = TEAL
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    last = get_column_letter(len(head))
    assert len(widths) == len(head)
    for i, text in [(1, title), (2, subtitle)]:
        ws.merge_cells(start_row=i, end_row=i, start_column=1, end_column=len(head))
        c = ws.cell(i, 1, text)
        c.fill = PatternFill("solid", fgColor=CLR if i == 1 else "DBEEE8")
        c.font = Font(
            name="Microsoft YaHei", size=15 if i == 1 else 10, bold=i == 1, color="FFFFFF" if i == 1 else CLR
        )
        c.alignment = Alignment(vertical="center", indent=1, wrap_text=True)
        ws.row_dimensions[i].height = 36 if i == 1 else 42
    for i, values in enumerate([head, *body], 3):
        if len(values) != len(head):
            raise ValueError((title, i, len(values)))
        special = "通用修正" in values or "含绕杆专项" in values
        bg = TEAL if i == 3 else "E2F5EE" if special else "F3F6F8" if i % 2 else "FFFFFF"
        for col, v in enumerate(values, 1):
            c = ws.cell(i, col, v)
            c.font = Font(
                name="Microsoft YaHei", size=10, bold=(i == 3 or special), color="FFFFFF" if i == 3 else CLR
            )
            c.alignment = Alignment(
                vertical="center",
                horizontal="left" if isinstance(v, str) else "right",
                indent=1,
                wrap_text=(wrap or i == 3),
            )
            c.fill = PatternFill("solid", fgColor=bg)
            if isinstance(v, float):
                c.number_format = "#,##0." + "0" * digits
            if isinstance(v, int):
                c.number_format = "#,##0"
        ws.row_dimensions[i].height = 34 if i == 3 else (46 if wrap else 22)
    ws.auto_filter.ref = f"A3:{last}{len(body) + 3}"
    ws.freeze_panes = f"{get_column_letter(freeze + 1)}4"
    ws.print_title_rows = "1:3"
    return ws


def build(folder, output):
    record = read(folder / (folder.name + ".json"))
    syn = record["synthetic"]
    real = record["real"]
    runtime = record["speed"]["cost"]
    params = record["parameters"]
    raw = read(folder / "synthetic-clips.json")
    davis = read(folder / "real-clips.json")
    book = Workbook()
    book.remove(book.active)
    book.properties.title = "视频虚化 · 版本 8890bcc 整体指标"
    book.properties.creator = "OPPO Video Bokeh 项目"
    info = [
        [
            "合成画质",
            "48 段完整拉焦，每段 25 帧。两套先验分别与自身同条件的 ATB 比较。固定 32 个光圈样本，参考使用 256 个。",
        ],
        [
            "实拍",
            "DAVIS 50 段，每段前 25 帧。每套先验中各方法使用相同 RGB、自动主体、深度与对焦。没有光学真值，不计算实拍 PSNR。",
        ],
        [
            "输入与输出",
            "控制画布 1280 × 720。渲染和评分 1024 × 576。旧 27 段固定跟焦和本表的拉焦不能直接做版本差。",
        ],
        [
            "上版",
            "motion_gs 与原有边缘修正。通用版额外包含非主体断边、运动确认和光圈增补。绕杆版离线另加整杆约束。",
        ],
        [
            "绕杆专项",
            "启用扫描中只有 dog-agility 持续满足条件。合成 48 段没有触发，实拍总表单列这一项，不能把单段增益外推。",
        ],
        [
            "片均与合并",
            "按每个片段先算 PSNR 再平均为片均。合并汇总所有像素的平方误差后取对数。轮廓为主体 ±4 像素，可露出区按光圈露出与邻帧可见性加权。",
        ],
        [
            "时序指标",
            "RM 比较预测与参考的相邻帧变化。FD 比较 RAFT 光流。二者越小越好。保留 take-19 的异常，FD 会受图像采样相位影响。",
        ],
        [
            "实拍指标",
            "VEPI 衡量主体附近的边缘保真，越大越好。边界残差扣除了输入变化，越小越好。纹理比受虚化强度影响，无单一优劣方向。",
        ],
        [
            "参数与计算量",
            "自研网络、必需光流和完整自动输入链分别统计。按唯一张量计数。算子表只统计 PyTorch 能覆盖的部分，包含乘加两次计数。",
        ],
        [
            "运行成本",
            "同一物理 4090 D，给定深度与跟踪，从读取 JPEG 到 CPU RGB8，不含模型加载与视频编码。单独列出从 RGB 开始的完整样例。",
        ],
        [
            "方法限制",
            "当前证据主要支持表面分层与遮挡处理，尚未证明三维高斯投影优于等条件二维高斯。当前数字是开发验证结果。",
        ],
    ]
    intro = sheet(
        book,
        "阅读指南",
        "2026-12-22   /   OPPO Depth-Guided Video Bokeh   /   8890bcc",
        ["项目", "指标口径与阅读说明"],
        [23, 107],
        info,
        freeze=1,
        wrap=True,
    )
    intro.auto_filter.ref = None
    body = [
        [label, TITLES[k], *[syn[p]["scores"][k][a] for a in SYN]]
        for p, label in PRIORS.items()
        for k in ("ATB", "previous", "step")
    ]
    sheet(
        book,
        "合成画质",
        "48 段 × 25 帧。PSNR 及三个区域单位为 dB。保留持平与负例。绕杆专项在这批视频没有触发。",
        ["深度先验", "方法", *SHEAD],
        [15, 18, 17, 17, 15, 17, 16, 14, 14, 14, 14],
        body,
        digits=6,
    )
    rows = []
    for p, label in PRIORS.items():
        for a in ("ATB", "previous"):
            for m, head in zip(SYN, SHEAD, strict=True):
                obj = syn[p]["vs"][a][m]
                ci = obj["ci95_pooled"] if "pooled" in obj else obj["ci95_mean"]
                win, loss = (
                    (obj["less"], obj["greater"])
                    if m in ("LPIPS", "RM", "FD")
                    else (obj["greater"], obj["less"])
                )
                rows.append(
                    [
                        label,
                        TITLES[a],
                        head,
                        obj.get("pooled", obj["mean"]),
                        obj["median"],
                        *ci,
                        win,
                        loss,
                        obj["tie"],
                    ]
                )
    sheet(
        book,
        "逐片配对",
        "差值为通用修正减对照，胜负已按优劣方向转换。置信区间按片段成对重采样 10,000 次。",
        ["先验", "对照", "指标", "差值", "中位数", "95% 下限", "95% 上限", "胜", "负", "平"],
        [14, 15, 19, 16, 16, 16, 16, 9, 9, 9],
        rows,
        digits=6,
    )
    groups = [
        [
            label,
            KINDS[g],
            12,
            100 * v["visible_fraction"][0],
            100 * v["visible_fraction"][1],
            v["step"]["visible"],
            v["ATB"]["visible"],
            v["step"]["PSNR"],
            v["ATB"]["PSNR"],
        ]
        for p, label in PRIORS.items()
        for g, v in syn[p]["groups"].items()
        if g in KINDS
    ]
    sheet(
        book,
        "残差分布",
        "分母分别为全部可露出区评分权重和通用修正版的可露出区平方误差。误差占比不等同于成因。",
        ["先验", "场景", "段数", "权重 %", "误差 %", "当前可露出区", "ATB 可露出区", "当前片均", "ATB 片均"],
        [13, 18, 9, 14, 14, 20, 20, 17, 17],
        groups,
        digits=3,
    )
    rows = [
        [label, part, TITLES[k], real[p][name]["n"], *[real[p][name]["scores"][k][a] for a in RKEYS]]
        for p, label in PRIORS.items()
        for name, part in (
            ("all", "全部"),
            ("original_four", "原四段"),
            ("extra46", "扩展 46 段"),
            ("slalom", "绕杆"),
        )
        for k in ("ATB", "previous", "step", "latest")
    ]
    sheet(
        book,
        "实拍画质",
        "同一片段等权。VEPI 来自官方视频编码入口，PNG 为无损校验。纹理比为输出与原片的高频强度之比。",
        ["先验", "子集", "方法", "段数", *RHEAD],
        [13, 17, 18, 10, 18, 18, 17, 17, 17, 17],
        rows,
        digits=6,
    )
    factors = [
        ("plate", "色彩分离"),
        ("query", "曝光 Query"),
        ("cover", "近遮挡头"),
        ("near", "条件近层回退"),
        ("step", "断边覆盖"),
        ("verifier", "断边验证"),
        ("raft", "RAFT 光流"),
        ("dino", "DINOv2 主体提示"),
        ("sam", "SAM 2.1 跟踪"),
        ("vda", "VDA ViT-L"),
        ("dpL", "Depth Pro 2 L"),
    ]
    items = [
        ("自研" if j < 6 else "外部", name, params["by_network"][key])
        for j, (key, name) in enumerate(factors)
    ]
    items.extend(
        [
            ("合计", "上版自研", params["previous"]),
            ("合计", "通用版自研", params["native"]),
            ("合计", "自研加 RAFT", params["with_flow"]),
            ("合计", "绕杆新增", 0),
            ("整链", "自动主体 + VDA", params["rgb_multiple"]["vda"]),
            ("整链", "自动主体 + DP2 L", params["rgb_multiple"]["dpL"]),
        ]
    )
    for v in params["operators"]:
        if v["method"] == "ATB":
            items.extend(
                [
                    ("ATB", "已加载模块", sum(v["registered"].values())),
                    ("ATB", "实际参与模块", v["active_unique"]),
                ]
            )
    sheet(
        book,
        "参数量",
        "不含优化器与缓冲区。整链包含条件回退、自动选主体、跟踪、深度及光流。ATB 数字不含共用的前处理。",
        ["范围", "组件", "参数个数", "百万参数"],
        [18, 35, 26, 24],
        [[a, b, n, n / 1e6] for a, b, n in items],
        digits=6,
    )
    rows = []
    for p, label in {**PRIORS, "both": "两先验均值"}.items():
        for k, name in (
            ("ATB", "ATB"),
            ("previous", "上版"),
            ("step", "通用修正"),
            ("latest", "含专项扫描"),
            ("slalom_without", "绕杆·通用"),
            ("slalom_with", "绕杆·整杆"),
        ):
            t = runtime[p][k]
            rows.append(
                [
                    label,
                    name,
                    t["n"],
                    t.get("core_s"),
                    t["seconds"],
                    t["fps"],
                    t["allocated_gib"],
                    t["reserved_gib"],
                    t["sample_gib"],
                ]
            )
    sheet(
        book,
        "给定输入开销",
        "同卡 4090 D。前四行使用原四段，绕杆单列。每项两个测量重复。上版与 ATB 复用同卡同口径存档，缺失的独立 Core 计时留空。",
        ["先验", "范围", "样本数", "Core 秒", "25 帧秒", "帧每秒", "分配 GiB", "预留 GiB", "设备采样 GiB"],
        [18, 20, 10, 15, 15, 14, 15, 15, 20],
        rows,
    )
    rows = [
        [
            v["method"],
            v["prior"],
            v["clip"],
            v["active_unique"],
            v["covered_gflops_per_frame"] if v.get("operator_counter_matches", True) else None,
            v["classes"].get("RAFT"),
            v.get("max_delta"),
        ]
        for v in params["operators"]
    ]
    sheet(
        book,
        "计算量诊断",
        "每帧为完整视频调用的量化结果除以 25。未覆盖自定义 CUDA、重采样、逐元素等操作。图像核对未通过的算子统计留空。",
        ["方法", "先验", "视频", "参与参数", "部分 GFLOPs", "其中 RAFT", "参与量检查最大色差"],
        [18, 16, 22, 24, 21, 19, 25],
        rows,
    )
    if "cold" in record:
        rows = [
            [
                label,
                v["frames"],
                v["total_s"],
                v["program_s"],
                v["setup_s"],
                v["fps"],
                v["sampled_gib"],
                v["max_delta"],
            ]
            for p, label in PRIORS.items()
            for v in (record["cold"][p],)
        ]
        sheet(
            book,
            "原始 RGB 开销",
            "山羊单段，自动主体，通用命令行 1 倍镜头。冷启动包括模型加载、估深、跟踪、光流、合成和编码。不得与给定输入计时横比。",
            [
                "先验",
                "帧数",
                "总秒数",
                "进程内秒数",
                "输入准备秒数",
                "帧每秒",
                "设备峰值 GiB",
                "对齐最大色差",
            ],
            [15, 10, 17, 19, 20, 16, 21, 20],
            rows,
        )
    rows = [
        [r["code"], label, KINDS[r["kind"]], TITLES[arm], *[r["scores"][arm][k] for k in SYN], r["active"]]
        for p, label in PRIORS.items()
        for r in raw[p]
        for arm in ("ATB", "previous", "step")
    ]
    sheet(
        book,
        "48 段明细",
        "每段 25 帧。末列是同一先验下，通用修正相对上版实际修改过的帧数，三行共享。",
        ["片段", "先验", "类型", "方法", *SHEAD, "改动帧数"],
        [16, 13, 16, 17, 17, 17, 14, 17, 17, 14, 14, 14, 14, 15],
        rows,
        digits=6,
        freeze=4,
    )
    rows = [
        [r["code"], label, TITLES[arm], r["iou"], *[r["scores"][arm][k] for k in RKEYS]]
        for p, label in PRIORS.items()
        for r in davis[p]
        for arm in ("ATB", "previous", "step", "latest")
    ]
    sheet(
        book,
        "50 段明细",
        "每段前 25 帧。主体交并比检查跟踪对象与 DAVIS 注释是否一致，不作为成片分数。",
        ["片段", "先验", "方法", "主体交并比", *RHEAD],
        [24, 13, 18, 17, 17, 17, 17, 17, 17, 17],
        rows,
        digits=6,
        freeze=3,
    )
    book.save(output)
    check = load_workbook(output, read_only=True, data_only=True)
    assert check["48 段明细"].max_row == 291 and check["50 段明细"].max_row == 403
    assert abs(check["合成画质"]["C6"].value - syn["vda"]["scores"]["step"]["PSNR"]) < 1.0e-8
    check.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.target.exists():
        raise FileExistsError(args.target)
    build(args.data, args.target)
