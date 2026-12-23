"""Compare the native optical network with variable background and held camera controls."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from .continuity_inputs import parser
from .continuity_render import reference
from .continuity_review import difference, export_frame, publish
from .continuity_select import sequence
from .motion_variants import PRIORS, frame_path
from .order_review import mark
from .overall_real import comparison_frame
from .stats import read

CUTS = {
    "goat": ("山羊与岩石", 13, 510, 313, "注意羊蹄附近的亮色岩石与后方山坡，观察平面远景丢掉了哪些层次。"),
    "blackswan": ("天鹅", 13, 629, 77, "比较头顶、颈部、羽毛和水面。主体内的虚化与背景虚化强度要分开看。"),
    "libby": ("隔栏跑犬", 21, 330, 140, "留意竖杆的边缘，以及网格和旁边树枝的稳定性。"),
    "dog-agility": ("绕杆", 6, 425, 230, "注意狗鼻和腿部穿过杆时的轮廓。原版已经使用上一轮的重复杆处理。"),
    "dog": ("跑犬", 15, 330, 325, "关注小腿周围。实拍没有光学真值，这里的变化图显示版本差异。"),
}
LABELS = dict(
    raw="实拍原片",
    atb="ATB",
    base="原版",
    native="四层 · 固定远景",
    measured="四层 · 可变远景",
    delta="固定与原版差异 × 6",
    effect="可变与原版差异 × 6",
    role="预测层序",
)


def run(args):
    args.series = "real"
    cv2.setNumThreads(1)
    clips = {}
    source = SimpleNamespace(real=args.real, out=args.prior_run)
    with ThreadPoolExecutor(4) as pool:
        for code in args.clips:
            cfg = read(args.out / f"transfer/real/{code}/ready.json")
            rgb = sequence(args, code)
            name, j0, x, y, note = CUTS[code]
            span = [x, y, 308, 248]
            assert x + span[2] <= 1024 and y + span[3] <= 576
            a, b = cfg["scales"]["vda"], cfg["scales"]["dpL"]
            entry = dict(
                name=name,
                start=j0,
                prior="dpL",
                series="实拍",
                frames={},
                note=note + f" 本段两种先验的主体到远景参考半径分别为 {a:.2f} / {b:.2f} px。",
            )
            for p in PRIORS:
                dst = args.page / (code + "-" + p)
                dst.mkdir(exist_ok=True, parents=True)

                def save(j):
                    raw = rgb[j]
                    base = reference(args, code, p, j)
                    with np.load(frame_path(args.out / "transfer/real", code, p, j)) as z:
                        native = base + z["native"]
                        measured = base + z["measured"]
                        near, body, mid = z["field"][:3].astype("f") / 255.0
                    layers = mark(raw, near, (1 - near) * (1 - body) * mid)
                    return export_frame(
                        dst,
                        j,
                        dict(
                            raw=raw,
                            atb=comparison_frame(source, code, p, j),
                            base=base,
                            native=native,
                            measured=measured,
                            delta=difference(base, native),
                            effect=difference(base, measured),
                            role=layers,
                        ),
                        span,
                    )

                entry["frames"][p] = list(pool.map(save, range(len(rgb))))
                print(code, p, flush=True)
            clips[code] = entry
    publish(
        args.page,
        "实拍迁移与远景深度",
        clips,
        LABELS,
        ["raw", "base", "native", "measured"],
        "同一主体、相同的 K16 跟焦设定。四层网络由分层合成训练，固定远景把背景放在一个参考深度，可变远景使用可见区域的预测深度。橙色与蓝色分别代表预测的近、后表面。仅作实验对照。",
        link="../layers/index.html",
        link_name="动态合成",
    )


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--page", type=Path, required=True)
    cli.add_argument("--poles", type=Path, required=True)
    run(cli.parse_args())
