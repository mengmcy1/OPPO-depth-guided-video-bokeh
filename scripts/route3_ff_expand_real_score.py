"""Temporal rim statistics on the original short pre-encode windows."""

import cv2
import numpy as np
from route3_ff_alpha_data import RUN as PREV
from route3_ff_edge_report import EDGE, SCENES, WINDOWS, measure
from route3_ff_expand import RUN, write
from route3_ff_visuals import grid

ROOT = RUN / "edges"
ARMS = ["raw", "atb", "hq", "learned", "trial", "colour", "network"]


def data(code, j):
    d = dict(np.load(EDGE / code / f"{j:02}.npz"))
    d["learned"] = np.load(PREV / f"crops/{code}/{j:02}.npz")["learned"]
    d["trial"] = np.load(ROOT / f"real/{code}-{j:02}.npz")["trial"]
    d.update(np.load(ROOT / f"narrow/{code}-{j:02}.npz"))
    return d


def gray(x):
    return cv2.cvtColor(x.astype("f"), cv2.COLOR_RGB2GRAY)


def compare():
    output = {}
    for code, index, number, label, _ in SCENES:
        a, b, _ = WINDOWS[code][index]
        prev = None
        metrics = []
        for j in range(a, b + 1):
            d = data(code, j)
            r, prev = measure(d, code, j, prev, extra_methods=ARMS[-3:])
            outside = (d["distance"] <= -3) & (d["distance"] >= -8)
            for k in ARMS:
                r[k]["outer_change"] = float(abs(gray(d[k]) - gray(d["hq"]))[outside].mean())
            metrics.append(r)
            if j == number:
                arms = ["raw", "atb", "hq", "learned", "trial", "network"]
                grid(
                    label + f"  /  第 {number} 帧",
                    ["原片", "ATB", "3DGS 原版", "上轮覆盖率网络", "双层 · 颜色", "双层 · 网络窄边"],
                    [[d[k] for k in arms]],
                    320,
                    "实拍局部，沿用原版线性光。ATB 从 576p 放大，其他方法为 720p。定位白边、亮点和透明轮廓。",
                ).save(ROOT / f"narrow/{code}-{j}.png")
                if code == "dog" and j == 34:
                    y, x, *_ = d["box"]
                    line = {k: gray(d[k])[375 - y, 532 - x : 534 - x].tolist() for k in ARMS}
                    print("line", line)
        means = {
            k: {m: float(np.mean([row[k][m] for row in metrics if m in row[k]])) for m in metrics[-1][k]}
            for k in ARMS
        }
        print(
            label,
            "temporal",
            [round(means[k]["temporal"], 3) for k in ARMS],
            "outer",
            [round(means[k]["outer_change"], 3) for k in ARMS],
        )
        output[code + str(number)] = means
    write(ROOT / "real-summary.json", {"means": output, "leg_line": line})


if __name__ == "__main__":
    compare()
