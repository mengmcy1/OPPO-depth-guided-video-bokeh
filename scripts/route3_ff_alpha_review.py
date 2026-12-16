"""Make lossless synchronized comparison crops without a video codec."""

import json
from pathlib import Path

import cv2
import numpy as np
from route3_ff_alpha_data import RUN
from route3_ff_atb import put
from route3_ff_edge_report import SCENES, measure
from route3_ff_edge_review import EDGE, WINDOWS
from route3_ff_visuals import grid

WEB = RUN / "review"


def build():
    meta = []
    WEB.mkdir()
    all_stats = {}
    summary = {}
    names = ["输入原片", "ATB", "3DGS + VDA · 当前版", "3DGS + VDA · 网络版"]
    for i in (4, 5, 0, 2, 1, 3):
        code, index, key, name, note = SCENES[i]
        if code == "swan":
            note = "留意颈部左侧、后脑轮廓与红喙下方。试试两版放大和原位切换。"
        elif code == "libby":
            note = "看青色立柱经过后腿时的边缘和左侧浅色斜纹。草地和原片本身也在动。"
        start, end, _ = WINDOWS[code][index]
        tag = f"{code}{key}"
        meta.append({"id": tag, "name": name, "note": note, "first": start, "last": end, "initial": key})
        rows = {}
        prev = None
        picks = []
        for j in range(start, end + 1):
            file = Path(code) / f"{j:02d}.npz"
            data = {**np.load(EDGE / file), **np.load(EDGE / "bounded" / file), **np.load(RUN / "crops" / file)}
            rows[j], prev = measure(data, code, j, prev)
            if "zero_mae" in data:
                assert data["zero_mae"] == 0 and data["base_check"] < 0.001
            seq = [data[k] for k in ["raw", "atb", "hq", "learned"]]
            if abs(j - key) <= 1:
                picks.append(seq)
            if not cv2.imwrite(str(WEB / f"{tag}-{j}.png"), np.hstack(seq)[:, :, ::-1]):
                raise OSError(tag)
            if not cv2.imwrite(str(WEB / f"{tag}-{j}-alpha.png"), np.rint(255 * data["alpha"]).astype("uint8")):
                raise OSError(tag)
        grid(
            f"{name}    /    第 {key - 1}、{key}、{key + 1} 帧",
            names,
            picks,
            w=396,
            sub="上下为相邻时刻，所有版本取相同位置。两版高斯均取自编码前，ATB 放大到 720p 后裁切。",
        ).save(RUN / f"{tag}.png")
        grid(
            f"{name}    /    第 {key - 1}、{key}、{key + 1} 帧", names[2:], [v[2:] for v in picks], w=535
        ).save(RUN / f"{tag}-pair.png")
        all_stats[tag] = rows
        summary[tag] = {
            k: {
                item: float(np.mean([v[k][item] for v in rows.values() if item in v[k]]))
                for item in rows[end][k]
            }
            for k in ["atb", "hq", "blur", "bounded", "learned"]
        }
    put(RUN / "rim-details.json", all_stats)
    put(RUN / "rim-summary.json", summary)
    page = (
        Path(__file__)
        .with_suffix(".html")
        .read_text()
        .replace("__META__", json.dumps(meta, ensure_ascii=False))
    )
    (WEB / "index.html").write_text(page)


if __name__ == "__main__":
    build()
