"""Same preselected windows as R3, with RGB, ATB and reference where available."""

import argparse

import cv2
import numpy as np
from route3_ff_atb import put
from route3_ff_edge_report import SCENES
from route3_ff_visuals import grid

from route3_ff_motion import windows
from route3_ff_motion.probe import region
from route3_ff_motion.reveal_scores import HOME, MOVIE

ARMS = {
    "copy": "direct",
    "observed": "direct",
    "match": "direct",
    "temporal": "learned",
    "prior_only": "learned",
}


def fetch(code, j, name):
    with np.load(HOME / ARMS[name] / code / f"{j:03}.npz") as result:
        return result[name]


def selection(extended, protected):
    if protected:
        return ("copy", "wide", "motion_gate", "recurrence"), ["R3 重放", "跨三帧", "运动保护", "运动与纹理"]
    if extended:
        return ("copy", "temporal", "wide", "paired"), ["R3 重放", "前后 1 帧", "前后 3 帧", "两帧一致"]
    return ("copy", "observed", "temporal"), ["R3 重放", "只换背景", "学习版"]


def synth(dest, keys, titles):
    out = []
    for code, x, y in [("sequence-05", 437, 346), ("sequence-10", 382, 102), ("sequence-03", 398, 306)]:
        folder = MOVIE / code
        with np.load(folder / "frames/005.npz") as a:
            raw, ref = [cv2.resize(a[k], (1024, 576), interpolation=cv2.INTER_AREA) for k in ("raw", "ref")]
        atb = cv2.imread(str(folder / "atb/00006.png"))[:, :, ::-1]
        row = [raw, atb, *[fetch(code, 6, k) for k in keys], ref]
        out.append([a[y : y + 108, x : x + 192] for a in row])
    labels = ["输入原片", "ATB", *titles, "光学参考"]
    grid(
        "邻帧实验   /   原生 576p  ·  第 6 帧",
        labels,
        out,
        275 if len(keys) == 4 else 308,
        "与上一轮 ATB 分差表共用原裁块。依次为 05、10、03。主体前后交接时，注意有没有把背景纹理留在腿上。",
    ).save(dest / "reference.png")


def real(dest, keys, titles):
    stats = windows.measurements({k: (HOME / v, k) for k, v in ARMS.items()})
    put(dest / "windows.json", stats)
    for code, number, j, title, notice in SCENES:
        d = region(code, j)
        y, x, h, w = d["box"]
        labels = ["输入原片", "ATB", "原版 A", *titles]
        row = [d["raw"], d["atb"], d["hq"]] + [fetch(code, j, key)[y : y + h, x : x + w] for key in keys]
        grid(title + f"   /   第 {j} 帧", labels, [row], 278 if len(keys) == 4 else 302, notice).save(
            dest / f"{code}{j}.png"
        )
        print(
            code, j, [round(stats["areas"][code + str(j)]["mean"][k]["temporal"], 3) for k in ARMS], flush=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scope", choices=["real", "synth"])
    parser.add_argument("--longer", action="store_true")
    parser.add_argument("--protected", action="store_true")
    args = parser.parse_args()
    if args.longer or args.protected:
        ARMS.update(wide="longer", paired="longer")
    if args.protected:
        ARMS.update(motion_gate="protected", recurrence="protected")
    keys, titles = selection(args.longer, args.protected)
    dest = HOME / (
        "panels-" + args.scope + ("-protected" if args.protected else "-long" if args.longer else "")
    )
    dest.mkdir()
    cv2.setNumThreads(1)
    if args.scope == "synth":
        synth(dest, keys, titles)
    else:
        real(dest, keys, titles)
