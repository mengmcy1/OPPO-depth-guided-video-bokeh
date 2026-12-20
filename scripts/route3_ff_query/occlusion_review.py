"""Lossless crops for Query inspection. Never choose a crop on method scores."""

import base64
import json
from pathlib import Path

import cv2
import numpy as np
from route3_ff_optics.data import split

from .davis import EXAMPLES, RUN, SOURCE
from .more_inputs import MORE
from .occlusion import ROOT
from .stats import read


def encode(x):
    x = np.ascontiguousarray(x[:, :, ::-1])
    ok, b = cv2.imencode(".webp", x, [cv2.IMWRITE_WEBP_QUALITY, 101])
    if not ok:
        raise ValueError("missing encoder")
    np.testing.assert_array_equal(cv2.imdecode(b, cv2.IMREAD_COLOR), x)
    return base64.b64encode(b).decode("ascii")


def window(mask, n):
    summed = cv2.integral(mask.astype("f"), sdepth=cv2.CV_64F)
    density = summed[n:, n:] + summed[:-n, :-n] - summed[n:, :-n] - summed[:-n, n:]
    if density.max() <= 0:
        return [(v - n) // 2 for v in mask.shape]
    return [int(x) for x in np.unravel_index(density.argmax(), density.shape)]


def sample(group, title, images, w, metrics, *, focus="", xy=None):
    n = 144
    top, left = window(w, n) if xy is None else xy
    view = np.s_[top : top + n, left : left + n]
    im = images["input"]
    thumb = cv2.resize(im, (320, round(im.shape[0] * 320 / im.shape[1])), interpolation=cv2.INTER_AREA)
    scale = 320 / im.shape[1]
    cv2.rectangle(
        thumb,
        (round(left * scale), round(top * scale)),
        (round((left + n) * scale), round((top + n) * scale)),
        (255, 94, 28),
        2,
    )
    gain = None
    if metrics:
        first, last = (metrics[k]["weighted"] for k in ("off", "on"))
        if min(first[1], last[1]) > 0:
            gain = float(10 * np.log10(first[1] / last[1]))
    key = {k: img[view] for k, img in images.items()}
    change = np.abs(key["on"].astype("f") - key["off"])
    display = (4 * change).clip(0, 255).astype("uint8")
    if metrics:
        key["exposure"] = cv2.applyColorMap(
            (w[view] * 255).clip(0, 255).astype("uint8"), cv2.COLORMAP_INFERNO
        )[:, :, ::-1]
    key["diff"] = display
    return {
        "group": group,
        "name": title,
        "focus": focus,
        "gain": gain,
        "mass": float(w.sum()) if metrics else None,
        "xy": [left, top],
        "mean_abs": float(change.mean()),
        "view": encode(thumb),
        "crops": {k: encode(v) for k, v in key.items()},
    }


def read_b():
    for name in split()[1]:
        p = ROOT / "B" / name
        data = read(p / "scores.json")
        for tag, title in [("far", "远焦"), ("near", "近焦")]:
            with np.load(p / (tag + ".npz")) as a:
                v = {key: a[key] for key in ("input", "target", "off", "on", "mute", "local")}
                w = a["count"].astype("f") / 16
            yield sample(
                "B 合成光圈",
                name[9:12] + " · " + title,
                v,
                w,
                data["scores"][tag]["seeds"]["1217"]["images"],
                focus="第 30 帧 · f/1.4 · 种子 1217",
            )


def selected():
    """Illustrate large changes. Never use these crops in ranking."""
    for code, tag in [
        ("224", "far"),
        ("224", "near"),
        ("203", "far"),
        ("203", "near"),
        ("041", "far"),
        ("285", "far"),
    ]:
        folder = next((ROOT / "B").glob("training-" + code + "-*"))
        scores = read(folder / "scores.json")["scores"][tag]["seeds"]["1217"]["images"]
        with np.load(folder / (tag + ".npz")) as a:
            img = {key: a[key] for key in ("input", "off", "on", "target", "mute", "local")}
            weight = a["count"].astype("f") / 16
        change = np.abs(img["on"].astype("f") - img["off"]).mean(-1)
        loc = window(change**2 * weight, 144)
        label = code + " · " + ("远焦" if tag == "far" else "近焦")
        yield sample("变化明显处", label, img, weight, scores, focus="诊断裁块 · 种子 1217", xy=loc)


def read_motion():
    for name in [
        "take-00",
        "take-02",
        "take-03",
        "take-16",
        "take-19",
        "take-25",
        "take-29",
        "take-33",
        "take-46",
    ]:
        p = ROOT / "motion" / name
        data = read(p / "scores.json")
        orig = MORE / name
        with np.load(p / "exposure.npz") as a:
            weights = a["seen"]
        for prior, display in [("vda", "VDA"), ("dpL", "DP2 L")]:
            off = np.load(p / f"off-{prior}.npy", mmap_mode="r")
            q = np.load(orig / f"cluster-{prior}-query.npy", mmap_mode="r")
            atb = np.load(orig / f"ATB-cluster-{prior}.npy", mmap_mode="r")
            target = np.load(orig / "target.npy", mmap_mode="r")
            for i, j in enumerate([2, 12, 22]):
                x = cv2.resize(
                    cv2.imread(str(orig / f"input/{j + 1:05}.png")),
                    (1024, 576),
                    interpolation=cv2.INTER_AREA,
                )[:, :, ::-1]
                yield sample(
                    "运动 · " + display,
                    name[-2:] + f" 段 · 第 {j + 1} 帧",
                    {"input": x, "target": target[j], "off": off[i], "on": q[j], "atb": atb[j]},
                    weights[i],
                    data["measures"][prior][str(j + 1)],
                    focus="自动选主体 · " + display,
                )


def real():
    captions = ["天鹅", "山羊", "跑犬", "隔栏奔跑"]
    for name, title in zip(EXAMPLES, captions, strict=True):
        for j in [2, 11, 12, 22]:
            x = cv2.resize(
                cv2.imread(str(SOURCE / "eval" / name / "rgb" / f"{j:05}.jpg")),
                (1024, 576),
                interpolation=cv2.INTER_LINEAR,
            )[:, :, ::-1]
            pictures = {"input": x, "target": x}
            for tag, method in [("off", "autoRack"), ("on", "autoQuery"), ("atb", "autoATB")]:
                p = RUN / "renders" / method / name / f"{j:05}.png"
                pictures[tag] = cv2.imread(str(p))[:, :, ::-1]
            m = np.load(RUN / "controls" / name / "cluster.npy", mmap_mode="r")[j]
            m = cv2.resize(m.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT)
            w = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((9, 9), "uint8"))
            yield sample(
                "实拍 · VDA",
                title + f" · 第 {j + 1} 帧",
                pictures,
                w,
                None,
                focus="统一自动跟焦 · 无虚化真值",
            )


def publish(groups, path):
    body = Path(__file__).with_suffix(".html").read_text()
    packed = json.dumps(groups, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    with path.open("x") as fp:
        fp.write(body.replace("__INSPECTION__", packed))
    print(path, len(groups), path.stat().st_size)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("--preliminary", action="store_true")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    scenes = list(read_b())
    first = next(i for i, v in enumerate(scenes) if v["name"] == "091 · 远焦")
    scenes.insert(0, scenes.pop(first))
    if args.preliminary:
        publish(scenes, ROOT / "optics.html")
    else:
        publish(list(selected()) + scenes + list(read_motion()) + list(real()), ROOT / "query.html")


def plot_switches():
    from .figures import DIM, INK, plt, save, style

    style()
    fig = plt.figure(figsize=(12.6, 10.8))
    fig.text(0.055, 0.952, "跨帧 Query 在遮挡处改变了什么", fontsize=21, weight="bold", color=INK)
    fig.text(
        0.055,
        0.913,
        "同一高斯投影、同一焦点和光圈。左侧为整帧按真实露出比例加权的 PSNR 增量。",
        fontsize=12,
        color=DIM,
    )
    axes = fig.subplots(4, 5)
    fig.subplots_adjust(top=0.839, bottom=0.074, left=0.153, right=0.965, hspace=0.061, wspace=0.046)
    chosen = list(selected())[:2]
    motion = list(read_motion())
    for group, prefix, sign in [("运动 · VDA", "16 段", 1), ("运动 · DP2 L", "25 段", -1)]:
        item = max(
            (r for r in motion if r["group"] == group and r["name"].startswith(prefix)),
            key=lambda r: sign * r["gain"],
        )
        item["name"] = prefix + " " + ("L" if sign < 0 else "VDA") + "\n" + item["name"].split(" · ")[-1]
        chosen.append(item)
    for i, case in enumerate(chosen):
        for j, key in enumerate(("input", "off", "on", "target", "exposure")):
            ax = axes[i, j]
            x = cv2.imdecode(np.frombuffer(base64.b64decode(case["crops"][key]), np.uint8), 1)
            ax.imshow(x[:, :, ::-1], interpolation="nearest")
            ax.set_axis_off()
            if j == 0:
                ax.text(
                    -0.08,
                    0.51,
                    case["name"] + "\n" + f"{case['gain']:+.2f} dB",
                    ha="right",
                    va="center",
                    color=INK,
                    transform=ax.transAxes,
                    fontsize=12,
                    weight="bold",
                )
    for ax, title in zip(
        axes[0], ["输入", "关 Query", "开 Query", "合成参考", "真实露出权重"], strict=True
    ):
        ax.set_title(title, pad=7, fontsize=14)
    fig.text(
        0.055,
        0.033,
        "上两行选改动明显处，下两行按露出权重取样。右侧越亮，可从邻帧恢复的比例越高。数值按整帧计算。",
        color=DIM,
        fontsize=11,
    )
    save(fig, "query-samples")
