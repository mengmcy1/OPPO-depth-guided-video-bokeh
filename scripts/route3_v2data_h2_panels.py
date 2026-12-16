"""Matched RGB/depth, projection, gate and grid-line profiles for H2."""

import csv

import cv2
import numpy as np
from route3_ff_visuals import OUT, PAIR, grid
from route3_v2data_h2_inputs import hg, jobs, sam_file, source, tag
from route3_v2data_h2_optics import boundary, depth_truth, h, layer_path, score_path

SIDE = OUT / "panels"


def heat(values, high):
    x = np.rint((values / high).clip(0, 1) * 255).astype("uint8")
    return cv2.applyColorMap(x, cv2.COLORMAP_INFERNO)[:, :, ::-1]


def edge(image, outline):
    copy = image.copy()
    copy[outline] = [255, 255, 255]
    return copy


def image(name, arm, variant, key, mode="P"):
    return np.load(score_path(name, 30, arm, variant) / (key + "-" + mode + ".npy"))


def grid_signal(img, x, ys):
    # Positive red-minus-green contrast relative to equal flanks, display RGB.
    color = img[:, :, 0] - img[:, :, 1]
    signal = color[ys, x - 10 : x + 11].astype(np.float64)
    profile = np.maximum(0, signal[:, 1:-1] - 0.5 * (signal[:, :1] + signal[:, -1:])).mean(0)
    integral = float(profile.sum())
    if integral <= 1e-8:
        return None, 0.0, 0.0
    q = np.interp([0.1, 0.9], np.r_[0, profile.cumsum()] / integral, np.arange(20))
    return float(q[1] - q[0]), float(profile.max()), integral


def profiles(name, unit, key, truth):
    _, ids, _ = depth_truth(unit, 30)
    fg = np.isin(ids, hg.array(unit / "labels/scene-geometry.npz")["foreground_object_ids"])
    cols = fg.sum(0) > 256
    peaks = []
    for g in np.split(np.flatnonzero(cols), np.flatnonzero(np.diff(np.flatnonzero(cols)) > 1) + 1):
        if len(g):
            peaks.append(round(float(np.mean(g))))
    imgs = {"Cycles": truth}
    for version in ("A", "L0-GT", "L0-SAM", "GT"):
        imgs[version] = image(name, "E0", version, key, "fixed")
    # The S2 control has its own P. Compare with exactly the same GT front and P.
    photos = hg.array(OUT / "joint" / name / "E0/GT" / key / "images.npz")
    imgs.update({"GT-P-F2": photos["H2-F2"], "GT-P-S2": photos["S2"]})
    for x in peaks:
        valid = fg[:, x - 1 : x + 2].any(1) & ~fg[:, x - 10] & ~fg[:, x + 10]
        for v, img in imgs.items():
            yield [key, x, int(valid.sum()), v, *grid_signal(img, x, valid)]


def panels(job):
    _, name, f, unit, _, cases = job
    code = tag(name)
    z, ids, _ok = depth_truth(unit, f)
    sam = hg.array(sam_file(name, f))["labels"]
    raw = h.display(hg.array(source(name, f, "E1"))["rgb"])
    SIDE.mkdir(parents=True, exist_ok=True)
    gt_edge = boundary(ids)
    sm_edge = boundary(sam)
    over = raw.copy()
    over[sm_edge] = [1, 0.2, 0.1]
    overlay = raw.copy()
    overlay[gt_edge] = [0.1, 1, 0.6]
    grid(
        f"dev{code}   /   自动掩码与物体标注",
        ["输入图像", "自动掩码边界", "物体编号边界"],
        [[raw, over, overlay]],
        512,
    ).save(SIDE / f"{code}-masks.png")
    profile = []
    for arm in ("E0", "E1"):
        zz = [
            hg.array(source(name, 30, arm))["depth"],
            hg.array(layer_path(name, 30, arm, "L0-GT"))["depth"],
            hg.array(layer_path(name, 30, arm, "L0-SAM"))["depth"],
            z,
        ]
        high = max(np.percentile(1 / d, 99.9) for d in zz)
        depths = [
            edge(heat(1 / d, high), m)
            for d, m in zip(zz, [np.zeros_like(gt_edge), gt_edge, sm_edge, gt_edge], strict=True)
        ]
        for c in cases:
            if c["fstop"] != 1.4 or (code == "010" and c["focus_index"] == 0):
                continue
            key = c["id"]
            label = "近焦" if c["focus_index"] == 0 else "远焦"
            with np.load(PAIR / name / "f030.npz") as saved:
                truth = saved[key + "/truth"]
            images = [image(name, arm, v, key) for v in ("A", "L0-GT", "L0-SAM")] + [truth]
            errors = [heat(np.mean(abs(v - truth), axis=-1), 0.2) for v in images]
            rows = [depths, images, errors]
            if code in ("004", "005"):
                rows.append([a[150:300, 38:188] for a in images])
            grid(
                f"dev{code}   /   {arm}    f/1.4    {label}    f030",
                ["A", "L0 真值掩码", "L0 自动分割", "真值深度与 Cycles"],
                rows,
                336,
                f"逆深度上限 {high:.2f}，E1 使用原始单位。下方为成片、平均绝对误差图，亮端对应 0.2。",
            ).save(SIDE / f"{code}-{arm}-{key}.png")
            if code == "004" and arm == "E0":
                profile.extend(profiles(name, unit, key, truth))
            if code not in ("002", "004", "005"):
                continue
            for directory in (OUT / "joint" / name / arm).glob("*"):
                pics = hg.array(directory / key / "images.npz")
                cols = [a for a in ("H2-F2", "H2", "H2-D2", "no-d", "shuffle", "frozen-A3", "S2") if a in pics]
                empty = np.zeros(z.shape, dtype=np.float32)
                frames = [pics[a] for a in cols]
                rows = [
                    frames,
                    [heat(np.mean(abs(a - truth), axis=-1), 0.2) for a in frames],
                    [heat(pics.get(a + "/weight", empty), 0.2) for a in cols],
                    [heat(pics.get(a + "/purity", empty), 1.0) for a in cols],
                ]
                grid(
                    f"dev{code}   /   {arm}    {directory.name}    {label}    f/1.4",
                    cols,
                    rows,
                    230,
                    "成片、绝对误差、背景贡献、加权纯度。贡献与误差亮端为 0.2。纯度只计算 H2 和 H2-D2，空项为黑色。",
                ).save(SIDE / f"joint-{code}-{arm}-{directory.name}-{key}.png")
    return profile


if __name__ == "__main__":
    cv2.setNumThreads(1)
    rows = []
    for job in jobs():
        if job[2] == 30:
            rows.extend(panels(job))
            print("panels", tag(job[1]), flush=True)
    with (OUT / "grid-profile.csv").open("x", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["case", "column", "rows", "setting", "width10_90_px", "peak", "integral"])
        w.writerows(rows)
