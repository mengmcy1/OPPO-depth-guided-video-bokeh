"""Assemble full, paired videos. Use the largest change to locate the crop, without GT."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from .continuity_inputs import parser
from .continuity_render import reference
from .continuity_review import difference, export_frame, load_delta, publish
from .continuity_select import sequence
from .motion_variants import PRIORS
from .overall_real import comparison_frame
from .stats import read

NAMES = {
    "libby": "隔栏跑犬",
    "dog-agility": "绕杆",
    "horsejump-high": "马术跳栏",
    "kite-walk": "风筝",
    "cows": "牛群",
    "elephant": "大象",
    "train": "火车",
    "swing": "秋千",
    "scooter-gray": "滑板车",
    "blackswan": "天鹅",
    "goat": "山羊",
    "take-18": "双杆与瀑布",
    "take-38": "细杆",
    "take-02": "双杆反例",
}
LABELS = dict(
    raw="输入原片",
    atb="ATB",
    base="上一版",
    local="局部联合修正",
    effect="改动 × 8",
    delta="原片与上一版差异",
    gt="光学参考",
    old_err="上一版误差 × 6",
    new_err="修正后误差 × 6",
)


def window(video):
    # Find a single 272x244 ROI across the whole clip, independently per prior.
    # Frozen during playback so the camera never appears to jump at a cut.
    peak = -1.0
    for i, pics in enumerate(video):
        v = cv2.absdiff(pics["base"], pics["local"])
        if not v.any():
            continue
        v = cv2.boxFilter(v.mean(-1).astype("f"), -1, (272, 244))
        roi = v[122:-122, 136:-136]
        y, x = np.unravel_index(np.argmax(roi), roi.shape)
        if roi[y, x] > peak:
            peak = float(roi[y, x])
            best = (i + 1, [int(x), int(y), 272, 244])
    return (*best, peak) if peak > 0 else (13, [376, 166, 272, 244], 0.0)


def build(args, key, pool):
    synth = key.startswith("take-")
    args.series = "synth" if synth else "real"
    rgb = sequence(args, key)
    shared = SimpleNamespace(real=args.real, out=args.prior_run)
    code = read(args.out / "observed" / args.series / key / "ready.json")
    assert code["arms"] == ["local"]
    near = {p: code["changes"][p]["local"] for p in PRIORS}
    entry = dict(
        name=NAMES.get(key, key),
        frames={},
        series="合成" if synth else "实拍",
        note=f"25 帧中有变动的帧数为 VDA {near['vda']} 帧、DP2 L {near['dpL']} 帧。仅对原版主动检出的前杆修正，两种先验的裁块各自固定。",
    )
    high = -1.0
    for p in PRIORS:
        video = []
        if synth:
            ref = np.load(args.data / f"more/{key}/target.npy", mmap_mode="r")
            atb = np.load(args.data / f"more/{key}/ATB-cluster-{p}.npy", mmap_mode="r")
        for j, raw in enumerate(rgb):
            old = reference(args, key, p, j)
            new = load_delta(args, key, p, j, old, "observed", ["local"])["local"]
            pics = dict(
                raw=raw, atb=atb[j] if synth else comparison_frame(shared, key, p, j), base=old, local=new
            )
            pics.update(
                effect=(cv2.absdiff(old, new).astype("i") * 8).clip(0, 255).astype("uint8"),
                delta=cv2.absdiff(raw, old),
            )
            if synth:
                pics.update(gt=ref[j], old_err=difference(old, ref[j]), new_err=difference(new, ref[j]))
            video.append(pics)
        dest = args.page / (key + "-" + p)
        dest.mkdir(parents=True, exist_ok=True)
        j0, box, peak = window(video)
        if peak > high:
            entry.update(prior=p, start=j0)
            high = peak
        items = list(pool.map(lambda j: export_frame(dest, j, video[j], box), range(25)))
        entry["frames"][p] = items
        print(key, p, round(peak, 4), j0, flush=True)
    return entry


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--poles", type=Path, required=True)
    cli.add_argument("--page", type=Path, required=True)
    opts = cli.parse_args()
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(5) as workers:
        clips = {key: build(opts, key, workers) for key in opts.clips}
    publish(
        opts.page,
        "前景颜色分离 · 连续帧复核",
        clips,
        LABELS,
        ["raw", "atb", "base", "local"],
        "以两版差异最大的窗口定位局部，适合暴露问题。上排缩图，下排和原图链接为无损裁块。合成可切换光学参考。未启用跨帧延续。",
        link="../matte/index.html",
        link_name="覆盖率与后层色诊断",
    )
