"""Export lossless real crops and a local 25-frame viewer sharing the step UI."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .edge_review import save_webp
from .motion_variants import PRIORS, read_frames
from .stats import read
from .visibility_real import TOP

TAGS = dict(
    original="原版",
    local="稀疏分组高斯",
    atb="ATB",
    raw="原片",
    net="双层小网络",
    no_hidden="不补隐藏点",
    dense="完整双层高斯",
    cover="二维覆盖率",
    linear="二维分组",
    softz="二维软深度",
    angle="角度透明度",
    memory="仅历史",
    direct="直接跨帧",
    direct_memory="跨帧与历史",
    gradient="单步梯度",
    both="梯度与历史",
    extra="增补位置",
    observed="邻帧取色位置",
    cached="历史独有位置",
    gap="增补影响 ×4",
    delta="历史影响 ×8",
    large="原版 1.5×",
    large_local="分组 1.5×",
    large_direct_memory="跨帧 1.5×",
    pull="原版拉焦",
    pull_local="分组拉焦",
    pull_direct_memory="跨帧拉焦",
)
MODES = {
    "result": (
        "实拍对照",
        ["original", "local", "atb"],
        "看第 12–13 帧右侧斜边和石头上沿。原版、候选与 ATB 的镜头控制沿用上一轮。",
    ),
    "ablation": (
        "增补作用",
        ["no_hidden", "local", "dense"],
        "固定断边与颜色，依次关闭隐藏增补、仅补可能露出的位置、密集铺满两层。",
    ),
    "kernel": (
        "投影与遮挡",
        ["softz", "local", "cover"],
        "相同点与表面属性。右侧二维前投也有按深度分组和覆盖率遮挡。",
    ),
    "memory": (
        "跨帧取色",
        ["local", "direct", "direct_memory"],
        "优先看石头上沿。右侧只用历史补充当前取不到的颜色。",
    ),
    "support": (
        "来源位置",
        ["extra", "observed", "cached"],
        "黄色为增补点，青色为邻帧取色点，粉色为历史独有。标记在中心视点，未按光圈积分。",
    ),
    "effect": (
        "差异放大",
        ["gap", "local", "delta"],
        "左右是绝对差。左侧比较是否补点，右侧比较直接取色后再加历史，黑色表示相同。",
    ),
    "update": (
        "梯度与角度",
        ["gradient", "local", "angle"],
        "左侧只更新隐藏点颜色，右侧只改变混合像素的角度响应。",
    ),
    "large": (
        "1.5 倍",
        ["large", "large_local", "large_direct_memory"],
        "同一组稀疏高斯，扩大光圈后重新投影，未重新预测表面。",
    ),
    "pull": (
        "连续拉焦",
        ["pull", "pull_local", "pull_direct_memory"],
        "按空格播放。第 5 帧起移动焦平面，查看近处岩石和后方山坡的过渡。",
    ),
}
NOTES = """<details class="notice"><summary>实验条件与读法</summary>
<p>局部试验只改变未跟踪的深度断边，使用相同的软分层网络和 32 个光圈采样。稀疏组按最大 1.5 倍的可见范围一次放点，固定焦点、拉焦和扩大光圈共用这组点。</p>
<p>当前邻帧只从四个来源中选取配准可靠的位置。历史最多保留 12 帧，使用估计的局部运动。显示的是实拍画面，没有物理真值。ATB 仅供目视比较。两行的先验可能产生不同的有效虚化半径。</p>
<p>左、中、右的配置可以点标题切换。二维软深度是机制对照，针孔还原有偏差。所有改动均保留为候选。</p></details>"""


def page():
    s = Path(__file__).with_name("step_review.html").read_text()

    def splice(text, left, right, value):
        pos = text.index(left)
        return text[:pos] + value + text[text.index(right, pos) :]

    s = splice(s, "<title>", "</title>", "<title>光圈增补 · 岩石实拍")
    s = splice(
        s,
        "<header>",
        '<button id="full">',
        "<header><h1>光圈增补 · 岩石连续 25 帧</h1><nav>"
        '<a href="../steps/index.html#result">断边分层</a>'
        '<a href="../rock/index.html#source">光晕诊断</a>',
    )
    buttons = "".join(f'<button data-mode="{k}">{v[0]}</button>' for k, v in MODES.items())
    s = splice(s, '<button data-mode="result"', "</nav>", buttons)
    s = splice(s, "<details", "</main>", NOTES)
    presets = {k: v[1:] for k, v in MODES.items()}
    js = (
        "const tags="
        + json.dumps(TAGS, ensure_ascii=False)
        + ";\nconst presets="
        + json.dumps(presets, ensure_ascii=False)
        + ";\n"
    )
    return splice(s, "const tags=", "const config=", js)


def make(args, p, j):
    file = f"{j:05}.npz"
    number = f"{j + 1:02}"
    info = read(args.rays / number / (p + ".json"))
    y, x = info["top"], info["left"]
    roi = np.s_[y : y + 180, x : x + 260]
    crop = np.s_[y - TOP : y - TOP + 180, x : x + 260]
    base = read_frames(args.real / p / "goat" / file)
    ref = base["after"][roi]
    with np.load(args.rays / number / (p + "-inputs.npz")) as z:
        im = dict(original=ref, raw=z["raw"], atb=z["atb"], pull=base["pull"][roi])
    np.testing.assert_array_equal(im["raw"], base["off"][roi])
    with np.load(args.steps / "lenses" / p / "goat" / file) as z:
        im["large"] = z["large"][roi]
    with np.load(args.steps / "real" / p / "goat" / file) as z:
        im["net"] = ref + z["net"][roi]
    with np.load(args.records / p / file) as z:
        for key in z.files:
            if key.startswith("view_"):
                im[key[5:]] = ref + z[key][crop]
            elif key.startswith(("pull_", "large_")):
                im[key] = im[key.split("_")[0]] + z[key][crop]
        for name, field, color in (
            ("extra", "allocation", (248, 194, 44)),
            ("observed", "direct", (40, 230, 199)),
            ("cached", "additional", (250, 76, 144)),
        ):
            a = im["raw"] * 0.55
            a[z[field][crop] > 0] = color
            im[name] = a.round().astype("uint8")
    for name, first, second, gain in (
        ("gap", "no_hidden", "local", 4),
        ("delta", "direct", "direct_memory", 8),
    ):
        im[name] = (abs(im[first].astype("i2") - im[second]) * gain).clip(0, 255).astype("uint8")
    assert set(im) == set(TAGS), set(TAGS) ^ set(im)
    for key, a in im.items():
        assert a.shape == (180, 260, 3)
        save_webp(args.web / f"{number}-{p}-{key}.webp", a[:, :, ::-1])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("steps", "records", "real", "rays", "web"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    args.web.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(make, args, p, j) for p in PRIORS for j in range(25)]
        for job in jobs:
            job.result()
    print("Verified", len(jobs) * len(TAGS), "WebPs")
    with (args.web / "index.html").open("x") as f:
        f.write(page())
