"""Small synchronized evidence for the new near-layer experiment.

All patches are taken at one location per comparison. The visual-selection
rule runs after inference, including selection of high-error examples.
No pixels in the method image are touched by a diagnostic overlay.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from route3_ff_motion.camera import NETS, Clip
from route3_ff_motion.camera_review import url
from route3_ff_motion.near_eval import BASE
from route3_ff_motion.near_probe import CODES, common
from route3_ff_motion.render import Render, restore
from route3_ff_motion.stability import HOME, PREVIOUS, encoded, read
from src.ff_near import NearLayer, render_ablation

GALLERY = HOME / "comparison"


def cases():
    # Short frame numbers and shot names refer to the decoded sequence,
    # which is one-based in the evidence viewer.
    yield "libby", [26, 27, 28], "隔栏", "沿用先前标出的栏杆位置。原片里也有浅色斜纹。"
    names = ["绿杆 · 浅色毛发", "绿杆 · 深色毛发", "紫杆", "红杆"]
    for code, title in zip(CODES, names, strict=True):
        yield code, [6], title, "同一合成片段的中央帧。观察杆边、毛发和焦外颜色的过渡。"
    yield "sequence-12", [6], "白花", "背景中的花瓣被估成近景。裁块取未加两侧约束时变化最大的区域。"
    for code, name in [("mallard-water", "水面"), ("scooter-black", "踏板车"), ("dog-agility", "障碍跑犬")]:
        stats = read(BASE / f"support/{code}-detail.json")
        end = max(
            range(1, len(stats)), key=lambda i: stats[i]["visible"]["temporal"] - stats[i]["S32"]["temporal"]
        )
        yield (
            code,
            [end, end + 1],
            name,
            "选取未加两侧约束时轮廓时序退步最大的一对帧，裁块取后帧改动最集中的区域。",
        )


def patch(outputs):
    height, width = outputs["raw"].shape[:2]
    d = np.abs(outputs["visible"].astype("f") - outputs["S32"]).mean(2)
    ux, uy = 240, 184
    _, _, _, (x, y) = cv2.minMaxLoc(cv2.boxFilter(d, -1, (ux, uy), borderType=cv2.BORDER_CONSTANT))
    return max(0, min(x - ux // 2, width - ux)), max(0, min(y - uy // 2, height - uy)), ux, uy


def packet(clip, net, renderer, number):
    idx = number - 1
    im, m, q, fd, adj = clip.frame(idx)
    base = renderer(
        im,
        None,
        None,
        m,
        q,
        fd,
        adjacent=adj,
        strength=clip.strength,
        samples=32,
        scheme="split",
        keep_float=True,
    )["adaptive"]
    bgr = common(im) if clip.synthetic else im
    views, _, _ = render_ablation(net, bgr, m, (q - fd) * clip.strength, base, renderer.fast, plates="cross")
    out = {k: encoded(x) for k, x in views.items()}
    out["raw"] = bgr[:, :, ::-1].copy()
    other = cv2.imread(str(clip.source / f"atb/{number:05}.png"))
    assert other.shape == (576, 1024, 3)
    if not clip.synthetic:
        other = cv2.resize(other, (1280, 720), interpolation=cv2.INTER_CUBIC)
    out["ATB"] = other[:, :, ::-1].copy()
    if clip.synthetic:
        with np.load(clip.root / f"frames/{idx:03}.npz") as f:
            out["ref"] = common(f["ref"])
        if clip.code in CODES:
            expected = cv2.imread(str(HOME / f"pole/{clip.code}-cross-near.png"))[:, :, ::-1]
            loc = round(0.8 * read(clip.root / "scene.json")["pole_x"])
            probe = np.hstack(
                [
                    out[key][110:466, loc - 40 : loc + 41]
                    for key in ["ref", "S32", "visible", "cross_gs", "cross_pull"]
                ]
            )
            np.testing.assert_array_equal(probe, expected)
    else:
        prev = BASE / f"cross/{clip.code}-{number:03}.npz"
        if prev.exists():
            with np.load(prev) as a:
                y, x, h, w = a["box"]
                for key in ["S32", "visible", "cross_gs", "cross_pull"]:
                    np.testing.assert_array_equal(out[key][y : y + h, x : x + w], a[key])
    return out


@torch.inference_mode()
def build():
    dest = GALLERY / "index.html"
    if dest.exists():
        raise FileExistsError(dest)
    GALLERY.mkdir(exist_ok=True)
    net = restore(NearLayer(), BASE / "net.pt")
    renderer = Render(
        HOME / "raster",
        {**NETS, "weights": PREVIOUS / "matched/net.pt"},
        ("adaptive",),
        device_controls=True,
        prune=True,
        compact=True,
    )
    entries = []
    for code, numbers, title, note in cases():
        clip = Clip(code)
        frames = [packet(clip, net, renderer, i) for i in numbers]
        u = frames[-1]["raw"]
        if code in CODES:
            middle = round(0.8 * read(clip.root / "scene.json")["pole_x"])
            box = (middle - 88, 140, 176, 296)
        elif code == "libby":
            with np.load(BASE / "cross/libby-027.npz") as data:
                y, x, h, w = map(int, data["box"])
            box = (x, y, w, h)
        else:
            box = patch(frames[-1])
        x, y, w, h = box
        sl = np.s_[y : y + h, x : x + w]
        packet_list = []
        for frame in frames:
            height, width = u.shape[:2]
            context = cv2.resize(frame["raw"], (384, 216), interpolation=cv2.INTER_AREA)
            packet_list.append(
                {"images": {k: url(v[sl]) for k, v in frame.items()}, "context": url(context, ".jpg")}
            )
        entries.append(
            {
                "key": code,
                "title": title,
                "note": note,
                "numbers": numbers,
                "ref": clip.synthetic,
                "box": [x / width, y / height, w / width, h / height],
                "frames": packet_list,
            }
        )
        print(code, box, flush=True)
    page = Path(__file__).with_suffix(".html").read_text()
    assert page.count("__FRAMES__") == 1 and not renderer.fast.fallbacks
    with dest.open("x") as f:
        f.write(page.replace("__FRAMES__", json.dumps(entries, ensure_ascii=False, separators=(",", ":"))))
    print("Created", dest.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    build()
