"""Publish local, renderer-generated foci and the 49-frame transfer clip.

Gallery data are paired by exact sensor indices. No neural model is
executed by the page, and no preview is served as the lossless image.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .continuity_review import export_frame, publish
from .edge_review import save_webp
from .stats import read

EXAMPLES = {
    "fence": (
        "libby-dpL",
        26,
        "隔栏跑犬",
        "实拍",
        "先点狗身，再点前面的绿色栏杆，观察两处的清晰度如何改变。",
    ),
    "stag": ("local", 12, "鹿与双杆", "合成", "试着依次点鹿、紫色近杆和绿白后杆。蓝色与橙色显示前后关系。"),
}


def encode(src, dest):
    frame = cv2.imread(str(src))
    if frame is None or frame.shape != (576, 1024, 3):
        raise ValueError(src)
    save_webp(dest.with_suffix(".webp"), frame)
    preview = cv2.resize(frame, (608, 342), interpolation=cv2.INTER_AREA)
    out = dest.with_suffix(".jpg")
    ok, b = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise OSError(out)
    if out.exists():
        if out.read_bytes() != b.tobytes():
            raise FileExistsError(out)
    else:
        out.write_bytes(b.tobytes())


def pick_map(scene, dest):
    with np.load(scene) as z:
        if z["format"].tolist() != [3]:
            raise ValueError("Expected ordered LocalGS")
        t = np.ones_like(z["front_disparity"])
        rows = []
        colors = []
        for name in ("blocker", "front", "middle", "rear"):
            tex = z[name + "_texture"]
            a = tex[3] if len(tex) == 4 else 1.0
            rows.append(t * a)
            colors.append(z[name + "_disparity"])
            t = t * (1 - a)
    mass = np.stack(rows)
    np.testing.assert_allclose(mass.sum(0), 1, atol=3e-6)
    idx = mass.argmax(0)
    d = np.take_along_axis(np.stack(colors), idx[None], 0)[0]
    # RGB bytes are decoded losslessly on an offscreen canvas. The red
    # channel uses 1/64 units, G stores the layer and B its visibility.
    lookup = np.stack([np.rint(d * 64).clip(0, 255), idx, (255 * mass.max(0)).round()], -1).astype("uint8")
    save_webp(dest / "pick.webp", lookup[:, :, ::-1])
    tint = np.array([[255, 153, 72], [242, 238, 226], [74, 194, 236], [24, 40, 57]], "f")
    overlay = np.einsum("chw,ci->hwi", mass, tint).clip(0, 255).round().astype("uint8")
    save_webp(dest / "order.webp", overlay[:, :, ::-1])


def gallery(root, page, extra):
    info = {}
    for name, (folder, j, title, domain, hint) in EXAMPLES.items():
        local = root / folder
        assets = page / name
        assets.mkdir(exist_ok=True, parents=True)
        meta = read(local / "run.json")
        snap = next(k for k in meta["scenes"] if k["file"] == f"scene-{j:05}.npz")
        pick_map(local / snap["file"], assets)
        files = {}
        for tag in ["lens", "extra"] if extra else ["lens"]:
            src = root / (folder + "-" + tag)
            view = read(src / "settings.json")
            for frame in view["frames"]:
                f, a = frame["focus"], frame["scale"]
                if f * 16 != round(f * 16):
                    # Additionally rendered to check bit-exact reconstruction.
                    if f == snap["focus"]:
                        baseline = (
                            local / f"take-{meta['scales'].index(a):02}/{j:05}.png"
                            if a in meta["scales"]
                            else None
                        )
                        if baseline:
                            np.testing.assert_array_equal(
                                cv2.imread(str(baseline)), cv2.imread(str(src / frame["file"]))
                            )
                    continue
                files[round(f * 16), round(a * 4)] = src / frame["file"]
        n = max(i for i, _ in files)
        assert set(files) == {(i, a) for i in range(n + 1) for a in range(7)}
        raw = cv2.imread(str(local / f"take-00/{j:05}.png"))
        todo = []
        for (f, a), file in files.items():
            if a == 0:
                np.testing.assert_array_equal(raw, cv2.imread(str(file)))
                if f:
                    continue
            target = assets / f"f{f}-a{a}"
            if extra and f <= 28 and target.with_suffix(".webp").exists():
                continue
            todo.append((file, target))
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(lambda v: encode(*v), todo))
        info[name] = dict(
            title=title, kind=domain, frame=j + 1, max=n, hint=hint, settings=len(files), source=folder
        )
        print(name, len(files), flush=True)
    return info


def movie(root, page):
    sources = {
        "raw": ("libby-dpL", 0),
        "base": ("libby-old", 0),
        "follow": ("libby-follow", 0),
        "one": ("libby-dpL", 1),
        "strong": ("libby-dpL", 2),
    }
    dst = page / "frames"
    dst.mkdir(parents=True, exist_ok=True)
    for f, _ in sources.values():
        assert read(root / f / "run.json")["frames"] == 49

    def pack(j):
        images = {
            key: cv2.imread(str(root / f / f"take-{i:02}/{j:05}.png"))[:, :, ::-1]
            for key, (f, i) in sources.items()
        }
        images["effect"] = (
            (cv2.absdiff(images["base"], images["follow"]).astype("i") * 8).clip(0, 255).astype("uint8")
        )
        images["delta"] = cv2.absdiff(images["raw"], images["base"])
        return export_frame(dst, j, images, [307, 203, 332, 254])

    with ThreadPoolExecutor(5) as pool:
        data = list(pool.map(pack, range(49)))
    tags = dict(
        raw="输入原片",
        base="原版跟焦",
        follow="局部增层 · 跟焦",
        one="连续拉焦 · 1×",
        strong="连续拉焦 · 1.5×",
        effect="两版跟焦差异 × 8",
        delta="原片与原版差异",
    )
    sets = {
        "pull": dict(
            name="隔栏跑犬 · 连续拉焦",
            series="实拍",
            prior="dpL",
            start=27,
            frames={"dpL": data},
            note="原始 49 帧 RGB，采用同一份主体与 DP2 L 深度。第 9 到 41 帧从主体平滑拉向远景。用跟焦列区分对焦变化与原片抖动。",
        )
    }
    publish(
        page,
        "隔栏跑犬 · 第 27 帧",
        sets,
        tags,
        ["raw", "follow", "one", "strong"],
        "左上角选择列名可切换原版跟焦。1× 的主体到远景参考半径是 6.4 px。第 27 帧的高斯场景可在镜头页重新对焦。",
        link="../surface/index.html#fence",
        link_name="点选对焦",
    )


def run(args):
    cv2.setNumThreads(1)
    if args.movie:
        movie(args.root, args.page)
        return
    info = gallery(args.root, args.page, args.extra)
    if args.images_only:
        return
    out = args.page / "index.html"
    data = (
        Path(__file__)
        .with_name("surface_demo.html")
        .read_text()
        .replace("__SCENES__", json.dumps(info, ensure_ascii=False))
    )
    if out.exists():
        assert out.read_text() == data
    else:
        out.write_text(data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "page"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--movie", action="store_true")
    cli.add_argument("--images-only", action="store_true")
    cli.add_argument("--extra", action="store_true")
    run(cli.parse_args())
