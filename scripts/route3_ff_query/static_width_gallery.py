"""Generate a paired gallery of frozen estimates, references and learned variants.

Include all 30 training-split validation scenes. The initial magnifier maximizes
independently known recoverable exposure. It does not use model scores.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .stats import read
from .surface_summary import once

CATEGORIES = {
    "curved_self_occlusion": "曲面自遮挡",
    "thin_structure": "细结构",
    "large_foreground": "大前景",
    "weak_texture": "弱纹理",
    "multiple_layers": "多层遮挡",
    "complex_layout": "复杂布局",
}
FROZEN = {
    "off": "关闭 Query",
    "on": "跨帧 Query",
    "local": "单帧重训",
    "mute": "关闭取色",
    "shuffle": "打乱取色",
    "push": "二维重训",
    "tent": "二维同权重",
    "skin": "只减薄前层",
    "rear": "只减薄后层",
    "floor": "两层都减薄",
    "apart": "限制两层交叠",
    "smooth": "前层内部限厚",
}
TRAINED = {
    "on": "原跨帧模型",
    "camera": "成片训练",
    "visible": "可见性监督",
    "relative": "相对可见性",
    "ray": "逐光线颜色",
    "both": "颜色和可见性",
    "relative_rgb": "颜色和相对可见性",
    "tent": "二维同初始化",
    "single": "单帧同初始化",
    "tent_native": "二维独立初始化",
    "single_native": "单帧独立初始化",
    "mute": "关闭取色",
    "shuffle": "打乱取色",
    "thin_at_test": "去轴向厚度",
    "tent_at_test": "只换二维投影",
    "raw": "移除 Query 头",
    "all": "换全后层",
    "under": "只换遮挡下后层",
    "depth": "只换遮挡下深度",
    "shape": "只换遮挡下形状",
    "color": "只换遮挡下颜色",
}
FIELDS = ("weighted", "edge", "sharp", "full")
SOURCES = {
    **dict.fromkeys(("all", "under", "depth", "shape", "color"), "compose"),
    "smooth": "frozen",
    "camera": "control",
    "visible": "control",
    "relative": "oriented",
    "ray": "treatment",
    "both": "treatment",
    "tent": "treatment",
    "single": "treatment",
    "relative_rgb": "relative_rgb",
    "tent_native": "native",
    "single_native": "native",
    "raw": "ablation",
    "mute": "ablation",
    "shuffle": "ablation",
    "thin_at_test": "ablation",
    "tent_at_test": "ablation",
}


def webp(path, rgb):
    if rgb.shape != (512, 512, 3) or rgb.dtype != np.uint8:
        raise ValueError(path)
    if path.is_file():
        np.testing.assert_array_equal(cv2.imread(str(path))[:, :, ::-1], rgb)
        return
    ok, v = cv2.imencode(".webp", rgb[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 101])
    if not ok:
        raise ValueError(path)
    with path.open("xb") as f:
        f.write(v.tobytes())


def center(count):
    mass = cv2.boxFilter(count.astype("f"), -1, (128, 128), normalize=False)[64:-64, 64:-64]
    if mass.max() < 1:
        return [256, 256]
    y, x = np.unravel_index(int(mass.argmax()), mass.shape)
    return [int(x) + 64, int(y) + 64]


def one(args, file, items):
    name = file.stem
    stem = name.split("-")[1]
    folder = args.site / stem
    folder.mkdir(parents=True, exist_ok=True)
    source = read(file)
    old = source["seeds"]["1217"]
    meta = dict(id=stem, category=CATEGORIES[source["category"]], strength=source["strength"], cases={})
    with np.load(args.root / f"frames/{name}.npz") as z:
        webp(folder / "input.webp", z["input"])
        for lens in ("near", "far"):
            count = z[lens + "-exposure"]
            case = dict(center=center(count), metrics={})
            for tag in (
                "target",
                *[k for k in items if k == "on" or not args.trained and k in old[lens]["scores"]],
            ):
                webp(folder / (lens + "-" + tag + ".webp"), z[lens + "-" + tag])
                if tag != "target":
                    case["metrics"][tag] = old[lens]["scores"][tag]
            webp(
                folder / (lens + "-exposure.webp"),
                cv2.applyColorMap(
                    np.rint(count.astype(float) * 255.0 / 16).clip(0, 255).astype("uint8"), cv2.COLORMAP_MAGMA
                )[:, :, ::-1],
            )
            meta["cases"][lens] = case
    sources = {}
    for k in items:
        if k in meta["cases"]["near"]["metrics"]:
            continue
        sources.setdefault(SOURCES[k], []).append(k)
    for group, keys in sources.items():
        root = args.second / f"evaluation/{group}/1217"
        data = read(root / f"metrics/{name}.json")["scores"]
        with np.load(root / f"frames/{name}.npz") as z:
            for f in ("near", "far"):
                case = meta["cases"][f]
                for k in keys:
                    webp(folder / (f + "-" + k + ".webp"), z[f + "-" + k])
                    case["metrics"][k] = data[f][k]
    for case in meta["cases"].values():
        assert set(case["metrics"]) == set(items)
        case["metrics"] = {k: [values[q][:2] for q in FIELDS] for k, values in case["metrics"].items()}
    return meta


def run(args):
    cv2.setNumThreads(1)
    keys = TRAINED if args.trained else FROZEN
    if args.methods:
        keys = {k: keys[k] for k in args.methods}
    files = sorted((args.root / "scores").glob("training-*.json"))
    if len(files) != 30:
        raise ValueError("Require all 30 internal scenes")
    with ThreadPoolExecutor(5) as pool:
        records = list(pool.map(lambda f: one(args, f, keys), files))
    defaults = ["camera", "both"] if args.trained else ["off", "on"]
    defaults = args.pair or defaults
    assert set(defaults) <= set(keys)
    doc = dict(scenes=records, methods=keys, defaults=defaults, trained=args.trained)
    data = json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    once(args.site / "data.json", data)
    if not args.images_only:
        src = Path(__file__).with_suffix(".html").read_text()
        once(args.site / "index.html", src.replace("__DATA__", data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("site", "root", "second"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--images-only", action="store_true")
    cli.add_argument("--trained", action="store_true")
    cli.add_argument("--methods", nargs="+")
    cli.add_argument("--pair", nargs=2)
    run(cli.parse_args())
