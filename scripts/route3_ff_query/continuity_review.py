"""Synchronized project viewer. Keep the crops in exact RGB8 for pixel comparisons."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from .continuity_inputs import parser
from .continuity_render import reference
from .continuity_select import sequence
from .edge_review import save_webp
from .motion_variants import frame_path
from .overall_real import comparison_frame
from .stats import read

# The positions only choose display crops. Every method sees the same window.
EXAMPLES = {
    "libby": (
        "隔栏跑犬",
        "vda",
        23,
        532,
        6,
        "上方的网格、树叶与斜杆可能连在一起。可切换差异图看哪些位置发生了变化。",
    ),
    "dog-agility": (
        "绕杆",
        "dpL",
        4,
        474,
        330,
        "重点看红白杆和落地处。两种跨帧处理都沿用上一版的整杆处理，保留这个未解决的例子。",
    ),
    "horsejump-high": (
        "马术跳栏",
        "vda",
        4,
        512,
        356,
        "看右侧的障碍物边缘。确认主体两侧的遮挡关系后，这段保持原样。",
    ),
    "take-18": (
        "双杆与瀑布",
        "dpL",
        18,
        484,
        190,
        "看右侧细杆，尤其第 17 至 19 帧。切换到 VDA，比较两种深度输入各自的限制。",
    ),
    "take-32": (
        "背景立柱",
        "vda",
        15,
        51,
        350,
        "没有近处的遮挡杆。第 9 至 16 帧，直接延续误改了建筑的立柱。",
    ),
    "take-42": ("斜杆与招牌", "vda", 24, 441, 8, "观察画面中间的斜杆，尤其是它与主体上方背景相交的部分。"),
    "elephant": (
        "大象",
        "dpL",
        6,
        427,
        190,
        "观察与主体相邻的竖向边缘，辨别附近物体能否作为前后关系的依据。",
    ),
}
LABELS = dict(
    raw="原片",
    atb="ATB",
    base="上一版",
    loose="放宽距离",
    forward="单向延续",
    track="双向延续",
    cross="遮挡确认后延续",
    gt="光学参考",
    delta="双向与上一版差异 × 6",
    effect="确认与上一版差异 × 6",
)


def save_pair(dest, stem, image, box):
    x, y, w, h = box
    preview = cv2.resize(image, (512, 288), interpolation=cv2.INTER_AREA)
    file = dest / (stem + "-s.webp")
    ok, buf = cv2.imencode(".webp", preview[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 91])
    if not ok:
        raise ValueError(file)
    if file.is_file():
        if file.read_bytes() != buf.tobytes():
            raise FileExistsError(file)
    else:
        file.write_bytes(buf.tobytes())
    save_webp(dest / (stem + "-z.webp"), image[y : y + h, x : x + w, ::-1])


def export_frame(folder, index, images, box):
    unique = {}
    mapping = {}
    for k, v in images.items():
        assert v.shape == (576, 1024, 3) and v.dtype == np.uint8
        for prev, other in unique.items():
            if v is other or np.array_equal(other, v):
                mapping[k] = mapping[prev]
                break
        else:
            unique[k] = v
            stem = f"{index + 1:02}-{k}"
            save_pair(folder, stem, v, box)
            mapping[k] = folder.name + "/" + stem
    return dict(box=box, path=mapping)


def publish(
    root, title, clips, labels, order, description, link="../overall/index.html", link_name="整体指标"
):
    info = dict(
        title=title,
        clips=clips,
        labels=labels,
        order=order,
        description=description,
        link=link,
        linkName=link_name,
    )
    page = (
        Path(__file__)
        .with_name("continuity_review.html")
        .read_text()
        .replace("__PAYLOAD__", json.dumps(info, ensure_ascii=False, separators=(",", ":")))
    )
    dest = root / "index.html"
    if dest.is_file() and dest.read_text() != page:
        raise FileExistsError(dest)
    if not dest.exists():
        dest.write_text(page)


def difference(a, b):
    return (cv2.absdiff(a, b).astype("i") * 6).clip(0, 255).astype("uint8")


def load_delta(args, code, p, j, base, group, keys):
    file = frame_path(args.out / group / args.series, code, p, j)
    if not file.is_file():
        return {k: base for k in keys}
    with np.load(file) as z:
        return {k: base + z[k] for k in keys}


def one(args, code, workers):
    name, prior, start, x, y, note = EXAMPLES[code]
    is_real = not code.startswith("take-")
    args.series = "real" if is_real else "synth"
    for group in ("render", "guarded"):
        assert read(args.out / group / args.series / code / "ready.json")["frames"] == 25
    video = sequence(args, code)
    src = SimpleNamespace(real=args.real, out=args.prior_run)
    entry = dict(
        name=name, start=start, prior=prior, note=note, series="实拍" if is_real else "合成", frames={}
    )
    order = args.data / "more" / code
    if not is_real:
        target = np.load(order / "target.npy", mmap_mode="r")
    for p in ("dpL", "vda"):
        folder = args.page / (code + "-" + p)
        folder.mkdir(exist_ok=True, parents=True)
        if not is_real:
            atb = np.load(order / f"ATB-cluster-{p}.npy", mmap_mode="r")
        jobs = []
        done = []
        for j in range(len(video)):
            base = reference(args, code, p, j)
            imgs = dict(raw=video[j], atb=comparison_frame(src, code, p, j) if is_real else atb[j], base=base)
            if not is_real:
                imgs["gt"] = target[j]
            imgs.update(load_delta(args, code, p, j, base, "render", ["loose", "forward", "track"]))
            imgs.update(load_delta(args, code, p, j, base, "guarded", ["cross"]))
            imgs["effect"] = difference(base, imgs["cross"])
            imgs["delta"] = difference(base, imgs["track"])
            if len(jobs) >= 7:
                done.append(jobs.pop(0).result())
            jobs.append(workers.submit(export_frame, folder, j, imgs, [x, y, 284, 216]))
        entry["frames"][p] = done + [f.result() for f in jobs]
        print(code, p, flush=True)
    return entry


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--poles", type=Path, required=True)
    cli.add_argument("--page", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    cfg = cli.parse_args()
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(cfg.workers) as pool:
        clips = {code: one(cfg, code, pool) for code in cfg.clips}
    publish(
        cfg.page,
        "前景遮挡与跨帧延续",
        clips,
        LABELS,
        ["raw", "base", "track", "cross"],
        "每段 25 帧。上排为缩小预览，下排为无损局部。实拍没有光学真值，ATB 使用相同的主体与深度输入。",
    )
