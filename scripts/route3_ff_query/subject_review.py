"""Visualize all disagreements between the archived seed and multi-point input.

Run only after the proposals and decisions are fixed. A separate full-frame
mask panel supports checking whole-object failures, independent of the crop.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from .continuity_review import difference, export_frame, publish
from .davis import rgb_only
from .motion_variants import frame_path
from .overall_real import version_frames
from .stats import read
from .subject_vote import tracks
from .surface_summary import once

NAMES = {
    "swing": "秋千",
    "stroller": "婴儿车",
    "kite-surf": "风筝冲浪",
    "drift-chicane": "漂移赛车",
    "motocross-bumps": "越野摩托",
    "scooter-black": "踏板车",
}
ORDER = ["swing", "stroller", "kite-surf", "drift-chicane", "motocross-bumps", "scooter-black"]
BOXES = {
    "swing": (19, 197, 152),
    "stroller": (13, 273, 221),
    "kite-surf": (13, 186, 127),
    "drift-chicane": (13, 250, 132),
}
NOTES = {
    "swing": "单点落在座板和绳子上。观察左侧白鞋、裤脚与摆动的支架。",
    "stroller": "单点只跟踪车内的小孩，多点包含行人和车架。注意车篷下方的面部，以及手柄和车轮。",
    "kite-surf": "单点主要跟踪水面。多点切换到运动员，标注还包括细绳。",
    "drift-chicane": "外观投票倾向车后烟雾。背景运动检查保留原始车辆选择。切换到“仅按外观换主体”查看反例。",
}
TAGS = dict(
    raw="输入",
    base="原规则",
    chosen="外观与运动",
    candidate="新主体＋局部增层",
    mask="只换主体掩码",
    focus="只换焦点",
    both="仅按外观换主体",
    live="外观换主体＋增层",
    prior="原主体＋局部增层",
    original_mask="单点覆盖",
    new_mask="多点覆盖",
    label="DAVIS 标注",
    delta="换主体前后 × 6",
    effect="保留关联部分 × 6",
    linked="保留关联部分",
    link_live="关联部分＋局部增层",
    protected="最终保护范围",
)


def mark(image, mask):
    # Uniform overlay. No image coordinates enter the track selector.
    r = image.copy()
    r[mask] = np.rint(0.55 * r[mask] + 0.45 * np.array([40, 236, 202])).astype("uint8")
    return r


def support(m):
    return cv2.resize(m.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0


def original(args, k):
    return [
        cv2.resize(a, (1024, 576), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        for a in rgb_only(k, source=args.source)
    ]


def masks(args, k, s, m, j, raw):
    lab = cv2.imread(str(args.source / f"eval/{k}/mask/{j:05}.png"), 0)
    return dict(
        raw=raw,
        original_mask=mark(raw, support(s[j])),
        new_mask=mark(raw, support(m[j])),
        label=mark(raw, support(lab > 127)),
    )


def plate(folder, data, j):
    row = {}
    for code, image in data.items():
        f = folder / f"{j + 1:02}-{code}.webp"
        if not f.is_file():
            resized = cv2.resize(image, (768, 432), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            ok, z = cv2.imencode(".webp", resized, [cv2.IMWRITE_WEBP_QUALITY, 94])
            if not ok:
                raise OSError(f)
            with f.open("xb") as fd:
                fd.write(z)
        row[code] = folder.name + "/" + f.name
    return row


def overview(args, pool):
    choices = read(args.out / "veto-subject/choice.json")
    initial = read(args.out / "subject/choice.json")
    scores = read(args.out / "veto-subject/iou.json")
    assert {a for a, z in choices.items() if not z["previous"]} == set(ORDER)
    items = {}
    for k in ORDER:
        folder = args.page / k
        folder.mkdir(exist_ok=True, parents=True)
        rgb = original(args, k)
        s, m = tracks(args.data / "davis/controls" / k)
        tasks = [pool.submit(plate, folder, masks(args, k, s, m, j, image), j) for j, image in enumerate(rgb)]
        items[k] = dict(
            name=NAMES[k],
            choice=choices[k]["reason"],
            votes=initial[k]["votes"],
            scores=scores["by_clip"][k],
            images=[t.result() for t in tasks],
            start=BOXES.get(k, (13,))[0],
            message=NOTES.get(k, "保留单点追踪，未改变渲染输入。"),
        )
        print(k, flush=True)
    template = Path(__file__).with_suffix(".html").read_text()
    once(
        args.page / "index.html",
        template.replace("__DATA__", json.dumps(items, ensure_ascii=False, allow_nan=False)),
    )


def frames(args, pool):
    source = SimpleNamespace(poles=args.poles, visibility=args.visibility, real=args.real, out=args.prior_run)
    entries = {}
    for name, (first, x, y) in dict(**BOXES, seat=(19, 463, 90)).items():
        k = "swing" if name == "seat" else name
        meta = read(args.out / f"tracking/real/{k}/ready.json")
        add = read(args.out / "links/first.json").get(k, {}).get("co_motion", False)
        if add and not (args.out / f"linked/real/{k}/ready.json").is_file():
            raise FileNotFoundError(k)
        raw = original(args, k)
        s, m = tracks(args.data / "davis/controls" / k)
        item = entries[name] = dict(
            name=NAMES[k] if name != "seat" else "秋千座板",
            series="实拍",
            start=first,
            prior="dpL",
            frames={},
            note=NOTES[k] if name != "seat" else "检查绳子、座板和随人物运动的小物件。图像标注包含多个对象。",
        )
        for p in ("vda", "dpL"):
            dest = args.page / (name + "-" + p)
            dest.mkdir(parents=True, exist_ok=True)
            tasks = []
            for j, image in enumerate(raw):
                z = masks(args, k, s, m, j, image)
                b = version_frames(source, k, p, j)["latest"]
                z["base"] = b
                with np.load(frame_path(args.out / "tracking/real", k, p, j)) as f:
                    for t in meta["arms"]:
                        z[t] = b + f[t]
                file = frame_path(args.local / "deploy/real", k, p, j)
                z["prior"] = b
                if file.is_file():
                    with np.load(file) as f:
                        z["prior"] = b + f["live"]
                z["chosen"] = z["both"] if meta["eligible"] else b
                z["candidate"] = z["live"] if meta["eligible"] else z["prior"]
                z["linked"] = z["chosen"]
                z["link_live"] = z["candidate"]
                final = m[j] if meta["eligible"] else s[j]
                if add:
                    with np.load(frame_path(args.out / "linked/real", k, p, j)) as f:
                        z["linked"] = b + f["both"]
                        z["link_live"] = b + f["live"]
                    final = s[j] | m[j]
                z["protected"] = mark(image, support(final))
                z["delta"] = difference(b, z["chosen"])
                z["effect"] = difference(z["chosen"], z["linked"])
                tasks.append(pool.submit(export_frame, dest, j, z, [x, y, 310, 258]))
            item["frames"][p] = [job.result() for job in tasks]
            print(k, p, flush=True)
    publish(
        args.page,
        "主体选择与成片",
        entries,
        TAGS,
        ["raw", "base", "chosen", "linked"],
        "第三列按外观与相机运动选择整段主体并重新对焦。第四列在持续接触且共同运动时，把旧掩码中的关联部分也保留下来。列头可切换焦点、掩码或局部高斯。",
        link="../subject-vote/index.html",
        link_name="分割范围",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "out", "source", "page"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("visibility", "real", "poles", "prior-run", "local"):
        cli.add_argument("--" + name, type=Path)
    cli.add_argument("--renders", action="store_true")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        (frames if args.renders else overview)(args, pool)
