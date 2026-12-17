"""Separate the effect of a larger selected surface from a changed focus.

Uses the archived first-click alternatives, their identical depth maps and
the corresponding two ATB outputs. No method selection uses annotations.
The separate --group and --detail runs use the prompts in group_local.
"""

import argparse
import json
import time

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from evaluate_davis_vepi import author_module
from route3_ff_atb import ROOT, put
from route3_ff_flicker import correspondence, luma

from route3_ff_motion.camera import NETS, Clip
from route3_ff_motion.camera_report import R3
from route3_ff_motion.camera_review import check_mp4
from route3_ff_motion.reel import badge
from route3_ff_motion.render import Render
from route3_ff_motion.scores import average, full_measure
from route3_ff_motion.stability import HOME, PREVIOUS, read
from route3_ff_motion.validation import check_annotation
from src.ff_alpha import distance
from src.ff_subject import distance_at, pair

ARCHIVE = R3 / "whole"
OUTPUT = HOME / "whole-local"
SIZE = (1024, 576)
EXAMPLES = {"bmx-trees": "林间骑车", "dance-twirl": "旋转舞蹈", "tilt-02": "合成倾斜前景"}
ARM = ("S32", "focus_only", "mask_only", "whole")


def resize_masks(m):
    return np.stack([cv2.resize(a.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0 for a in m])


def display(image, frames, masks, code, i, *, group=False, detail=False):
    # Top left is the original exposure. Only the dedicated mask view is marked up.
    marked = image.copy()
    extended = masks[1] & ~masks[0]
    marked[extended] = (marked[extended] * 0.5 + np.array([38, 232, 201]) * 0.5).round().astype("uint8")
    outlines, _ = cv2.findContours(masks[0].astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(marked, outlines, -1, (255, 255, 255), 2)
    grid = np.zeros((816, 1920, 3), np.uint8)
    grid[:] = [18, 35, 41]
    photos = (image, frames["ATB"], frames["S32"], marked, frames["ATB_whole"], frames["whole"])
    labels = (
        f"{EXAMPLES[code]}  /  原片  {i + 1:02}",
        "ATB · 骑手焦点" if group else "ATB · 默认焦点",
        "轻量 32 点 · 骑手" if group else "轻量 32 点 · 默认选区",
        "白线为原选区，青色为扩展区域",
        "ATB · 骑手和车的共同焦点" if group else "ATB · 整主体焦点",
        "轻量 32 点 · 骑手和车" if group else "轻量 32 点 · 整个主体",
    )
    if detail:
        photos = (
            image,
            frames["ATB"],
            frames["ATB_whole"],
            frames["S32"],
            frames["mask_only"],
            frames["whole"],
        )
        labels = (
            f"林间骑车 · 原片   {i + 1:02} / 25",
            "ATB · 骑手对焦",
            "ATB · 人车共同对焦",
            "32 点 · 只保护骑手",
            "32 点 · 保护人车，骑手对焦",
            "32 点 · 保护人车，共同对焦",
        )
    for j, (img, label) in enumerate(zip(photos, labels, strict=True)):
        x, y = j % 3 * 640, j // 3 * 408
        strip = badge(label, j == 4 if detail else j in (3, 5))
        grid[y : y + 44, x : x + strip.shape[1]] = strip
        grid[y + 44 : y + 404, x : x + 640] = (
            img[120:480, 192:832] if detail else cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
        )
    return grid


@torch.inference_mode()
def check(code, gs, author, *, group=False, detail=False):
    clip = Clip(code)
    if group and code != "bmx-trees":
        raise ValueError("Only bmx-trees has an extra first-frame prompt")
    directory = HOME / ("primary" if detail else "group") if group else OUTPUT
    out = directory / f"{code}.json"
    if out.exists():
        return
    alt = HOME / "group" if group else ARCHIVE / code
    previous = ARCHIVE / code if group else clip.source
    with np.load(alt / "track.npz") as z, np.load((previous if group else clip.root) / "track.npz") as p:
        original = (p["masks"], z["masks"])
        a, b = map(resize_masks, original)
    with np.load(previous / "input/controls.npz") as p:
        if group:
            focus = np.array(read(alt / "focus.json"))
            if detail:
                with np.load(directory / "track.npz") as track:
                    np.testing.assert_array_equal(track["focus_masks"], original[0])
                    np.testing.assert_array_equal(track["masks"], original[1])
                np.testing.assert_array_equal(p["focus"], read(directory / "focus.json"))
        else:
            with np.load(alt / "input/controls.npz") as z:
                np.testing.assert_array_equal(z["q"], p["q"])
                np.testing.assert_array_equal(p["focus"], clip.focus)
                focus = z["focus"]
        fd = np.stack([p["focus"], focus])
        q = np.stack([cv2.resize(v.astype("f") / 255.0, SIZE, interpolation=cv2.INTER_AREA) for v in p["q"]])
    masks = (a, b)
    assert len(a) == len(b) == clip.n and np.any(a != b)
    known = [distance_at(m) for m in masks]
    old = None
    prev = None
    logs = []
    scores = []
    ious = []
    full_ious = []
    film_path = directory / ("OPPO-cyclist.mp4" if detail else code + ".mp4")
    if film_path.exists():
        raise FileExistsError(film_path)
    writer = imageio_ffmpeg.write_frames(
        str(film_path),
        (1920, 816),
        fps=10 if detail else 12,
        quality=None,
        codec="libx264",
        ffmpeg_log_level="error",
        output_params=["-crf", "15", "-preset", "fast", "-threads", "3", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for j in range(clip.n):
            raw = cv2.imread(str(clip.source / f"input/{j + 1:05}.png"))
            source = cv2.resize(raw, SIZE, interpolation=cv2.INTER_AREA)
            frames = {}
            for arm, root in [("ATB", previous), ("ATB_whole", alt)]:
                im = cv2.imread(str(root / f"atb/{j + 1:05d}.png"))
                assert im.shape == source.shape
                frames[arm] = im[:, :, ::-1].copy()
            for k, name in enumerate(ARM):
                use = k // 2
                m = masks[use]
                frames[name] = gs(
                    raw,
                    None,
                    None,
                    m[j],
                    q[j],
                    float(fd[k % 2, j]),
                    strength=clip.strength if clip.synthetic else 0.8 * clip.strength,
                    adjacent=pair(m, j, known[use]),
                    samples=32,
                    scheme="split",
                )["adaptive"]
            writer.send(display(source[:, :, ::-1], frames, (a[j], b[j]), code, j, group=group, detail=detail))
            if clip.synthetic:
                scores.append(clip.score(frames, j))
                with np.load(clip.root / f"frames/{j:03}.npz") as z:
                    target = cv2.resize(z["subject"].astype("f"), SIZE, interpolation=cv2.INTER_AREA) > 0.5
            else:
                truth, edge = check_annotation(code, j + 1)
                if group:
                    full_ious.append(
                        [float((m[j] & truth).sum() / max(1, (m[j] | truth).sum())) for m in original]
                    )
                target = resize_masks(truth[None])[0]
                now = luma(source[:, :, ::-1])
                flow = None if j == 0 else correspondence(old, now)
                row, prev = full_measure(source[:, :, ::-1], distance(target), frames, prev, flow)
                old = now
                reference = author.edge_map(source)
                for name, view in frames.items():
                    row[name]["vepi"] = float(
                        author.correlation(reference, author.edge_map(view[:, :, ::-1].copy()), edge)
                    )
                logs.append(row)
            ious.append([float((m[j] & target).sum() / max(1, (m[j] | target).sum())) for m in masks])
    finally:
        writer.close()
    check_mp4(film_path, clip.n, size=(1920, 816))
    fields = {}
    if clip.synthetic:
        for key in scores[0]:
            samples, sse, nedge, edge = np.sum([v[key] for v in scores], axis=0)
            fields[key] = {
                "PSNR": float(10 * np.log10(samples / sse)),
                "boundary": float(10 * np.log10(nedge / edge)),
            }
        baseline = read(HOME / f"common/{code}.json")
        for key in ("ATB", "S32"):
            np.testing.assert_allclose(fields[key]["PSNR"], baseline["mean"][key]["PSNR"], atol=1.0e-4)
    else:
        vals = average(logs)
        fields = {k: {m: f[m] for m in ("temporal", "core", "far", "vepi")} for k, f in vals.items()}
        if group:
            baseline = read(OUTPUT / f"{code}.json")["metrics"]
            reuse = (("ATB", "ATB_whole"), ("S32", "whole"))
        else:
            baseline = read(HOME / f"common/{code}.json")["metrics"]
            reuse = (("ATB", "ATB"), ("S32", "S32_native"))
        for key, check_key in reuse:
            np.testing.assert_allclose(fields[key]["temporal"], baseline[check_key]["temporal"], atol=1.0e-6)
    result = {
        "n": clip.n,
        "iou_old_new": np.mean(ious, 0).tolist(),
        "mean_abs_focus_delta": float(abs(fd[1] - fd[0]).mean()),
        "metrics": fields,
    }
    if group:
        result["iou_720_old_new"] = np.mean(full_ious, 0).tolist()
        result["metrics"] = {
            {"S32": "rider", "ATB": "ATB_rider", "whole": "group", "ATB_whole": "ATB_group"}.get(k, k): v
            for k, v in fields.items()
        }
    put(out, result)
    print(code, json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", action="store_true", help="Compare whole-subject selection with a second prompt")
    p.add_argument(
        "--detail", action="store_true", help="Verify the first-object focus and export a native fixed crop"
    )
    args = p.parse_args()
    args.group |= args.detail
    start = time.monotonic()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True)
    assert sorted(p.stem for p in ARCHIVE.glob("*.npz")) == sorted(EXAMPLES)
    author = author_module(read(ROOT / "configs/davis-eval-v2.json"))
    gs = Render(
        HOME / "raster",
        {**NETS, "weights": PREVIOUS / "matched/net.pt"},
        ("adaptive",),
        compact=True,
        device_controls=True,
        prune=True,
    )
    for code in ["bmx-trees"] if args.group else EXAMPLES:
        check(code, gs, author, group=args.group, detail=args.detail)
    print(time.monotonic() - start, gs.fast.fallbacks, gs.fast.dense_retries)
