"""Build synchronized real-video comparisons and lossless inspection patches.

Inputs are archived RGB predictions. A 4-frame grid is shown as a single
H.264 stream. The frame viewer uses independent images for precise seeking.
"""
import argparse
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.ff_video_io import dump

from .davis import EXAMPLES, N
from .motion_review import clip_window
from .motion_sequence import unpack
from .motion_variants import PRIORS, frame_path, read_frames
from .stats import read

TITLES = {"blackswan": "天鹅", "goat": "山羊", "dog": "跑犬", "libby": "隔栏奔跑"}
NAMES = {"vda": "VDA", "dpL": "Depth Pro 2 L"}
SYNTHETIC = {"take-02": (555, 102), "take-09": (560, 162), "take-13": (390, 216),
             "take-19": (552, 206), "take-44": (411, 192)}
ACTIONS = ("focus", "hold", "six", "sweep", "real", "atb", "atb-sweep", "lens", "matched", "synthetic", "pages")
A = "ATB"
DUAL = ("before", "after", A)


def reference(args, p, code, sweep):
    # Keep both priors on the same run. The archived VDA clip remains a
    # separate check in edge_atb, not a silent fallback for a missing file.
    return args.real / ("atb-rack" if sweep else "atb") / p / code


def atb(args, p, code, j, meta, *, sweep=False):
    root = reference(args, p, code, sweep)
    info = read(root / "complete.json")
    expected = meta["sweep" if sweep else "focus"]
    if (any(info[k] != meta[k] for k in ("track", "frames", "k", "clip")) or expected != info["focus"]
            or info["camera"] != "rgb-" + p or info["revision"] != "f7a16959dd219080fb8eec0d32bb9602d8970c22"
            or [info[k] for k in ("seed", "w", "overlap", "decode")] != [0, 4, 2, 2]):
        raise ValueError("Mismatched ATB input " + code)
    bgr = cv2.imread(str(root / f"{j:05}.png"))
    if bgr is None or bgr.shape != (576, 1024, 3):
        raise ValueError((p, code, j))
    return bgr[:, :, ::-1]


def movie_frames(args, p, code, j):
    priors = PRIORS if args.action in ("six", "sweep") else (p,)
    panels = []
    for mode in priors:
        root = args.real / mode / code
        meta = read(root / "ready.json")
        frames = read_frames(root / f"{j:05}.npz")
        if args.action == "focus":
            panels = [(frames[k], tag) for k, tag in zip(
                ("off", "after", "pull", "strong"), ("输入原片", "主体跟焦   1×", "连续拉焦   1×", "连续拉焦   1.5×"),
                strict=True)]
            if j < 5:
                np.testing.assert_array_equal(frames["pull"], frames["after"])
            return panels, meta["phase"][j]
        frames[A] = atb(args, mode, code, j, meta, sweep=args.action == "sweep")
        if args.action == "sweep":
            panels += [(frames[k], NAMES[mode] + "     " + tag) for k, tag in
                       zip(("off", "pull", A), ("输入原片", "修正后 · 拉焦", "ATB · 拉焦"), strict=True)]
        elif args.action == "hold":
            panels = [(frames[k], tag) for k, tag in zip(
                ("off", A, "query", "after"), ("输入原片", "Any-to-Bokeh", "初版 Query", "修正后"),
                strict=True)]
        else:
            panels += [(frames[k], NAMES[mode] + "     " + tag) for k, tag in
                       zip(DUAL, ("修正前", "修正后", "Any-to-Bokeh"), strict=True)]
    return panels, meta["phase"][j] if args.action == "sweep" else None


def video(args, p):
    six = args.action in ("six", "sweep")
    width, height, cols = (624, 351, 3) if six else (800, 450, 2)
    suffix = args.action if six else args.action + "-" + p
    dest = args.web / f"{suffix}.mp4"
    if dest.exists():
        raise FileExistsError(dest)
    font, small = [ImageFont.truetype(str(args.font), n, index=args.font_index) for n in (25, 21)]
    dim = ((width + 8) * cols + 8, 2 * (height + 36) + 60)
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "%dx%d" % dim, "-r", "25/4", "-i", "pipe:0", "-c:v", "libx264", "-profile:v", "high",
           "-pix_fmt", "yuv420p", "-crf", "14", "-threads", "4", "-preset", "fast", "-g", "12", "-an",
           "-movflags", "+faststart", "-y"]
    with tempfile.NamedTemporaryFile(suffix=".mp4", dir=dest.parent) as tmp:
        with subprocess.Popen([*cmd, tmp.name], stdin=subprocess.PIPE) as proc:
            with proc.stdin as stream:
                for i, code in enumerate(EXAMPLES):
                    print(suffix, code, flush=True)
                    for j in range(N):
                        panels, phase = movie_frames(args, p, code, j)
                        canvas = Image.new("RGB", dim, "#09131e")
                        draw = ImageDraw.Draw(canvas)
                        light, muted, accent = "#f4f8fc", "#c2d5e3", "#8de4ce"
                        text = "双先验对照" if six else NAMES[p]
                        draw.text((12, 6), f"{i+1:02}   {TITLES[code]}", fill=light, font=font)
                        draw.text((224, 10), text, fill=accent, font=small)
                        status = "固定跟焦" if phase is None else f"移焦至背景   {phase:.0%}"
                        draw.text((452, 10), status, fill=muted, font=small)
                        if phase is not None:
                            pos = round(690 + 580 * phase)
                            draw.line((690, 27, 1270, 27), fill="#354f65", width=3)
                            draw.line((690, 27, pos, 27), fill=accent, width=3)
                            draw.ellipse((pos-6, 21, pos+6, 33), fill=accent)
                        draw.text((dim[0]-14, 11), f"{j+1:02} / 25", fill=muted, font=small, anchor="rt")
                        for k, (im, caption) in enumerate(panels):
                            x = 8 + (width + 8) * (k % cols)
                            y = 50 + (height + 36) * (k // cols)
                            new = "修正后" in caption or "连续拉焦" in caption
                            draw.text((x+4, y), caption, fill=accent if new else light, font=small)
                            canvas.paste(Image.fromarray(cv2.resize(im, (width, height), interpolation=cv2.INTER_AREA)),
                                         (x, y+34))
                        stream.write(canvas.tobytes())
            if proc.wait():
                raise ValueError("Encoding failed")
        view = cv2.VideoCapture(tmp.name)
        count = 0
        while True:
            ok, bgr = view.read()
            if not ok:
                break
            if bgr.shape[:2] != dim[::-1] or bgr.std() < 10.:
                raise ValueError("Invalid movie frame")
            if count == 6:
                if not cv2.imwrite(str(dest) + ".jpg", cv2.resize(bgr, (dim[0]//2, dim[1]//2))):
                    raise ValueError("Poster")
            count += 1
        rate = view.get(cv2.CAP_PROP_FPS)
        view.release()
        if count != N * len(EXAMPLES) or rate != 6.25:
            raise ValueError((count, rate))
        os.link(tmp.name, dest)
    print("verified", dest.name, count, dim, dest.stat().st_size, flush=True)


def locations(code, mask, j):
    """Two synchronized crops per clip, independent of the result being compared."""
    if code in SYNTHETIC:
        x, y = SYNTHETIC[code]
        return ((x, y), (x, y + 180))
    yy, xx = np.where(mask)
    top = yy.min()
    x = np.median(xx[yy < top + 22])
    if code == "blackswan":
        return ((x + 43, top + 210), (x + 15, top + 32))
    if code == "goat":
        return ((x - 38, top + 46), (160, min(486, 385 + 4 * j)))
    if code == "dog":
        return ((np.median(xx[yy > yy.max()-32]), yy.max()-62), (np.median(xx)-53, np.median(yy)))
    return ((np.median(xx)+25, np.median(yy)-12), (xx.max()-50, np.median(yy)-25))


def write_image(path, rgb, quality=101):
    if rgb.dtype != np.uint8:
        raise TypeError(rgb.dtype)
    image = rgb[:, :, ::-1] if rgb.ndim == 3 else rgb
    if path.exists():
        if quality > 100:
            np.testing.assert_array_equal(cv2.imread(str(path), 1 if rgb.ndim == 3 else 0), image)
        return
    ok, buf = cv2.imencode(".webp", image, [cv2.IMWRITE_WEBP_QUALITY, quality])
    if not ok:
        raise RuntimeError(path)
    if quality > 100:
        np.testing.assert_array_equal(cv2.imdecode(buf, 1 if rgb.ndim == 3 else 0), image)
    with path.open("xb") as f:
        f.write(buf)


def stills(root, views, coords, j):
    root.mkdir(parents=True, exist_ok=True)
    for key, frame in views.items():
        if frame.shape[:2] != (576, 1024):
            raise ValueError(key)
        stem = f"{key}-{j:02}-"
        thumb = cv2.resize(frame, (704, 396), interpolation=cv2.INTER_AREA)
        write_image(root / (stem+"s.webp"), thumb, 88 if thumb.ndim == 3 else 101)
        for name, center in zip(("a", "b"), coords, strict=True):
            write_image(root / (stem+name+".webp"), frame[clip_window(*center)])
        write_image(root / (stem+"n.webp"), frame)


def synthetic(args, code, p, j):
    folder = args.data / "more" / code
    baseline = unpack(frame_path(args.archive / "sequence", code, p, j))[0]
    with np.load(frame_path(args.sequence, code, p, j)) as z:
        after = baseline["motion_gs"] + z[read(args.sequence / code / "complete.json")["method"]]
    raw = cv2.imread(str(folder / f"input/{j+1:05}.png"))
    views = {"raw": cv2.resize(raw, (1024, 576), interpolation=cv2.INTER_AREA)[:, :, ::-1],
             "before": baseline["motion_gs"], "after": after, "query": baseline["on"],
             "truth": np.load(folder / "target.npy", "r")[j],
             "depth": cv2.resize(np.load(folder / f"{p}.npy", "r")[j], (1024, 576),
                                 interpolation=cv2.INTER_AREA),
             "ATB": np.load(folder / f"ATB-cluster-{p}.npy", "r")[j]}
    stills(args.web / "frames" / code / p, views, locations(code, None, j), j)


def still_lens(args, code, p, k, i):
    matched = args.action == "matched"
    src = args.real / p / code / ("lens-matched" if matched else "lens") / f"{k}-{i:02}.npz"
    folder = args.web / ("matched" if matched else "optics") / code / p
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(src) as z:
        image = z["rgb"]
    write_image(folder / f"{k}-{i:02}.webp", image, 92)
    write_image(folder / f"{k}-{i:02}-n.webp", image)


def real_frame(args, code, p, j, meta, track, depth):
    mask = cv2.resize(track[j].astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT)
    if args.action in ("atb", "atb-sweep"):
        name = "ATB" if args.action == "atb" else "rackATB"
        views = {name: atb(args, p, code, j, meta, sweep=args.action == "atb-sweep")}
    else:
        folder = args.real / p / code
        views = read_frames(folder / f"{j:05}.npz")
        views["raw"] = views.pop("off")
        with np.load(folder / f"layers-{j:05}.npz") as z:
            views["alpha"] = z["alpha"]
            views["back"] = z["back"]
            views["near"] = z["near"] if "near" in z else np.zeros_like(mask)
        views["depth"] = cv2.resize(depth[j], (1024, 576), interpolation=cv2.INTER_LINEAR)
        views["mask"] = 255 * mask
    stills(args.web / "frames" / code / p, views, locations(code, mask, j), j)


def pictures(args):
    with ThreadPoolExecutor(args.workers) as pool:
        for code in args.clips or (SYNTHETIC if args.action == "synthetic" else EXAMPLES):
            for p in args.priors:
                if args.action == "synthetic":
                    futures = [pool.submit(synthetic, args, code, p, j) for j in range(N)]
                else:
                    root = args.real / p / code
                    meta = read(root / "ready.json")
                    if args.action in ("lens", "matched"):
                        if args.action == "matched":
                            from .edge_real import matched_gap

                            target = matched_gap(args.real, code)
                            params = read(root / "lens/ready.json")
                            if target == params["gap"] * meta["radius"]:
                                continue
                            params = read(root / "lens-matched/ready.json")
                            np.testing.assert_allclose(params["effective_radius"] * params["gap"], target)
                        else:
                            params = read(root / "lens/ready.json")
                        futures = [pool.submit(still_lens, args, code, p, k, i)
                                   for k in range(len(params["levels"])) for i in range(params["steps"])]
                    else:
                        control = args.data / "davis/controls" / code
                        track = np.load(control / (meta["track"] + ".npy"), "r")
                        if p == "vda":
                            q = np.load(control / "vda.npy", "r")
                        else:
                            with np.load(args.real / "depth" / code / "disparity.npz") as z:
                                q = z["q"]
                        futures = [pool.submit(real_frame, args, code, p, j, meta, track, q) for j in range(N)]
                for job in futures:
                    job.result()
                if args.action == "lens":
                    value = {**params, "gap_px": params["gap"] * meta["radius"], "frame": meta["snapshot"] + 1}
                    path = args.web / "optics" / code / p / "lens.json"
                    if not path.exists():
                        dump(path, value)
                print(args.action, p, code, len(futures), flush=True)


def main(args):
    cv2.setNumThreads(1)
    if args.action in ("atb", "hold"):
        # A provisional gallery may have used archived VDA. Give the matched
        # two-prior rerun its own URLs so a browser never mixes cached frames.
        args.web = args.web / "paired"
    args.web.mkdir(parents=True, exist_ok=True)
    if args.action == "pages":
        for item in Path(__file__).with_name("edge_views").iterdir():
            if item.suffix in (".html", ".css", ".js"):
                with item.open("rb") as source, (args.web / item.name).open("xb") as handle:
                    shutil.copyfileobj(source, handle)
    elif args.action in ("six", "sweep"):
        video(args, None)
    elif args.action in ("hold", "focus"):
        for p in args.priors:
            video(args, p)
    else:
        pictures(args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=ACTIONS)
    for k in ("real", "web", "data", "archive", "sequence"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--font", type=Path, default=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"))
    cli.add_argument("--font-index", type=int, default=2)
    cli.add_argument("--priors", nargs="+", choices=PRIORS, default=PRIORS)
    cli.add_argument("--clips", nargs="+", choices=[*EXAMPLES, *SYNTHETIC])
    cli.add_argument("--workers", type=int, default=5)
    main(cli.parse_args())
