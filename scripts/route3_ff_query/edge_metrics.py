"""Quantify filtered versus still-visible details and motion in fixed image regions.

As well as the existing residual-to-input temporal measure, report direct
frame differences on the same input flow. Both can improve through excessive
blur, so retain a foreground texture check and paired GT metrics separately.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from src.ff_alpha import distance
from src.ff_edge_repair import SELECTED
from src.ff_video_io import dump

from .davis import EXAMPLES
from .davis_score import frame, temporal
from .edge_score import safety, zones
from .stats import read


def read_clip(archive, folders, code, j):
    path = f"{code}/{j:05}.npz"
    with np.load(archive / "real-matched" / path) as data:
        original = data["off"] + data["recovered"]
    arms = {"on": original}
    for directory in folders:
        with np.load(directory / path) as variants:
            for arm in variants.files:
                name = "guard" if arm == "delta" else arm
                if name in arms:
                    raise ValueError("Repeated candidate " + name)
                arms[name] = original + variants[arm]
    return arms


def areas(coords, code, j, annotation):
    masks = {"core": annotation > 4, "edge": abs(annotation) <= 4, "outside": (annotation <= -3) & (annotation >= -12)}
    if code in ("blackswan", "goat"):
        with np.load(coords / "crops" / code / f"{j+1:02}.npz") as saved:
            a = {k: saved[k] for k in ("box", "dist")}
        _, _, left, top = a["box"]
        h, w = a["dist"].shape
        crop = np.s_[top:top+h, left:left+w]
        for name, region in zones(a, annotation, code).items():
            mask = np.zeros_like(annotation, dtype=bool)
            mask[crop] = region
            masks[name] = mask
        yy, xx = np.indices((h, w))
        band = ((xx < 148) & (xx > 53) & (yy > 40) & (yy < 95) if code == "goat" else
                (yy > 175) & (yy < 260) & (xx > 80))
        for name, zone in {"rim": abs(a["dist"]) <= 1.5,
                           "missed": (annotation[crop] > 0) & (a["dist"] < 0)}.items():
            masks[name] = np.zeros_like(annotation, dtype=bool)
            masks[name][crop] = band & zone
    return masks


def luma(img):
    return cv2.cvtColor(img.astype("f"), cv2.COLOR_RGB2GRAY)


def warp(field, uv):
    return cv2.remap(field, uv, None, cv2.INTER_LINEAR)


def assess(args, code, *, loader=None):
    def trace():
        previous = None
        for j in range(25):
            images = read_clip(args.archive, args.arms, code, j) if loader is None else loader(j)
            lab = args.source / "eval" / code
            original = frame(lab / f"rgb/{j:05}.jpg")
            annotation = cv2.imread(str(lab / f"mask/{j:05}.png"), 0)
            masks = areas(args.trace, code, j, distance(
                cv2.resize(annotation, (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 127))
            gray = {k: luma(pic) for k, pic in images.items()}
            gray["input"] = original.astype("f")
            visible = {k: abs(g - cv2.GaussianBlur(g, (0, 0), 1.15)) for k, g in gray.items()}
            baseline = gray["on"] if "on" in gray else gray["before"]
            delta = {k: abs(g - baseline) for k, g in gray.items()}
            row = {}
            if previous:
                prior_frame, prior_masks, prior = previous
                uv, valid = temporal(prior_frame, original)
                changes = {k: abs(prior[k] - warp(g, uv)) for k, g in gray.items()}
            for name, roi in masks.items():
                mask = roi
                if previous:
                    both = valid & prior_masks[name] & (warp(roi.astype("f"), uv) > 0.99)
                row[name] = {
                    "n": int(mask.sum()), "pairs": int(both.sum()) if previous else 0,
                    "sums": {
                        k: [float(visible[k][mask].sum(dtype="d")), int((visible[k][mask] > 5).sum()),
                            float(delta[k][mask].sum(dtype="d")), int((delta[k][mask] > 5).sum()),
                            float(changes[k][both].sum(dtype="d")) if previous else 0.]
                        for k in gray
                    },
                }
            yield row
            previous = original, masks, gray

    frames = list(trace())
    summary = {}
    for key in frames[0]:
        rows = [f[key] for f in frames]
        pixels = sum(r["n"] for r in rows)
        count = sum(r["pairs"] for r in rows)
        result = {}
        for name in rows[0]["sums"]:
            a = np.array([r["sums"][name] for r in rows]).sum(0)
            per_frame = [r["sums"][name][0] / r["n"] for r in rows if r["n"]]
            per_pair = [r["sums"][name][4] / r["pairs"] for r in rows if r["pairs"]]
            result[name] = {
                "detail": np.mean(per_frame) if per_frame else None, "strong": int(a[1]),
                "change": a[2] / pixels if pixels else None, "n_changed": int(a[3]),
                "warp": a[4] / count if count else None,
                "pair_p95": np.percentile(per_pair, 95) if per_pair else None,
            }
        summary[key] = {"pixels": pixels, "pairs": count, "arms": result}
    dump(args.out / (code + ".json"), frames)
    return summary


def preservation_regions(args, code, author, files, scores):
    """Attribute the PNG correlation change to the annotation and its added ring.

    Swap Sobel magnitudes rather than recomputing derivatives across a new seam.
    Average both update orders, as correlation is not additive across regions.
    """
    lab = args.source / "eval" / code
    areas = {"reference_mask": [], "eroded4": [], "added_ring": []}
    attributions = []
    for j in range(25):
        raw = cv2.resize(cv2.imread(str(lab / f"rgb/{j:05}.jpg")), (1024, 576), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(cv2.imread(str(lab / f"mask/{j:05}.png"), 0), (1024, 576), interpolation=cv2.INTER_LINEAR)
        core = mask > 127
        region = cv2.dilate(mask, np.ones((5, 5), "uint8")) > 127
        common = author.edge_map(raw)
        arms = {k: author.edge_map(cv2.imread(str(d / f"{j:05}.png"))) for k, d in files.items()}
        for key, selection in (("reference_mask", core), ("eroded4", distance(core) > 4),
                               ("added_ring", region & ~core)):
            areas[key].append({k: author.correlation(common, v, selection) for k, v in arms.items()})
        a, b = arms["before"], arms["after"]
        old, new = [author.correlation(common, value, region) for value in (a, b)]
        np.testing.assert_allclose([old, new], [scores[k]["frame_png"][j] for k in ("before", "after")], atol=1e-10)
        inside, outside = [author.correlation(common, value, region)
                           for value in (np.where(core, b, a), np.where(core, a, b))]
        contribution = (inside - old + new - outside) / 2
        attributions.append([contribution, new-old-contribution])
    detail = {key: {arm: np.mean([r[arm] for r in values]) for arm in files}
              for key, values in areas.items()}
    detail["png_delta_inside_ring"] = np.mean(attributions, 0).tolist()
    return detail


def sharpness(args, code):
    """Use the registered VEPI entry point. Do not keep a second set of RGB arrays."""
    import imageio_ffmpeg
    from evaluate_davis_vepi import author_module, scores

    cfg = read(Path(__file__).resolve().parents[2] / "configs/davis-eval-v2.json")
    cfg["vepi"]["author_repository"] = str(args.vepi_repo.resolve())
    cfg["derived"] = str(args.source.resolve())
    if imageio_ffmpeg.__version__ != cfg["vepi"]["codec"]["imageio_ffmpeg"]:
        raise ValueError("Use the registered imageio-ffmpeg version")
    module = author_module(cfg)
    root = args.out / "vepi"
    root.mkdir(exist_ok=True, parents=True)
    out = {}
    with TemporaryDirectory(dir=root) as work:
        temp = Path(work)
        folders = {}
        for name in ("before", "after"):
            (temp / name).mkdir()
        for j in range(25):
            vals = read_clip(args.archive, args.arms, code, j)
            for mode, key in (("before", "on"), ("after", SELECTED)):
                dest = temp / mode / f"{j:05}.png"
                if not cv2.imwrite(str(dest), vals[key][:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(dest)
        for key in ("before", "after", "ATB"):
            directory = args.data / "davis/renders/autoATB" / code if key == "ATB" else temp / key
            folders[key] = directory
            out[key] = scores(cfg, code, directory, temp / (key + ".mp4"), module)
        detail = preservation_regions(args, code, module, folders, out)
    dump(root / (code + ".json"), out)
    dump(root / (code + "-regions.json"), detail)
    return {k: {m: v[m] for m in ("VEPI_public_mp4", "VEPI_png")} for k, v in out.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "source", "trace", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--arms", nargs="+", type=Path, required=True)
    parser.add_argument("--synth", type=Path, help="Score a complete 48-clip 3-frame comparison")
    parser.add_argument("--vepi-repo", type=Path, help="Only calculate VEPI using the pinned evaluation code")
    parser.add_argument("--data", type=Path, help="Source of the frozen comparison PNGs for VEPI")
    parser.add_argument("--clips", nargs="+", choices=EXAMPLES, default=EXAMPLES)
    args = parser.parse_args()
    if args.vepi_repo and not args.data:
        parser.error("--data is required for VEPI")
    cv2.setNumThreads(1)
    summary = {}
    for clip in args.clips:
        summary[clip] = sharpness(args, clip) if args.vepi_repo else assess(args, clip)
        print(clip, list(summary[clip]), flush=True)
    dump(args.out / "summary.json", summary)
    if args.synth:
        arms = read(args.synth / "take-00" / "scores.json")["vda"]["total"]
        stats = {arm: safety(args.synth, arm)["synthetic"] for arm in arms if arm != "on"}
        dump(args.out / "synthetic.json", stats)
