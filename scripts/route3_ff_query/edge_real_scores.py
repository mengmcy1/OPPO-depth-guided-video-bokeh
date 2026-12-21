"""Verify real contour scores for both priors. Only this evaluator opens labels."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import imageio_ffmpeg
import numpy as np
from evaluate_davis_vepi import author_module, scores

from src.ff_video_io import dump

from .davis import EXAMPLES, N
from .davis_score import region_metrics
from .edge_media import atb
from .edge_metrics import assess, preservation_regions
from .motion_variants import PRIORS, read_frames
from .stats import read

ARMS = ("before", "after", "query", "ATB")


def evaluate(args, code, p, cfg, module, folder):
    root = args.real / p / code
    meta = read(root / "ready.json")
    track = np.load(args.data / "davis/controls" / code / (meta["track"] + ".npy"), "r")
    print(p, code, flush=True)
    measures = {}
    rgb = []
    grayscale = []
    keys = ("before", "ATB") if args.atb else ARMS[:-1]
    with TemporaryDirectory(dir=folder) as work:
        temp = Path(work)
        dirs = {k: temp / k for k in keys}
        for path in dirs.values():
            path.mkdir()
        for j in range(N):
            frames = read_frames(root / f"{j:05}.npz")
            if args.atb:
                frames["ATB"] = atb(args, p, code, j, meta)
            rgb.append({k: frames[k] for k in keys})
            grayscale.append({k: cv2.cvtColor(frames[k], cv2.COLOR_RGB2GRAY) for k in keys})
            for key, directory in dirs.items():
                if not cv2.imwrite(str(directory / f"{j:05}.png"), frames[key][:, :, ::-1],
                                   [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(directory)
        for key in keys:
            measures[key] = scores(cfg, code, dirs[key], temp / (key + ".mp4"), module)
        if not args.atb:
            partition = preservation_regions(args, code, module, dirs, measures)
            dump(folder / "attribution.json", partition)
    dump(folder / "vepi.json", measures)
    regions = region_metrics(args.source / "eval" / code, track, grayscale.__getitem__)
    dump(folder / "regions.json", regions)
    diagnostic = SimpleNamespace(out=folder, source=args.source, trace=args.trace)
    details = assess(diagnostic, code, loader=rgb.__getitem__)
    dump(folder / "details.json", details)
    summary = {}
    for key in keys:
        entry = {k: measures[key][k] for k in ("VEPI_public_mp4", "VEPI_png")}
        for zone in ("core", "boundary", "exterior"):
            entry.update({zone + "_" + i: regions["areas"][zone][key][i] for i in ("texture", "change")})
        for zone in ("core", "edge", "outside", "water", "head", "horn", "gap", "rim", "missed"):
            if zone not in details:
                continue
            for info in ("detail", "warp"):
                entry[zone + "_" + info] = details[zone]["arms"][key][info]
        summary[key] = entry
    dump(folder / "values.json", summary)


def reduce(out):
    combined = {}
    for p in PRIORS:
        entries = {}
        for code in EXAMPLES:
            first = read(out / "ours" / p / code / "values.json")
            second = read(out / "atb" / p / code / "values.json")
            if first["before"] != second["before"]:
                raise ValueError((p, code, "Scoring drift"))
            entries[code] = {**first, "ATB": second["ATB"]}
        rows = list(entries.values())
        fields = sorted(set.intersection(*(set(x[arm]) for x in rows for arm in ARMS)))
        mean = {arm: {k: np.mean([x[arm][k] for x in rows]) for k in fields} for arm in ARMS}
        combined[p] = {"clips": entries, "mean": mean}
    dump(out / "summary.json", combined)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("real", "source", "data", "trace", "vepi-repo", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--atb", action="store_true")
    cli.add_argument("--summary", action="store_true")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    if args.summary:
        reduce(args.out)
    else:
        cfg = read(Path(__file__).resolve().parents[2] / "configs/davis-eval-v2.json")
        cfg["vepi"]["author_repository"] = str(args.vepi_repo.resolve())
        cfg["derived"] = str(args.source.resolve())
        if imageio_ffmpeg.__version__ != cfg["vepi"]["codec"]["imageio_ffmpeg"]:
            raise ValueError("Wrong encoder")
        author = author_module(cfg)
        for prior in PRIORS:
            for clip in EXAMPLES:
                dest = args.out / ("atb" if args.atb else "ours") / prior / clip
                if not (dest / "values.json").exists():
                    dest.mkdir(exist_ok=True, parents=True)
                    evaluate(args, clip, prior, cfg, author, dest)
