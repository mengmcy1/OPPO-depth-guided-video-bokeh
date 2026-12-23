"""Score the disjoint DAVIS extension after locking the RGB-derived controls.

Use the author's unmodified MP4 entry and the same lossless diagnostic and
regional metrics as on the original 50 videos. Keep sequence-level pairs
and report the full list of new examples. No module here selects a renderer.
"""

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_video_io import dump
from src.ff_video_priors import focus_curve

from .motion_variants import PRIORS
from .stats import read
from .subject_windows import masks

TRACKS = ("single", "multiple", "previous", "appearance", "veto", "border", "linked")


def signals(home, code, p):
    folder = home / "controls" / p / code
    x, y = masks(folder)
    final = read(folder / "accepted.json")["selected"]
    with np.load(folder / "accepted.npz") as z:
        target = np.unpackbits(z["m"], axis=-1).astype(bool)

    def select(k):
        return y if final[k] else x

    methods = dict(
        single=x,
        multiple=y,
        previous=select("previous"),
        appearance=select("appearance"),
        veto=select("before_border"),
        border=select("use_expanded"),
        linked=target,
    )
    check = methods["border"] | x if final["parts"]["co_motion"] else methods["border"]
    np.testing.assert_array_equal(check, target)
    return methods, final


def reference(folder, j):
    z = cv2.imread(str(folder / "mask" / f"{j:05}.png"), 0)
    if z is None:
        raise FileNotFoundError(folder)
    return cv2.resize(z, (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 127


def subject(job):
    home, p, code = job
    dst = home / "selection" / p / (code + ".json")
    if dst.is_file():
        return
    cv2.setNumThreads(1)
    choices, final = signals(home, code, p)
    area = home / "source/eval" / code
    track = read(home / "controls" / p / code / "track.json")
    prior = read(home / "controls" / p / code / "accepted.json")
    metrics = []
    for j in range(25):
        actual = reference(area, j)
        row = {}
        cached = {}
        for k in TRACKS:
            v = choices[k]
            if id(v) not in cached:
                q = cv2.resize(v[j].astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
                num = int((q & actual).sum())
                den = int((q | actual).sum())
                cached[id(v)] = [
                    num / max(1, den),
                    num / max(1, int(actual.sum())),
                    num / max(1, int(q.sum())),
                ]
            row[k] = cached[id(v)]
        metrics.append(row)
    means = {k: np.mean([t[k] for t in metrics], 0).tolist() for k in TRACKS}
    dump(
        dst,
        dict(
            id=code,
            p=p,
            selected=final["reason"],
            levels=means,
            linked=final["parts"]["co_motion"],
            lost=[len(track["lost_a"]), len(track["lost_b"])],
            filled=len(prior["filled"]),
            frames=metrics,
        ),
    )
    print(code, p, round(means["previous"][0], 4), round(means["linked"][0], 4), flush=True)


def videos(folder, side, meta):
    if side == "atb":
        seq = np.stack([cv2.imread(str(folder / f"{j:05}.png"))[:, :, ::-1] for j in range(25)])
        return {"atb": seq}, dict(atb="atb")
    order = meta["arms"]
    stacks = {k: [] for k in order}
    for j in range(25):
        with np.load(folder / f"{j:05}.npz") as data:
            base = data["base"]
            for k in order:
                value = base if k == "base" or k not in data else base + data[k]
                stacks[k].append(value)
    return unique_stacks(stacks)


def unique_stacks(stacks):
    cache = {}
    mapping = {}
    for name, values in stacks.items():
        for key, prev in cache.items():
            if all(np.array_equal(a, b) for a, b in zip(values, prev, strict=True)):
                mapping[name] = key
                break
        else:
            cache[name] = values
            mapping[name] = name
    return {k: np.stack(v) for k, v in cache.items()}, mapping


def score(job):
    args, p, code, side = job
    root = args.root
    dst = root / "scores" / side / p / (code + ".json")
    if dst.is_file():
        return
    folder = root / side / p / code
    if args.available and not (folder / "record.json").is_file():
        return
    meta = read(folder / "record.json")
    if meta["frames"] != 25 or meta["screen"] != 16 or meta["prior"] != p or meta["source"] != "VDA linked":
        raise ValueError("Unexpected benchmark protocol")
    cv2.setNumThreads(1)
    frames, mapping = videos(folder, side, meta)
    score_arrays(
        args, p, code, dst, frames, mapping, meta["focus"], atb_dir=folder if side == "atb" else None
    )
    print(code, side, p, len(frames), flush=True)


def score_arrays(args, p, code, dst, frames, mapping, focus, *, atb_dir=None, prepared=None):
    import imageio_ffmpeg
    from evaluate_davis_vepi import author_module, scores

    from .davis_score import region_metrics

    config = read(Path(__file__).resolve().parents[2] / "configs/davis-eval-v2.json")
    config["vepi"]["author_repository"] = str(args.vepi_repo.resolve())
    if prepared is None:
        root = args.root
        source = root / "source"
        with np.load(root / "controls/vda" / code / "accepted.npz") as z:
            mask = np.unpackbits(z["m"], axis=-1).astype(bool)
        with np.load(root / "controls" / p / code / "q.npz") as z:
            q = z["q"]
    else:
        source, mask, q = prepared
    config["derived"] = str(source.resolve())
    if imageio_ffmpeg.__version__ != config["vepi"]["codec"]["imageio_ffmpeg"]:
        raise ValueError("Unexpected video codec")
    author = author_module(config)
    np.testing.assert_array_equal(np.asarray(focus), focus_curve(q, mask))
    gray = [{k: cv2.cvtColor(u[j], cv2.COLOR_RGB2GRAY) for k, u in frames.items()} for j in range(25)]
    report = region_metrics(source / "eval" / code, mask, gray.__getitem__)
    public = {}
    values = {}
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        for k, seq in frames.items():
            if seq.shape != (25, 576, 1024, 3):
                raise ValueError("Bad render extent")
            image_dir = atb_dir
            if atb_dir is None:
                image_dir = Path(tmp) / k
                image_dir.mkdir()
                for j, im in enumerate(seq):
                    path = image_dir / f"{j:05}.png"
                    if not cv2.imwrite(str(path), im[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                        raise OSError(path)
            metrics = scores(config, code, image_dir, Path(tmp) / (k + ".mp4"), author)
            v = {m: metrics[m] for m in ("VEPI_public_mp4", "VEPI_png")}
            for region, data in report["areas"].items():
                for m in ("texture", "change"):
                    v[region + "_" + m] = data[k][m]
            if not np.isfinite(list(v.values())).all():
                raise ValueError((code, k))
            public[k] = metrics["frame_mp4"]
            values[k] = v
    dump(
        dst,
        dict(
            clip=code, prior=p, arms={k: values[v] for k, v in mapping.items()}, mapping=mapping, vepi=public
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("selection", "score"))
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--vepi-repo", type=Path)
    cli.add_argument("--side", nargs="+", default=["render", "atb"], choices=["render", "atb"])
    cli.add_argument("--priors", nargs="+", default=PRIORS, choices=PRIORS)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--available", action="store_true")
    cfg = cli.parse_args()
    cases = read(cfg.root / "source/labels.json")
    assert len(cases) == 40 and len(set(s["clip"] for s in cases)) == 40
    if cfg.mode == "score" and any(r["empty"] for r in cases):
        raise ValueError("Check absent-object frames before running VEPI")
    with ProcessPoolExecutor(cfg.workers) as pool:
        if cfg.mode == "selection":
            list(pool.map(subject, [(cfg.root, p, r["clip"]) for r in cases for p in cfg.priors]))
        else:
            list(
                pool.map(score, [(cfg, p, r["clip"], k) for r in cases for p in cfg.priors for k in cfg.side])
            )
