"""Predeclared temporal resampling of the same DAVIS sequences.

Take every complete 25-frame block strictly after the archived first block.
Restart SAM and both prompt proposals. This is a development starting-frame
check, not a new set of independent videos. Scoring is a separate invocation.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_subject_vote import confirm_movement, vote
from src.ff_video_io import dump
from src.ff_video_models import (
    dp2_disparity,
    image_encoder,
    load_dp2,
    load_video_depth_model,
    sammodel,
    vda_disparity,
)
from src.ff_video_priors import quantize
from src.ff_video_subjects import semantic_prompt, track

from .stats import paired, read


def plan(args):
    # Do not open any annotations to pick examples or windows.
    catalog = args.davis / "JPEGImages/Full-Resolution"
    rows = []
    for name in sorted(read(args.guard)):
        files = sorted((catalog / name).glob("*.jpg"))
        if [f.stem for f in files] != [f"{i:05}" for i in range(len(files))]:
            raise ValueError("Unordered DAVIS frames")
        for start in range(25, len(files) - 24, 25):
            rows.append(dict(clip=name, start=start, code=f"{name}-{start:03}"))
    assert len(rows) == 69 and len(set(r["clip"] for r in rows)) == 42
    return rows


def images(args, row):
    base = args.davis / "JPEGImages/Full-Resolution" / row["clip"]

    def frame(j):
        im = cv2.imread(str(base / f"{row['start'] + j:05}.jpg"))
        if im is None:
            raise FileNotFoundError(base)
        return cv2.resize(im, (1280, 720), interpolation=cv2.INTER_AREA)[:, :, ::-1]

    return np.stack([frame(j) for j in range(25)])


def directory(args, row):
    return args.out / args.prior / row["code"]


def save(path, **data):
    if path.exists():
        with np.load(path) as z:
            assert set(z.files) == set(data)
            for k, v in data.items():
                np.testing.assert_array_equal(z[k], v)
    else:
        with path.open("xb") as stream:
            np.savez_compressed(stream, **data)


@torch.inference_mode()
def compute(args, rows):
    tic = time.monotonic()
    if args.mode == "depth":
        if args.prior == "vda":
            model, revision = load_video_depth_model()
            info = dict(model="VDA ViT-L", size=518, revision=revision)
        else:
            model, transform, info = load_dp2("dpL", dp_root=args.dp)
    else:
        net = image_encoder("cpu")
        tracker = sammodel()
    for i, r in enumerate(rows[args.start : args.stop], args.start):
        root = directory(args, r)
        root.mkdir(parents=True, exist_ok=True)
        marker = root / (args.mode + ".json")
        if marker.exists():
            assert read(marker)["window"] == r
            continue
        rgb = images(args, r)
        if args.mode == "depth":
            depth = vda_disparity(model, rgb) if args.prior == "vda" else dp2_disparity(model, transform, rgb)
            q = quantize(depth)
            if q.shape != rgb.shape[:3]:
                raise ValueError(q.shape)
            save(root / "q.npz", q=q)
            dump(marker, dict(window=r, prior=args.prior, metadata=info))
        else:
            assert read(root / "depth.json")["window"] == r
            with np.load(root / "q.npz") as data:
                q = data["q"]
            points, _ = semantic_prompt(rgb[:7], q[:7], net, multiple=True)

            def predict(seed):
                try:
                    return track(tracker, root, rgb, seed)
                except ValueError as failure:
                    if str(failure) != "No detected subject in any frame":
                        raise
                    return np.zeros(rgb.shape[:3], bool), list(range(len(rgb)))

            a, am = predict(points[0])
            b, bm = predict(points) if len(points) > 1 else (a, am)
            first = vote(rgb, a, b, am, bm, lambda: net)
            approved = confirm_movement(rgb, a, b, first, veto=True)
            positive = confirm_movement(rgb, a, b, first)
            save(root / "masks.npz", single=np.packbits(a, axis=-1), multiple=np.packbits(b, axis=-1))
            dump(
                marker,
                dict(
                    window=r,
                    prior=args.prior,
                    points=points,
                    lost_a=am,
                    lost_b=bm,
                    decision=approved,
                    strict=positive["use_expanded"],
                ),
            )
        print(i, r["code"], args.mode, round(time.monotonic() - tic, 2), flush=True)


def masks(root):
    with np.load(root / "masks.npz") as z:
        return [np.unpackbits(z[k], axis=-1).astype(bool) for k in ("single", "multiple")]


def metric(args, rows):
    # All choices for this prior must exist before opening any labels.
    from PIL import Image

    controls = [read(directory(args, r) / "track.json") for r in rows]
    scores = []
    for r, stored in zip(rows, controls, strict=True):
        assert stored["window"] == r
        cue = stored["decision"]
        a, b = masks(directory(args, r))
        base = args.davis / "Annotations/Full-Resolution" / r["clip"]
        table = []
        for j in range(25):
            with Image.open(base / f"{r['start'] + j:05}.png") as im:
                seg = np.asarray(im)
            if seg.ndim != 2:
                raise ValueError("Need indexed annotations")
            label = (
                cv2.resize((seg > 0).astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
            )
            item = []
            for proposal in (a, b):
                pred = (
                    cv2.resize(
                        proposal[j].astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT
                    )
                    > 0
                )
                union = int((pred | label).sum())
                # Preserve zero coverage off screen as a separate count.
                item.append((pred & label).sum() / union if union else 1.0)
            table.append(item)
        first, second = np.mean(table, axis=0).tolist()

        def choose(key):
            return second if key else first

        scores.append(
            dict(
                window=r["code"],
                clip=r["clip"],
                missing=[len(stored["lost_a"]), len(stored["lost_b"])],
                single=first,
                multiple=second,
                previous=choose(cue["previous"]),
                appearance=choose(cue["appearance"]),
                strict=choose(stored["strict"]),
                veto=choose(cue["use_expanded"]),
                reason=cue["reason"],
            )
        )
    clips = {}
    keys = ("single", "multiple", "previous", "appearance", "strict", "veto")
    for name in sorted(set(v["clip"] for v in scores)):
        group = [v for v in scores if v["clip"] == name]
        clips[name] = {k: float(np.mean([v[k] for v in group])) for k in keys}
    compared = {
        k: paired([v[k] for v in clips.values()], [v["previous"] for v in clips.values()], bootstrap=True)
        for k in keys
    }
    results = dict(
        prior=args.prior,
        units=len(clips),
        windows=len(scores),
        observations=len(scores) * 25,
        by_video=clips,
        by_window=scores,
        means={k: np.mean([v[k] for v in clips.values()]) for k in keys},
        comparison=compared,
    )
    print("means", results["means"])
    for v in scores:
        if v["previous"] != v["veto"]:
            print(v["window"], v["previous"], v["veto"])
    path = args.out / args.prior / "scores.json"
    if path.is_file():
        assert read(path) == results
    else:
        dump(path, results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("plan", "depth", "track", "score"))
    cli.add_argument("--prior", choices=("vda", "dpL"), default="vda")
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--stop", type=int, default=69)
    for key in ("out", "davis", "guard", "dp"):
        cli.add_argument("--" + key, type=Path, required=True)
    opt = cli.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows = plan(opt)
    manifest = opt.out / "plan.json"
    if opt.mode == "plan":
        if not manifest.is_file():
            dump(manifest, rows)
        assert rows == read(manifest)
        print(len(rows), len(set(r["clip"] for r in rows)))
    else:
        assert rows == read(manifest)
        if opt.mode == "score":
            metric(opt, rows)
        else:
            compute(opt, rows)
