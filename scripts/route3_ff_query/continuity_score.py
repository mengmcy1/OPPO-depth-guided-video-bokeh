"""Matched replay evaluation. Only this side loads ground truth and evaluator annotations."""

import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_motion.scene import manifest

from src.ff_video_io import dump
from src.ff_video_models import load_raft, require_file

from .continuity_inputs import parser
from .continuity_render import reference
from .metrics import metric, metrics_setup, regions, tensor
from .more import COUNT, Reference, sample_points
from .more_score import load_extra
from .motion_sequence_exposure import exposure
from .motion_variants import PRIORS, TIMES, frame_path
from .occlusion_motion import render_mask
from .overall_real import control
from .stats import read
from .step_full_score import summary


def load_clip(args, code, p, arms):
    frames = args.out / args.render / args.series
    images = {"base": []}
    images.update({k: [] for k in arms})
    diff = {k: 0 for k in arms}
    for j in range(COUNT):
        src = reference(args, code, p, j)
        images["base"].append(src)
        path = frame_path(frames, code, p, j)
        delta = {}
        if path.exists():
            with np.load(path) as z:
                delta = {k: z[k] for k in arms}
        for k in arms:
            im = src + delta[k] if k in delta else src
            images[k].append(im)
            diff[k] += int(not np.array_equal(im, src))
    unique = {}
    mapping = {}
    for tag, seq in images.items():
        for k, previous in unique.items():
            if all(a is b or np.array_equal(a, b) for a, b in zip(previous, seq, strict=True)):
                mapping[tag] = k
                break
        else:
            unique[tag] = seq
            mapping[tag] = tag
    return unique, mapping, diff


def checked(args, code):
    path = args.out / args.render / args.series / code / "ready.json"
    if args.available and not path.exists():
        return
    meta = read(path)
    if (meta["frames"], meta["clip"]) != (COUNT, code) or not set(args.arms) <= set(meta["arms"]):
        raise ValueError(code)
    return meta


def path(args, code):
    return args.out / (args.render + "-scores") / args.series / (code + ".json")


@torch.inference_mode()
def synth(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    metric_dir = args.assets / "models/metrics"
    require_file(metric_dir / "hub/checkpoints/squeezenet1_1-b8a52dc0.pth")
    raft = load_raft()
    os.environ["TORCH_HOME"] = str(metric_dir)
    models = (*metrics_setup(False)[:2], raft)
    library = manifest(args.assets / "data/processed/route3-v2data-2026-11-20/A/manifest.json")
    plan = read(args.plan)
    refs = {s["code"]: s for s in plan}
    rays = sample_points(256)
    start = time.monotonic()
    for code in args.clips:
        target_path = path(args, code)
        if target_path.is_file():
            continue
        meta = checked(args, code)
        if not meta:
            continue
        old = read(args.visibility / f"step-final-scores/{code}.json")["fixed"]
        assert old["code"] == code and old["kind"] == refs[code]["kind"]
        result = {a: dict(code=code, kind=old["kind"]) for a in args.arms}
        prepared = False
        for p in PRIORS:
            prev = old[p]["after"]
            weights = [dict(before=v["after"], after=v["after"]) for v in old[p]["weights"]]
            values = {"base": (prev, weights)}
            diff = {a: meta["changes"][p][a] for a in args.arms}
            mapping = {k: "base" for k in args.arms}
            if any(diff.values()):
                if not prepared:
                    ref, edge, zones, static = load_extra(
                        code, more=args.data / "more", plan=plan, library=library, assets=args.assets
                    )
                    valid = regions(edge, zones, static)
                    target = tensor(ref)
                    camera = Reference(refs[code], root=args.assets, library=library)
                    masks = [render_mask(camera, j, rays, check=j not in TIMES)[1] for j in range(COUNT)]
                    prepared = True
                video, mapping, actual = load_clip(args, code, p, args.arms)
                assert actual == diff
                past = None
                out = {a: [] for a in video if a != "base"}
                for j, w in enumerate(masks):
                    pics = {k: v[j] for k, v in video.items()}
                    new = exposure(pics, ref[j], w, past)
                    past = w, ref[j], pics
                    prev_obs = weights[j]["after"]
                    np.testing.assert_allclose(new["base"], prev_obs, rtol=2e-4, atol=2e-5)
                    for k in out:
                        out[k].append(dict(before=prev_obs, after=new[k]))
                for k, probes in out.items():
                    score = metric(target, tensor(np.stack(video[k])), valid, models, use_flow=True)
                    for region in ("full", "boundary", "core"):
                        assert score["sse"][region][0] == prev["sse"][region][0]
                    values[k] = (score, probes)
                del video
            for k in args.arms:
                new, obs = values[mapping[k]]
                result[k][p] = dict(before=prev, after=new, weights=obs, changed_frames=diff[k])
        dump(target_path, result)
        print(code, round(time.monotonic() - start, 1), flush=True)


def real(job):
    args, code = job
    dest = path(args, code)
    if dest.exists():
        return
    meta = checked(args, code)
    if not meta:
        return
    cv2.setNumThreads(1)
    # The alternate environment is used only for the author's scoring code.
    import imageio_ffmpeg
    from evaluate_davis_vepi import author_module, scores

    from .davis_score import region_metrics

    cfg = read(Path(__file__).resolve().parents[2] / "configs/davis-eval-v2.json")
    cfg["vepi"]["author_repository"] = str(args.vepi_repo.resolve())
    cfg["derived"] = str(args.source.resolve())
    assert imageio_ffmpeg.__version__ == cfg["vepi"]["codec"]["imageio_ffmpeg"]
    author = author_module(cfg)
    dest.parent.mkdir(parents=True, exist_ok=True)
    result = {}
    for p in PRIORS:
        old = read(args.prior_run / f"real-metrics/{p}/{code}/step.json")
        assert old["clip"] == code and old["n"] == COUNT and old["k"] == 16
        rows = {"base": old["scores"]["latest"]}
        mapping = {k: "base" for k in args.arms}
        diff = {a: meta["changes"][p][a] for a in args.arms}
        if any(diff.values()):
            tag, track, _, _ = control(args, code, p)
            assert tag == old["track"]
            video, mapping, actual = load_clip(args, code, p, args.arms)
            assert actual == diff
            gray = [
                {k: cv2.cvtColor(v[j], cv2.COLOR_RGB2GRAY) for k, v in video.items()} for j in range(COUNT)
            ]
            measure = region_metrics(args.source / "eval" / code, track, gray.__getitem__)
            for area, stats in measure["areas"].items():
                for key in ("texture", "change"):
                    np.testing.assert_allclose(
                        stats["base"][key], rows["base"][area + "_" + key], equal_nan=True
                    )
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                for k, seq in video.items():
                    if k == "base":
                        continue
                    root = Path(tmp) / k
                    root.mkdir()
                    for j, image in enumerate(seq):
                        if not cv2.imwrite(
                            str(root / f"{j:05}.png"), image[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
                        ):
                            raise OSError(root)
                    values = scores(cfg, code, root, root.with_suffix(".mp4"), author)
                    row = {a: values[a] for a in ("VEPI_public_mp4", "VEPI_png")}
                    for area, stats in measure["areas"].items():
                        for key in ("texture", "change"):
                            row[area + "_" + key] = stats[k][key]
                    rows[k] = row
            del video
        result[p] = {"base": rows["base"], **{k: rows[mapping[k]] for k in args.arms}}
    dump(dest, result)
    print(code, flush=True)


if __name__ == "__main__":
    cli = parser()
    for k in ("poles", "assets", "plan", "vepi-repo"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--arms", nargs="+", default=["loose", "forward", "track"])
    cli.add_argument("--render", default="render")
    cli.add_argument("--available", action="store_true")
    cli.add_argument("--summary", action="store_true")
    cli.add_argument("--workers", type=int, default=2)
    options = cli.parse_args()
    if options.summary:
        assert options.series == "synth"
        summary(path(options, "sample").parent, options.arms)
    elif options.series == "real":
        with ProcessPoolExecutor(options.workers) as pool:
            list(pool.map(real, [(options, k) for k in options.clips]))
    else:
        synth(options)
