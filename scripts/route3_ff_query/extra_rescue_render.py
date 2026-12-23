"""Off-table sensitivity of the fixed renderer to retries on broad backgrounds.

Use the same VDA-derived request for both depth priors. Do not replace
the main controls, ATB results or metrics. Score the two exploratory
controls in a different process after all the images have been stored.
"""

import argparse
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.ff_disparity import RADIUS as CONTROL
from src.ff_query_flow import bidirectional_pairs
from src.ff_step_inference import StepRenderer
from src.ff_step_layers import integrate
from src.ff_video_io import dump
from src.ff_video_priors import focus_curve

from .cover_eval import prepare_tracked
from .davis import rgb_only
from .motion_variants import PRIORS
from .overall_profile import components, series
from .overall_real import put
from .stats import read
from .step_real import byte, original

RETRY = ("islands", "retry")


@torch.inference_mode()
def render(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    home = args.root / "rescue"
    cases = [code for code, p in read(home / "cases.json") if p == "vda"]
    model, _ = components(SimpleNamespace(archive=args.archive, steps=args.steps))
    nets, head, raft, _, disk = model
    for code in cases:
        marker = home / code / "images.json"
        if marker.exists():
            continue
        decoded = rgb_only(code, source=args.root / "source")
        with np.load(home / code / "vda/tracks.npz") as z:
            proposals = {tag: np.unpackbits(z[tag], axis=2).astype(bool) for tag in RETRY}
        controls = {}
        steps = {}
        images = {}
        for p in PRIORS:
            with np.load(args.root / f"controls/{p}/{code}/q.npz") as z:
                q = z["q"]
            for tag, m in proposals.items():
                key = (tag, p)
                raw, c, *_ = prepare_tracked(
                    args.root / "source", code, tag, m, q, focus_curve(q, m), decoded=decoded
                )
                controls[key] = c
                steps[key] = StepRenderer(args.steps, disk, 0.8 * CONTROL, c.radius, 1.5 * c.radius)
                images[key] = []
        maximum = 0
        with ThreadPoolExecutor(4) as pool:
            for j, _, flow in bidirectional_pairs(raw, *raft):
                for key, c in controls.items():
                    scene = original(raw, c, j, flow, nets, head, pool)
                    steps[key].observe(j, raw[j], c.guide[j], c.anchors[j], c.masks[j], scene, flow)
                    pin = byte(integrate(scene, 0.0, 0.0, disk[:1]))
                    maximum = max(maximum, int(cv2.absdiff(raw[j], pin).max()))
                    im = byte(integrate(scene, c.radius, 0.0, disk))
                    images[key].append(steps[key].render(im, c.radius, 1.0))
        if maximum > 1:
            raise ValueError("Bad pinhole")
        for (tag, p), frames in images.items():
            rendered, _ = series(raw, controls[tag, p], np.stack(frames), disk)
            dest = home / code / p / tag
            dest.mkdir(parents=True, exist_ok=True)
            for j, im in enumerate(rendered):
                put(dest / f"{j:05}.png", im)
        dump(marker, dict(clip=code, prior_for_subject="vda", strength=16, frames=25, pin_max=maximum))
        print(code, "complete", flush=True)


def score(args):
    import imageio_ffmpeg
    from evaluate_davis_vepi import author_module, scores

    from .davis_score import region_metrics

    cv2.setNumThreads(1)
    cfg = read(Path(__file__).resolve().parents[2] / "configs/davis-eval-v2.json")
    cfg["vepi"]["author_repository"] = str(args.vepi_repo.resolve())
    cfg["derived"] = str((args.root / "source").resolve())
    author = author_module(cfg)
    assert imageio_ffmpeg.__version__ == cfg["vepi"]["codec"]["imageio_ffmpeg"]
    home = args.root / "rescue"
    cases = [code for code, p in read(home / "cases.json") if p == "vda"]
    for k in cases:
        marker = home / k / "sensitivity.json"
        if marker.exists():
            continue
        assert read(home / k / "images.json")["pin_max"] <= 1
        report = {}
        for p in PRIORS:
            series = {}
            values = {"base": read(args.root / f"scores/render/{p}/{k}.json")["arms"]["base"]}
            for arm in RETRY:
                src = home / k / p / arm
                series[arm] = [
                    cv2.cvtColor(cv2.imread(str(src / f"{j:05}.png")), cv2.COLOR_BGR2GRAY) for j in range(25)
                ]
                with tempfile.TemporaryDirectory(dir=home) as tmp:
                    result = scores(cfg, k, src, Path(tmp) / "images.mp4", author)
                values[arm] = {t: result[t] for t in ("VEPI_public_mp4", "VEPI_png")}
                with np.load(home / k / "vda/tracks.npz") as z:
                    track = np.unpackbits(z[arm], axis=2) > 0
                regional = region_metrics(
                    args.root / "source/eval" / k, track, lambda j: {arm: series[arm][j]}
                )
                for z, v in regional["areas"].items():
                    for t in ("change", "texture"):
                        values[arm][z + "_" + t] = v[arm][t]
            report[p] = values
        dump(marker, report)
        print(
            k, {p: [round(v[m]["VEPI_public_mp4"], 5) for m in ("base", *RETRY)] for p, v in report.items()}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("render", "score"))
    for k in ("root", "archive", "steps", "vepi-repo"):
        cli.add_argument("--" + k, required=True, type=Path)
    a = cli.parse_args()
    (render if a.mode == "render" else score)(a)
