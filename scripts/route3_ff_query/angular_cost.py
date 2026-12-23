"""Same-device cost of swapping the portable video Query on identical controls.

Reuse one resident pipeline. Load one reader's CPU state before each pass
so a second reader is never counted in the measured memory. Include the
repeated-post scan in delivered output. Warm up, alternate order and verify
the compressed RGB8 differences against the corresponding complete run.
"""

import os
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_video_io import dump

from .assets import PORTABLE
from .cover_eval import prepare_tracked
from .davis import EXAMPLES
from .edge_profile import exclusive, memory_probe
from .motion_variants import PRIORS, frame_path
from .overall_profile import components, now, render, series
from .overall_real import control, parser, version_frames
from .stats import read

METHODS = ("base", "mixed", "paired")


def verify(args, code, p, arm, pixels):
    highest = 0
    count = 0
    for j, im in enumerate(pixels):
        prev = version_frames(args, code, p, j)["latest"]
        if arm != "base":
            f = frame_path(args.root / "reader/real", code, p, j)
            if f.is_file():
                with np.load(f) as z:
                    prev = prev + z[arm]
        delta = cv2.absdiff(prev, im)
        highest = max(highest, int(delta.max()))
        count += int(np.count_nonzero(delta))
        if delta.max() > 1 or delta.mean() > 0.001:
            raise ValueError((code, p, j, arm, "Unexpected comparison image"))
    return dict(maximum=highest, channels_changed=count)


@torch.inference_mode()
def profile(args):
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if not gpu.isdecimal() or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ValueError("Select one explicit device")
    if (gpu, torch.cuda.get_device_name()) != tuple(
        read(args.out / "route3-overall-2026-12-22.json")["speed"]["device"]
    ):
        raise ValueError("Not the same card as the archived ATB measurement")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    exclusive(gpu)
    loaded, modules = components(args)
    keys = {
        m: torch.load(
            (PORTABLE if m == "base" else args.bundles / m) / "motion.pt",
            map_location="cpu",
            weights_only=True,
        )
        for m in METHODS
    }
    params = {m: sum(x.numel() for x in module.parameters()) for m, module in modules.items()}
    if params["query"] != 79191:
        raise ValueError("Reader changed")
    cases = [(k, p) for k in EXAMPLES for p in PRIORS]
    if len(cases) != 8:
        raise ValueError("Expected the same four reference videos")
    directory = args.root / "timing"
    for repeat in (-1, 0, 1):
        order = cases[:1] if repeat < 0 else (list(reversed(cases)) if repeat else cases)
        for i, (k, p) in enumerate(order):
            policy = read(args.earlier / "veto-subject/choice.json")[k]
            if policy["previous"] != policy["use_expanded"]:
                raise ValueError("Subject changed on a timed input")
            plan = METHODS[i % 3 :] + METHODS[: i % 3]
            if repeat == 1:
                plan = tuple(reversed(plan))
            if repeat < 0:
                plan = ("base",)
            for arm in plan:
                dest = directory / f"{arm}-{k}-{p}-{repeat}.json"
                if dest.is_file():
                    assert read(dest)["gpu"] == gpu
                    continue
                modules["query"].load_state_dict(keys[arm], strict=True)
                signals = control(args, k, p)
                exclusive(gpu)
                torch.manual_seed(0)
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                with memory_probe(gpu) as memory:
                    a = now()
                    raw, c, *_ = prepare_tracked(args.source, k, *signals)
                    b = now()
                    core = render(raw, c, loaded)
                    d = now()
                    output, edits = series(raw, c, core, loaded[-1])
                    e = now()
                result = dict(
                    clip=k,
                    prior=p,
                    repeat=repeat,
                    arm=arm,
                    gpu=gpu,
                    device=torch.cuda.get_device_name(),
                    parameters=params,
                    load_s=b - a,
                    core_s=d - b,
                    post_s=e - d,
                    total_s=e - a,
                    frames=len(raw),
                    allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                    reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                    sampled_gib=max(memory) / 1024.0,
                    posts=edits,
                )
                if len(raw) != 25:
                    raise ValueError(k)
                result["replay"] = verify(args, k, p, arm, output)
                print(
                    repeat,
                    k,
                    p,
                    arm,
                    round(e - a, 3),
                    round(result["allocated_gib"], 3),
                    result["replay"],
                    flush=True,
                )
                if repeat >= 0:
                    dump(dest, result)
                del core, output, raw, c, signals


if __name__ == "__main__":
    cli = parser()
    for z in ("root", "earlier", "bundles"):
        cli.add_argument("--" + z, type=Path, required=True)
    profile(cli.parse_args())
