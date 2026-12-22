"""Runtime module participation and partial PyTorch operations on complete clips.

Diagnostic only. These samples are never used as latency results. The standard
counter cannot cover Gaussian CUDA kernels, image warps or all elementwise
operations. Keep the corresponding total-FLOP field unreported.
"""

import os
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from src.ff_video_io import dump
from src.ff_video_models import configure_gpu

from .cover_eval import prepare_tracked
from .edge_atb import model
from .edge_atb import verify as verify_atb
from .edge_profile import exclusive
from .overall_profile import components, render, series, verify
from .overall_real import comparison_frame, control, parser


class Count:
    def __init__(self, nets):
        self.handles = []
        self.active = {}
        self.params = {name: sum(t.numel() for t in net.parameters()) for name, net in nets.items()}
        for name, net in nets.items():
            seen = self.active[name] = {}
            for module in net.modules():
                direct = list(module.parameters(recurse=False))
                if not direct:
                    continue

                def check(m, inputs, weights=direct, store=seen):
                    for t in weights:
                        store[id(t)] = t.numel()

                self.handles.append(module.register_forward_pre_hook(check))

    def close(self, measure):
        for h in self.handles:
            h.remove()
        counts = measure.get_flop_counts()
        global_count = measure.get_total_flops()
        return dict(
            registered=self.params,
            active={k: sum(v.values()) for k, v in self.active.items()},
            active_unique=sum({k: n for a in self.active.values() for k, n in a.items()}.values()),
            full_gflops=None,
            covered_gflops_per_frame=global_count / 25.0e9,
            by_operator={str(k): v / 25.0e9 for k, v in counts["Global"].items()},
            classes={str(k): sum(a.values()) / 25.0e9 for k, a in counts.items() if "." not in str(k)},
        )


@torch.inference_mode()
def probe(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    assert gpu.isdecimal()
    exclusive(gpu)
    if args.atb:
        import route3_v2data_baseline_dev3_video as author

        verify_atb(args.repo, args.tree, author.FROZEN["author_commit"])
        sys.path.insert(0, str(args.repo.resolve()))
        configure_gpu(24)
        pipe = model(args, False)
        networks = {k: getattr(pipe, k) for k in ("unet", "vae", "image_encoder")}
        tasks = [("vda", "goat")]
    else:
        loaded, networks = components(args)
        tasks = [("vda", "goat"), ("dpL", "libby"), ("dpL", "dog-agility")]
    for p, code in tasks:
        label = "ATB" if args.atb else "ours"
        dest = args.out / f"operators/{label}-{p}-{code}.json"
        if dest.is_file():
            continue
        signals = control(args, code, p)
        counter = FlopCounterMode(display=False)
        tracker = Count(networks)
        diagnostic = {}
        if args.atb:
            files = [args.source / f"eval/{code}/rgb/{i:05}.jpg" for i in range(25)]
            # Operator dispatch counters can select different attention
            # implementations. Audit module participation without the
            # dispatch mode and report instrumented-image drift separately.
            for mode, cm in (("participation", nullcontext()), ("instrumented", counter)):
                torch.manual_seed(0)
                with tempfile.TemporaryDirectory(dir=args.out) as work, cm:
                    imgs, _ = author.run_clip(
                        pipe, Path(work), files, signals[2], signals[3], [16.0] * 25, 4, 2, range(1, 26)
                    )
                differences = np.stack(
                    [cv2.absdiff(comparison_frame(args, code, p, i), imgs[i + 1]) for i in range(25)]
                )
                diagnostic[mode] = dict(
                    maximum=int(differences.max()),
                    mean=float(differences.mean()),
                    over_one=int((differences > 1).sum()),
                )
                print(mode, diagnostic[mode], flush=True)
                if mode == "participation":
                    err = int(differences.max())
                    if err > 1 or differences.mean() > 0.001:
                        raise ValueError("ATB participation differs from frozen reference")
                    for h in tracker.handles:
                        h.remove()
                    tracker.handles.clear()
        else:
            rgb, c, *_ = prepare_tracked(args.source, code, *signals)
            with counter:
                output = render(rgb, c, loaded)
                delivered, _ = series(rgb, c, output, loaded[-1])
            stats = verify(args, code, p, rgb, output, delivered)
            err = max(x[0] for x in stats.values())
        torch.cuda.synchronize()
        exclusive(gpu)
        row = tracker.close(counter)
        if diagnostic:
            row["validation"] = diagnostic
            row["operator_counter_matches"] = (
                diagnostic["instrumented"]["maximum"] <= 1 and diagnostic["instrumented"]["mean"] <= 0.001
            )
        row.update(prior=p, clip=code, method=label, frames=25, gpu=gpu, max_delta=err)
        print(label, p, code, row["registered"], row["active"], row["covered_gflops_per_frame"], flush=True)
        dump(dest, row)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--atb", action="store_true")
    probe(cli.parse_args())
