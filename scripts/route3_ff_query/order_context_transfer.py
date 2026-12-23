"""Apply the trained, lens-independent order head to both existing video suites."""

import time

import cv2
import numpy as np
import torch

from src.ff_order_context import reduce_color, reduce_guide

from .continuity_inputs import parser
from .davis import rgb_only
from .more_inputs import prompt_stem
from .motion_variants import PRIORS, store_arrays
from .order_context_infer import cue, predictor
from .overall_real import control


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    model = predictor(args.out / "weights" / args.run, args.device)
    start = time.monotonic()
    for code in args.clips:
        root = args.out / "transfer" / args.run / args.series / code
        if all((root / (p + ".npz")).exists() for p in PRIORS):
            continue
        if args.series == "real":
            video = (
                cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                for img in rgb_only(code, source=args.source)
            )
        else:
            folder = args.data / "more" / code
            video = (cv2.imread(str(folder / f"input/{j:05}.png"))[:, :, ::-1] for j in range(1, 26))
        rgb = reduce_color(video)
        for p in PRIORS:
            dest = root / (p + ".npz")
            if dest.exists():
                continue
            if args.series == "real":
                _, m, q, _ = control(args, code, p)
            else:
                q = np.load(folder / (p + ".npy"), mmap_mode="r")
                m = np.load(folder / (prompt_stem(p) + ".npy"), mmap_mode="r")
            z, a = reduce_guide(q, m)
            val = cue(model, rgb, z, a)
            store_arrays(dest, dict(y=val.cpu().half().numpy()))
        print(code, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--threads", type=int, default=3)
    cli.add_argument("--run", default="temporal")
    run(cli.parse_args())
