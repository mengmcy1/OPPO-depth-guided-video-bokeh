"""Any-to-Bokeh on the same frames, subject, depth prior and focus path as relief_replay."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_disparity import RADIUS as CONTROL
from src.ff_video_io import dump

from .cover_eval import prepare_tracked
from .davis import rgb_only
from .edge_profile import baseline
from .extra_defocus import earlier
from .overall_real import parser
from .relief_replay import schedule


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    render = baseline(args)
    start = time.monotonic()
    for k in args.clips:
        decoded = rgb_only(k, source=args.source)
        for p in args.priors:
            folder = args.renders / k / p / "atb"
            if (folder / "complete.json").exists():
                continue
            track, q, anchor, _ = earlier(args, k, p)
            _, c, *_ = prepare_tracked(args.source, k, "linked", track, q, anchor, decoded=decoded)
            n = len(anchor)
            # The same pull in disparity: our blur radius is 0.8 * CONTROL * |q - focus|.
            shift = np.array([schedule(args.lens, c, j, n) for j in range(n)]) * c.radius / (0.8 * CONTROL)
            focus = np.asarray(anchor, "d") - shift
            torch.manual_seed(0)
            frames = render(k, ("linked", track, q, focus), "ATB")
            if frames.shape != (n, 576, 1024, 3) or frames.dtype != np.uint8:
                raise ValueError(frames.shape)
            folder.mkdir(parents=True, exist_ok=True)
            for j, im in enumerate(frames):
                if not cv2.imwrite(str(folder / f"{j:05}.png"), im[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(folder)
            dump(folder / "complete.json", dict(clip=k, prior=p, lens=args.lens, focus=focus.tolist(), k=16, window=4, overlap=2, decode=2, seed=0))
            print(k, p, "focus %.3f -> %.3f" % (focus[0], focus[-1]), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    c = parser()
    c.add_argument("--clips", nargs="+", required=True)
    for k in ("earlier", "baseline", "renders"):
        c.add_argument("--" + k, type=Path, required=True)
    c.add_argument("--priors", nargs="+", default=["vda", "dpL"])
    c.add_argument("--lens", choices=("hold", "pull"), default="pull")
    run(c.parse_args())
