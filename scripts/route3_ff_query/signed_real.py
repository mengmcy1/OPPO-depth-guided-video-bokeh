"""Transfer from moving-order billboards to real clips and the earlier synthetic videos.

Compare a fixed far background and the spatially varying background estimate
at exactly the same subject and background references. Frame scoring is
deferred to continuity_score and never read during inference.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import torch

from src.ff_defocus import box, smooth
from src.ff_disparity import RADIUS as CONTROL
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import restore
from src.ff_signed_layers import OrderedGaussians, optical
from src.ff_signed_observations import measurements
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .continuity_inputs import frames, parser
from .continuity_render import reference
from .cover_eval import read_heads
from .motion_variants import PRIORS, frame_path
from .order_scene import write
from .signed_render import byte, fields, image
from .stats import read


def measured_back(state, c, j):
    # d=1 at the subject, d=0 at the clip far plane. Only use measured
    # depth on visible rear pixels. Never pull subject depth into a hole.
    visible = state.weights()[3, 0, 0].square()
    guide = torch.as_tensor(c.guide[j], device=visible.device)
    z = 1 + (guide - float(c.anchors[j])) * (0.8 * CONTROL) / c.scale
    z = z.clamp(-1.45, 0.995)
    clear = smooth((visible - 0.2) / 0.77)
    depth = clear * z
    support = clear
    values = torch.stack([z * clear, clear])[None]
    for k in (21, 63, 129):
        avg = box(values, k)[0]
        weight = (1 - support) * smooth(avg[1] / 0.18)
        depth += weight * avg[0] / avg[1].clamp_min(0.00001)
        support += weight
    d = state.disparity.clone()
    d[3, 0, 0] = depth
    # Place the same predicted fractional interior surface within the
    # new positive gap. Its center cannot move past the tracked actor.
    d[2, 0, 0] = 1 - (1 - depth) * (1 - d[2, 0, 0])
    return state._replace(disparity=d)


@torch.inference_mode()
def main(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    net = restore(OrderedGaussians(), args.out / "weights" / args.run / "ema.pt")
    cfg = read(args.out / "weights" / args.run / "config.json")
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    raft = load_raft()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    root = args.out / args.render / args.series
    with ThreadPoolExecutor(3) as io:
        for code in args.clips:
            marker = root / code / "ready.json"
            if marker.is_file():
                assert read(marker)["arms"] == args.arms and read(marker)["run"] == args.run
                continue
            rgb, cams = frames(args, code)
            stats = {p: {k: 0 for k in args.arms} for p in PRIORS}
            scales = {p: float(c.scale) for p, c in cams.items()}
            if not all(0.0 < x <= 21.0 for x in scales.values()):
                raise ValueError(scales)
            tasks = []
            err = 0
            for j, _, flow in bidirectional_pairs(rgb, *raft):
                for p, c in cams.items():
                    x = measurements(head, rgb, c, j, flow)
                    pred = net(x, use_query=not cfg["no_query"])
                    payload = {"field": fields(pred)}
                    outputs = {}
                    for method in args.arms:
                        state = pred if method == "native" else measured_back(pred, c, j)
                        pin, _ = optical(state, disk[:1] * 0, 1.0)
                        err = max(err, int(cv2.absdiff(byte(pin), rgb[j]).max()))
                        if err > 1:
                            raise ValueError(("pinhole", err))
                        outputs[method] = image(state, disk, 1.0 - float(c.amount[j]), c.scale, "adaptive")
                    archived = reference(args, code, p, j)
                    for k, img in outputs.items():
                        payload[k] = img - archived
                        stats[p][k] += int(payload[k].any())
                    if len(tasks) >= 5:
                        tasks.pop(0).result()
                    tasks.append(io.submit(write, frame_path(root, code, p, j), payload))
            for task in tasks:
                task.result()
            dump(
                marker,
                dict(
                    clip=code,
                    run=args.run,
                    arms=args.arms,
                    frames=len(rgb),
                    scales=scales,
                    pin_max=err,
                    pupil=32,
                    changes=stats,
                ),
            )
            print(code, err, scales, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--run", default="joint")
    cli.add_argument("--render", default="transfer")
    cli.add_argument("--arms", nargs="+", default=["native", "measured"], choices=["native", "measured"])
    cli.add_argument("--poles", type=Path, required=True)
    main(cli.parse_args())
