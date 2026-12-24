"""Any-to-Bokeh on the 30 held-out B scenes, on the relief protocol.

The model takes video, so the input view is repeated as an eight-frame still.
Depth, subject, focus and blur radius are those of our own arms. Its
response to K differs from the toy calibration, so score several multiples and
report the one that suits it best.
"""

import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_disparity import SLOPE
from src.ff_exposure_query import ExposureQuery
from src.ff_optical_gs import display
from src.ff_query_inference import RADIUS, restore
from src.ff_shutter import ShutterPlate
from src.ff_video_io import dump

from . import data as queries
from . import occlusion_b, pupil_eval
from .angular_eval import plain
from .assets import PORTABLE
from .order_replay import save
from .relief_data import Masks, load
from .static_width import diagnostics, parser, ray_ground, setup

LENGTH, KEEP = 8, 4


def predictor(args):
    import sys

    import route3_v2data_baseline_dev3_video as video
    from route3_v2data_bokeh_dev15 import configure_gpu

    from .edge_atb import model, verify

    verify(args.repo, args.tree, video.FROZEN["author_commit"])
    sys.path.insert(0, str(args.repo.resolve()))
    configure_gpu(24)
    return model(args, False), video.run_clip


@torch.inference_mode()
def run(args):
    from route3_v2data_baseline_dev3 import central_square, model_canvas

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    _, names = setup(args)
    queries.DEST = args.banks
    masks = Masks(args.masks)
    plate = restore(ShutterPlate(), args.portable / "plate.pt")
    query = restore(ExposureQuery(), args.portable / "motion.pt")
    pipe, run_clip = predictor(args)
    where = args.out / "eval" / args.study
    args.work.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    for k in names[args.start : args.stop]:
        if (where / "metrics" / (k + ".json")).exists():
            continue
        s = load(k, masks, plate, query)
        rgb = s.x[0, :3].permute(1, 2, 0).cpu().numpy()
        # Same gauge as the Gaussian scene: subject 1, backing median 0.
        g = 1 + s.signed[0, 0].cpu().numpy() / RADIUS
        lo, hi = float(g.min()), float(g.max())
        depth = np.rint(255 * model_canvas(((g - lo) / (hi - lo)).astype("f"))).clip(0, 255).astype("u1")
        middle = torch.stack([(s.command[0, 0] + s.command[2, 0]) / 2, 1.4 * s.command[0, 1]])
        disk = pupil_eval.labels(k, "cuda")[0]
        labels = ray_ground(args, s.item, disk, k)
        _, y, gt, _, _ = s.item.crop()
        views = torch.as_tensor(np.load(args.banks / f"pupil/cycles/{k}/middle.npy", mmap_mode="c"), device="cuda").movedim(-1, 1).float()
        scores, frames, used = {}, {}, {}
        canvas = model_canvas(rgb)
        with tempfile.TemporaryDirectory(dir=args.work) as tmp:
            source = Path(tmp) / "input.png"
            cv2.imwrite(str(source), canvas[:, :, ::-1])
            for i, (tag, c) in enumerate((("near", s.command[0]), ("far", s.command[2]), ("middle", middle))):
                if tag not in args.shots:
                    continue
                focus, radius = float(c[0]), float(c[1])
                strength = radius * 576 / 512 * (hi - lo) / SLOPE
                pics = {}
                for arm, boost in args.gains:
                    torch.manual_seed(0)
                    out, _ = run_clip(pipe, Path(tmp) / f"{tag}-{arm}", [source] * LENGTH, [depth] * LENGTH, [(focus - lo) / (hi - lo)] * LENGTH, [strength * boost] * LENGTH, 4, 2, (KEEP,))
                    pics[arm] = central_square(out[KEEP].astype("f") / 255)
                ref = gt[2 * i] if i < 2 else display(views.mean(0))
                zones = {"full": np.ones((512, 512), "f"), "edge": y[3].cpu().numpy()}
                if i < 2:
                    zones = {z: labels[i][0][z] for z in ("full", "weighted")} | {"edge": diagnostics(s.item, i, args.data, y.cpu().numpy())["edge"]}
                scores[tag] = plain(ref.permute(1, 2, 0).cpu().numpy(), pics, zones)
                frames |= {f"{tag}-{a}": occlusion_b.byte(im) for a, im in pics.items()}
                used[tag] = dict(k=strength, focus=(focus - lo) / (hi - lo))
        # Loss from resizing the square to the model's canvas and back.
        canvas_db = -10 * np.log10(np.square(central_square(canvas.astype("f") / 255) - rgb / 255.0).mean())
        save(where / "frames" / (k + ".npz"), frames)
        dump(where / "metrics" / (k + ".json"), dict(scene=k, scores=scores, control=used, canvas_db=float(canvas_db)))
        print(k, "K", [round(v["k"], 1) for v in used.values()], "canvas %.1f" % canvas_db, round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    c = parser()
    c.add_argument("--portable", type=Path, default=PORTABLE)
    c.add_argument("--gain", type=float, nargs="+", default=[1.0], help="Multiples of the commanded strength")
    c.add_argument("--shots", nargs="+", default=["near", "far", "middle"])
    c.add_argument("--study", default="atb")
    for k in ("masks", "work", "repo", "tree", "checkpoint", "svd"):
        c.add_argument("--" + k, type=Path, required=True)
    a = c.parse_args()
    a.gains = [("atb" if g == 1 else f"atb_x{g:g}", g) for g in a.gain]
    run(a)
