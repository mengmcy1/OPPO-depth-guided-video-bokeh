"""Score the SHARP aperture baseline on the 30 held-out B scenes, on the relief protocol."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_exposure_query import ExposureQuery
from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_query_inference import restore
from src.ff_shutter import ShutterPlate
from src.ff_video_io import dump

from . import data as queries
from . import occlusion_b, pupil_eval, sharp_baseline
from .angular_eval import plain
from .assets import PORTABLE
from .order_replay import save
from .relief_data import Masks, load
from .static_width import diagnostics, parser, ray_ground, setup


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    _, names = setup(args)
    queries.DEST = args.banks
    masks = Masks(args.masks)
    plate = restore(ShutterPlate(), args.portable / "plate.pt")
    query = restore(ExposureQuery(), args.portable / "motion.pt")
    net = sharp_baseline.predictor(args.sharp)
    unit = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    where = args.out / "eval" / "sharp"
    t0 = time.monotonic()
    for k in names[args.start : args.stop]:
        s = load(k, masks, plate, query)
        rgb = s.x[0, :3].permute(1, 2, 0).cpu().numpy()
        focal = s.item.meta["lens"] * 1.4 / 0.025  # true intrinsics, in favour of the baseline
        g = sharp_baseline.scene(net, rgb, focal)
        rho = sharp_baseline.inverse_depth(g, (512, 512), focal)
        top, floor = sharp_baseline.align(rho, masks[k])
        middle = torch.stack([(s.command[0, 0] + s.command[2, 0]) / 2, 1.4 * s.command[0, 1]])
        shots = {"near": s.command[0], "far": s.command[2], "middle": middle}
        pictures = {t: display(sharp_baseline.refocus(g, (512, 512), focal, top, floor, c, unit)) for t, c in shots.items()}
        pin = display(sharp_baseline.raster(g, (512, 512), focal)[0, ..., :3].permute(2, 0, 1))
        disk = pupil_eval.labels(k, "cuda")[0]
        labels = ray_ground(args, s.item, disk, k)
        _, y, gt, _, _ = s.item.crop()
        views = torch.as_tensor(np.load(args.banks / f"pupil/cycles/{k}/middle.npy", mmap_mode="c"), device="cuda").movedim(-1, 1).float()
        scores, frames = {}, {}
        for i, tag in enumerate(("near", "far", "middle")):
            ref = gt[2 * i] if i < 2 else display(views.mean(0))
            zones = {"full": np.ones((512, 512), "f"), "edge": y[3].cpu().numpy()}
            if i < 2:
                zones = {z: labels[i][0][z] for z in ("full", "weighted")} | {"edge": diagnostics(s.item, i, args.data, y.cpu().numpy())["edge"]}
            im = pictures[tag].permute(1, 2, 0).cpu().numpy()
            scores[tag] = plain(ref.permute(1, 2, 0).cpu().numpy(), {"sharp": im}, zones)
            frames[f"{tag}-sharp"] = occlusion_b.byte(im)
        frames["pin-sharp"] = occlusion_b.byte(pin.permute(1, 2, 0).cpu().numpy())
        save(where / "frames" / (k + ".npz"), frames)
        e = float((pin - s.rgb[0]).square().mean())
        dump(where / "metrics" / (k + ".json"), dict(scene=k, scores=scores, pinhole=-10 * np.log10(e), gaussians=int(g.opacities.numel())))
        print(k, "pinhole %.2f" % (-10 * np.log10(e)), round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    c = parser()
    c.add_argument("--portable", type=Path, default=PORTABLE)
    c.add_argument("--masks", type=Path, required=True)
    c.add_argument("--sharp", type=Path, required=True)
    run(c.parse_args())
