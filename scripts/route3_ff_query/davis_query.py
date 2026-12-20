"""Apply the trained motion Query to DAVIS at the official fixed-focus settings.

The exposure model, SAM2 tracks, given focus, source disparity and aperture
are shared by the three arms. There is no output-dependent selection. In
particular, do not reuse a supplied user mask or the test annotations.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from route3_ff_motion.rack_video import predict
from route3_ff_motion.render import restore
from route3_ff_optics.data import OUT, dump
from route3_ff_optics.evaluate import load_model
from route3_ff_optics.flow_cases import load_raft
from route3_ff_optics.motion import load_occluder
from route3_ff_optics.prepare import fields

from src.ff_disparity import RADIUS
from src.ff_exposure_query import ExposureQuery
from src.ff_quadrature import pupil
from src.ff_rack_near import use_blocker

from .davis import RUN, archive, names, rgb_only, shared_input
from .inputs import DEST
from .transfer import decode, layers
from .video_inputs import stream_banks

ARMS = ("tracked", "trackedQ", "trackedPush")
AUTOMATIC = ("autoRack", "autoQuery", "autoPush")


def emit(path, frame):
    if path.exists():
        np.testing.assert_array_equal(cv2.imread(str(path))[:, :, ::-1], frame)
    elif not cv2.imwrite(str(path), frame[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(path)


@torch.inference_mode()
def run(selected, automatic=False, snapshots=False):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    start = time.monotonic()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    net = restore(ExposureQuery(), DEST / "moving/motion/ema.pt")
    plate = load_model(OUT, "init").shutter
    nearer = load_occluder()
    raft, transform = load_raft()
    strength = RADIUS * 0.8
    variants = AUTOMATIC if automatic else ARMS
    if snapshots:
        from .natural_lens import DEMOS, INDEX, save_snapshot

    for index, name in enumerate(selected):
        export = snapshots and name in DEMOS
        dirs = {k: RUN / "renders" / k / name for k in variants}
        if all((folder / "complete.json").is_file() for folder in dirs.values()) and not export:
            continue
        if automatic:
            track, masks, disparity, focus = shared_input(name)
            bgr = rgb_only(name)
        else:
            track = "motion"
            masks = np.load(RUN / "controls" / name / "motion.npy")
            bgr, disparity, focus = archive(name)
        rgb = np.stack(
            [cv2.resize(img, (1024, 576), interpolation=cv2.INTER_LINEAR)[:, :, ::-1] for img in bgr]
        )
        q = np.stack(
            [
                cv2.resize(z.astype("d") / 255, (1024, 576), interpolation=cv2.INTER_LINEAR).astype("f")
                for z in disparity
            ]
        )
        m = np.stack(
            [
                cv2.resize(z.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
                for z in masks
            ]
        )
        rounded = np.rint(255 * q).astype("uint8")
        use, areas = use_blocker(rounded, m, focus)
        for folder in dirs.values():
            folder.mkdir(parents=True, exist_ok=True)
        entries = []
        with ThreadPoolExecutor(5) as pool:
            writes = []
            for j, bank in stream_banks(rgb, q, m, raft, transform, compact=automatic):
                source = torch.as_tensor(fields(rgb[j], m[j], rounded[j], []), device="cuda").permute(
                    2, 0, 1
                )[None]
                prior = predict(
                    plate,
                    rgb[j, :, :, ::-1].copy(),
                    m[j],
                    q[j],
                    float(focus[j]),
                    strength,
                    blocker=nearer if use else None,
                )
                raw = layers(prior, radius=strength)
                revised = net(raw, source, bank)[0]
                if export and j == INDEX:
                    save_snapshot(revised, name, focus, disparity, masks)
                for arm in variants:
                    result = raw if arm == variants[0] else revised
                    method = "push" if arm == variants[2] else "adaptive"
                    if j == 0:
                        closed = decode(result, 0.0, disk[:1], method, True, radius=0.0)
                        if not np.array_equal(closed, rgb[j]):
                            raise ValueError((name, arm, "pinhole"))
                    frame = decode(result, 0.0, disk, method, True, radius=strength)
                    writes.append(pool.submit(emit, dirs[arm] / f"{j:05}.png", frame))
                    if len(writes) > 8:
                        writes.pop(0).result()
                entries.append(float(revised.use[:, 1].mean()))

            for task in writes:
                task.result()
        for arm, folder in dirs.items():
            path = folder / "complete.json"
            if not path.is_file():
                dump(
                    path,
                    {
                        "clip": name,
                        "frames": len(q),
                        "focus": focus.tolist(),
                        "track": track,
                        "camera": "rgb-vda" if automatic else "legacy",
                        "anchor": True,
                        "arm": arm,
                        "blocker": bool(use),
                        "areas": areas,
                        "prior_blend": entries if arm != variants[0] else None,
                        "closed_first": 0,
                    },
                )
        print(index + 1, name, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="+")
    p.add_argument("--automatic", action="store_true", help="VDA and predicted masks without focus input")
    p.add_argument("--snapshots", action="store_true", help="Export one scene each for four visual checks")
    args = p.parse_args()
    if args.snapshots and not args.automatic:
        p.error("Only the automatic DAVIS run exports example scenes")
    run(args.clips or names(), automatic=args.automatic, snapshots=args.snapshots)
