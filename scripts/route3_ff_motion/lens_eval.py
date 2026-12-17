"""Additional comparisons with prescribed background radius or known disparity.

Neither comparison is RGB-only. The first changes the physical strength once
per clip for BOTH methods, given one intended far-layer radius. The second
supplies the entire nominal signed defocus field, still with predicted masks.
The renderer runs after the ATB worker exits, so their weights never coexist.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/route3-ff-motion-2026-12-17"
DEST = RUN.parent / "route3-ff-camera-2026-12-17"
N = 11
ARMS = ["radius_ATB", "radius_L96", "radius_D32", "depth_ATB", "depth_L96", "depth_D32"]
CODES = [f"sequence-{i:02}" for i in range(16)] + [f"tilt-{i:02}" for i in range(11)]


def root(code):
    return RUN / ("movies" if code.startswith("sequence") else "tilt") / code


def prepare(folder, code, *, integer=False):
    from route3_ff_controlled import RADIUS

    from src.ff_disparity import background_gain

    p = root(code)
    primary = p / "input"
    data = json.loads((p / "scene.json").read_text())
    # Only the user-selected background radius and the predicted observations enter this branch.
    with np.load(primary / "controls.npz") as z, np.load(p / "track.npz") as t:
        setting = background_gain(z["q"], z["focus"], t["masks"], RADIUS, data["k"])
    # The author demo writes integer strengths. Use the same quantization
    # and gain for both arms. K=4..32 is the previously calibrated range.
    if integer:
        setting["continuous_gain"] = setting["gain"]
        setting["k"] = int(np.clip(round(16.0 * setting["gain"]), 4, 32))
        setting["gain"] = setting["k"] / 16.0
        setting["applied_px"] = setting["native_px"] * setting["gain"]
    # Diagnostic branch. It uses a single centre depth per pixel. It cannot see sharp layers.
    if code.startswith("tilt"):
        with np.load(primary / "known.npz") as z:
            q = z["q"]
            focus = z["focus"]
    else:
        planes = np.array([-data["k"], 0.0, data["ro"]]) / RADIUS + 0.56
        assert planes.min() >= 0 and planes.max() <= 1
        bins = np.rint(255 * planes).astype("uint8")
        q = np.stack([bins[np.load(p / f"frames/{i:03d}.npz")["ids"]] for i in range(N)])
        focus = np.full(N, 0.56)
    assert q.shape == (N, 720, 1280) and q.dtype == np.uint8
    np.savez_compressed(folder / f"{code}.npz", q=q, focus=focus)
    (folder / f"{code}.json").write_text(json.dumps(setting))


def inputs(folder, code, mode):
    given = mode == "depth"
    f = folder / f"{code}.npz" if given else root(code) / "input/controls.npz"
    gain = 1.0 if given else json.loads((folder / f"{code}.json").read_text())["gain"]
    with np.load(f) as z:
        return z["q"], z["focus"], gain


@torch.inference_mode()
def atb(folder, codes):
    import route3_v2data_baseline_dev3_video as video
    from route3_v2data_bokeh_dev15 import configure_gpu

    rev = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
    assert rev == video.FROZEN["author_commit"]
    configure_gpu(30)
    torch.manual_seed(0)
    pipe = video.get_pipeline()
    ids = range(1, N + 1)
    for code in codes:
        rgb = [root(code) / f"input/{j:05}.png" for j in ids]
        for mode in ("radius", "depth"):
            if mode == "depth" and code.startswith("tilt"):
                continue
            q, fd, gain = inputs(folder, code, mode)
            torch.manual_seed(0)
            frames, _ = video.run_clip(pipe, folder / (code + mode), rgb, q, fd, [16.0 * gain] * N, 4, 2, ids)
            # Each group uses bounded scratch space on the output volume.
            np.save(folder / (code + mode + ".npy"), np.stack([frames[j] for j in ids]))
            print("ATB", code, mode, gain, flush=True)


def reference_atb(folder, code, mode):
    if mode == "depth" and code.startswith("tilt"):
        return np.stack(
            [cv2.imread(str(root(code) / f"atb-known/{i + 1:05}.png"))[:, :, ::-1] for i in range(N)]
        )
    return np.load(folder / (code + mode + ".npy"), mmap_mode="r")


@torch.inference_mode()
def render(folder, codes, dest, matched=False):
    from route3_ff_controlled import RADIUS

    from route3_ff_motion.camera import NETS
    from route3_ff_motion.render import Render
    from src.ff_subject import distance_at, pair

    arms = json.loads((dest / "methods.json").read_text())
    params = {**NETS, "weights": DEST / "matched/net.pt"} if matched else NETS
    gs = Render(RUN / "kernel", params, ("adaptive",), device_controls=True, prune=True)
    scorer = subprocess.Popen(
        [
            str(ROOT.parent / "envs/conda-magicbokeh/bin/python"),
            "-u",
            "-m",
            "route3_ff_motion.lens_eval",
            "--score",
            str(dest),
        ],
        stdin=subprocess.PIPE,
    )
    size = (1024, 576)
    try:
        for code in codes:
            p = root(code)
            frames = np.empty((N, len(arms) + 1, 576, 1024, 3), np.uint8)
            with np.load(p / "track.npz") as t:
                masks = np.stack(
                    [
                        cv2.resize(m.astype("uint8"), size, interpolation=cv2.INTER_NEAREST_EXACT) > 0
                        for m in t["masks"]
                    ]
                )
            d = distance_at(masks)
            x = [cv2.imread(str(p / f"input/{i + 1:05d}.png")) for i in range(N)]
            for off, mode in [(1, "radius"), (len(arms) // 2 + 1, "depth")]:
                q, fd, gain = inputs(folder, code, mode)
                if not matched:
                    frames[:, off] = reference_atb(folder, code, mode)
                for i in range(N):
                    q_i = cv2.resize(q[i].astype("f") / 255.0, size, interpolation=cv2.INTER_AREA)
                    for col, (samples, pattern) in enumerate(
                        [(96, "legacy"), (32, "split" if matched else "disk")]
                    ):
                        frames[i, off + col + int(not matched)] = gs(
                            x[i],
                            None,
                            None,
                            masks[i],
                            q_i,
                            float(fd[i]),
                            strength=RADIUS * 0.8 * gain,
                            adjacent=pair(masks, i, d),
                            samples=samples,
                            scheme=pattern,
                        )["adaptive"]
            for i in range(N):
                with np.load(p / f"frames/{i:03}.npz") as z:
                    frames[i, 0] = cv2.resize(z["ref"], size, interpolation=cv2.INTER_AREA)
            if not matched and code in (
                "sequence-04",
                "sequence-13",
                "sequence-10",
                "sequence-15",
                "tilt-10",
                "tilt-02",
            ):
                panel = np.concatenate(
                    [
                        np.hstack(
                            [
                                cv2.resize(v, (384, 216), interpolation=cv2.INTER_AREA)
                                for v in frames[5, [0, off, off + 1, off + 2]]
                            ]
                        )
                        for off in (1, 4)
                    ]
                )
                if not cv2.imwrite(str(dest / f"{code}.png"), panel[:, :, ::-1]):
                    raise OSError
            payload = (folder / f"{code}.json").read_text()
            scorer.stdin.write((json.dumps([code, payload]) + "\n").encode())
            scorer.stdin.write(memoryview(frames).cast("B"))
            scorer.stdin.flush()
    finally:
        scorer.stdin.close()
        if scorer.wait() != 0:
            raise RuntimeError("Scoring failed")
    assert all((dest / f"{c}.json").exists() for c in codes)
    print("fallbacks", gs.fast.fallbacks)


@torch.inference_mode()
def score(dest):
    from route3_ff_atb import put

    from route3_ff_motion.local_eval import models, score_payload

    arms = json.loads((dest / "methods.json").read_text())
    nets = models()
    pipe = sys.stdin.buffer
    while line := pipe.readline():
        code, settings = json.loads(line)
        x = np.empty((N, len(arms) + 1, 576, 1024, 3), np.uint8)
        if pipe.readinto(memoryview(x).cast("B")) != x.nbytes:
            raise RuntimeError("Incomplete clip")
        y = score_payload(x, code, root(code), arms, nets)
        y["setting"] = json.loads(settings)
        put(dest / f"{code}.json", y)
        print(code, [round(e["PSNR"], 3) for e in y["mean"].values()], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--atb", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--score", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--integer", action="store_true", help="Round the common native K like the ATB example")
    p.add_argument(
        "--matched",
        action="store_true",
        help="Add local32 and local96 using exactly the integer comparison controls",
    )
    p.add_argument("--limit", type=int, default=3)
    p.add_argument("codes", nargs="*")
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.atb:
        return atb(args.atb, args.codes)
    if args.score:
        return score(args.score)
    dest = DEST / ("lens-matched" if args.matched else "lens-integer" if args.integer else "lens")
    arms = ["radius_M96", "radius_S32", "depth_M96", "depth_S32"] if args.matched else ARMS
    dest.mkdir(exist_ok=True)
    codes = [c for c in CODES[args.start : args.start + args.limit] if not (dest / (c + ".json")).exists()]
    if not codes:
        return
    if not (dest / "methods.json").exists():
        (dest / "methods.json").write_text(json.dumps(arms))
    assert json.loads((dest / "methods.json").read_text()) == arms
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp).resolve()
        for code in codes:
            prepare(folder, code, integer=args.integer or args.matched)
            if args.matched:
                settings = json.loads((folder / (code + ".json")).read_text())
                assert settings == json.loads((DEST / f"lens-integer/{code}.json").read_text())["setting"]
        if args.matched:
            return render(folder, codes, dest, True)
        subprocess.run(
            [
                str(ROOT.parent / "envs/conda-any2bokeh/bin/python"),
                "-u",
                "-m",
                "route3_ff_motion.lens_eval",
                "--atb",
                str(folder),
                *codes,
            ],
            check=True,
        )
        render(folder, codes, dest)


if __name__ == "__main__":
    main()
