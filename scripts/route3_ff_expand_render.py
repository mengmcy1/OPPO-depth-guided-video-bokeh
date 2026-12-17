"""Paired optics from frozen geometry. Concatenate colours only, retaining independent transformations."""

import argparse
import time
from dataclasses import replace

import cv2
import numpy as np
import torch
from route3_ff_expand import ARCHIVE, MIDDLE, RUN, SCENES, read, schedule, write
from route3_ff_model import encode, load_frozen, load_layers, window
from route3_ff_ppt_metrics import OUT as PILOT
from route3_ff_video import DEFAULT
from route3_ovg_data import srgb_to_linear

from src.aperture_renderer import aperture_disk, linear_to_srgb
from src.ff_detail import lift, window_intrinsics
from src.ff_disparity import disparity_surfaces
from src.ff_pupil import prefilter, step_backing
from src.ff_splat import build_frame, integrate

N = 96


def fields(net, name, number):
    """Exactly the original temporal windows, including on single-frame clips."""
    folder = (PILOT if name in SCENES else RUN) / name
    part = next(row for row in read(folder / "prior.json") if row["start"] <= number < row["end"])
    start, stop = part["start"], part["end"]
    with np.load(folder / f"inputs/prior-{start:06}.npz") as z:
        data = dict(z)
    if "rgb" in data:
        images = data.pop("rgb")
    else:
        images = [np.load(folder / f"inputs/{j:06d}.npy") for j in range(start, stop)]
    images = [srgb_to_linear(i.astype("f") / 255.0) for i in images]
    intr = window_intrinsics(data["predicted_K"], part["native_shape"], images[0].shape[:2])
    inp = window(images, data, number - start, intr)
    frozen, tear, head = net
    feat, _, t = encode(frozen, tear, inp)
    pred = head(feat)
    f = {
        "K": intr[number - start],
        "z": pred["front"][0].cpu().numpy(),
        "z2": pred["rear"][0].cpu().numpy(),
        "rear": pred["color"][0].permute(1, 2, 0).cpu().numpy(),
        "tears": (t[0] > 0.5).cpu().numpy(),
        "prob": pred["prob"][0].cpu().numpy(),
    }
    source = ARCHIVE / name
    obs = cv2.imread(str(source / f"rgb/{number:05}.png"))
    rgb, f = lift(obs, images[number - start], f, (0, 112, 512, 288), (1024, 576))
    return rgb, f


def inputs(net, name, number, closed=False):
    rgb, f = fields(net, name, number)
    source = ARCHIVE / name
    path = next((source / "disparity").glob(f"{number:05d}_zf_*.png"))
    strength = read(source / "pred_any2bokeh/input_check.json")["K"]
    focus = float(path.stem.split("_zf_")[1])
    disparity = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert disparity.shape == (576, 1024) and disparity.dtype == np.uint8
    lens = float(f["K"][0, 0]) * 0.025 / 1.4
    mask = np.zeros(disparity.shape, bool)
    f, focus = disparity_surfaces(f, disparity.astype("f") / 255, focus, strength, lens, mask, None)
    if closed:
        return rgb, rgb, f, focus
    color, f, _ = step_backing(rgb, f, mask, focus, lens, resolve=True)
    return rgb, color, f, focus


def emit(color, z, focus, lens):
    r = lens * (1 / z - 1 / focus)
    return [prefilter(c, r, N, 1.35) for c in (color, linear_to_srgb(color).clamp(0, 1))]


def build(rgb, color, f, focus, closed=False):
    k, z, rear, c, b = [torch.as_tensor(x, device="cuda") for x in (f["K"], f["z"], f["z2"], color, f["rear"])]
    lens = 0.0 if closed else float(f["K"][0, 0]) * 0.025 / 1.4
    front, other = emit(c, z, focus, lens)
    backs = emit(b, rear, focus, lens)
    gs = build_frame(front, k, z, rear, backs[0], f["tears"])
    # Eight channels are supported natively, avoiding padding inside each pupil sample.
    secondary = other.repeat_interleave(5, 0).repeat_interleave(5, 1).reshape(-1, 3)
    raw = torch.as_tensor(rgb, device="cuda")

    def pack(left, right):
        return torch.cat((left, right, torch.zeros_like(left[..., :2])), dim=-1)

    gs.rgb = pack(raw, linear_to_srgb(raw))
    gs.front = replace(gs.front, colors=pack(gs.front.colors, secondary))
    gs.back_rgb = pack(*backs)
    gs.rear = replace(gs.rear, colors=gs.back_rgb.reshape(-1, 8))
    return gs


def project(gs, focus, front_raster=None):
    disk = aperture_disk(N, 0.025 / 1.4, device="cuda", dtype=gs.K.dtype)
    total = torch.zeros_like(gs.rgb)
    for group in disk.split(16):
        total += integrate(gs, focus, 1.4, len(group), pupil_offsets=group, front_raster=front_raster)[
            "layers"
        ] * (len(group) / N)
    if not torch.isfinite(total).all():
        raise ValueError("Invalid image")
    return total


def display(total):
    out = torch.cat([linear_to_srgb(total[..., :3]), total[..., 3:6]], -1)
    return (out.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()


def check(net):
    meta = []
    for name in SCENES:
        a = inputs(net, name, MIDDLE)
        t = time.monotonic()
        result = display(project(build(*a), a[-1]))
        elapsed = time.monotonic() - t
        expected = np.dstack(
            [
                cv2.imread(str(PILOT / name / method / f"{MIDDLE:05}.png"))[:, :, ::-1]
                for method in ("pred_3dgs", "pred_srgb")
            ]
        )
        error = abs(result.astype("f") - expected)
        row = {
            "name": name,
            "time": elapsed,
            "mean": float(error.mean()),
            "max": int(error.max()),
            "changed": int((error > 0).sum()),
        }
        print(row, flush=True)
        meta.append(row)
    write(RUN / "dual-check.json", meta)


def render(net):
    check_rows = read(RUN / "dual-check.json")
    assert len(check_rows) == 4 and all(r["max"] == 0 for r in check_rows)
    plan = read(RUN / "plan.json")
    assert plan == schedule()
    start = time.monotonic()
    jobs = [(r, MIDDLE) for r in plan] + [(r, i) for r in plan if r["video"] for i in range(25) if i != MIDDLE]
    done = 0
    failures = []
    for j, (task, i) in enumerate(jobs):
        name = task["name"]
        folder = RUN / name
        meta = folder / f"{i:05}.json"
        if meta.exists():
            continue
        for _ in range(240):
            if (folder / "prior.json").exists() or (RUN / "priors.json").exists():
                break
            time.sleep(0.5)
        try:
            if not (folder / "prior.json").exists():
                raise FileNotFoundError(name)
            begin = time.monotonic()
            values = inputs(net, name, i)
            if i == MIDDLE and task["video"] and not (folder / "zero.json").exists():
                center = inputs(net, name, i, closed=True)
                zero = display(integrate(build(*center, closed=True), center[-1], float("inf"), 1)["layers"])
                ref = cv2.imread(str(ARCHIVE / name / f"rgb/{i:05d}.png"))[:, :, ::-1]
                err = np.abs(zero.astype("f") - np.dstack((ref, ref)))
                assert err.mean() < 0.01
                write(folder / "zero.json", {"mean": float(err.mean()), "max": int(err.max())})
            gs = build(*values)
            pred = display(project(gs, values[-1]))
            del gs
            for m, img in zip(["linear", "srgb"], np.split(pred, 2, axis=-1)):
                target = folder / m
                target.mkdir(exist_ok=True)
                path = target / f"{i:05d}.png"
                if path.exists() or not cv2.imwrite(
                    str(path), img[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2]
                ):
                    raise OSError(path)
            write(meta, {"scene": name, "index": i, "seconds": time.monotonic() - begin})
            done += 1
        except (OSError, RuntimeError, ValueError) as exc:
            failures.append([name, i, str(exc)])
            print("FAILED", name, i, exc, flush=True)
            if len(failures) >= 3 and len({v[-1] for v in failures[-3:]}) == 1:
                raise
        if j % 10 == 0 or j == len(plan) - 1:
            print(
                "done",
                j + 1,
                "of",
                len(jobs),
                name,
                i,
                "elapsed",
                round(time.monotonic() - start, 2),
                "failed",
                len(failures),
                flush=True,
            )
    write(
        RUN / "render.json",
        {
            "jobs": len(jobs),
            "generated": done,
            "failures": failures,
            "seconds": time.monotonic() - start,
            "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "render"])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        net = (*load_frozen(), load_layers(DEFAULT / "layers-v3/step-2400.pt"))
        if args.mode == "check":
            check(net)
        else:
            render(net)


if __name__ == "__main__":
    main()
