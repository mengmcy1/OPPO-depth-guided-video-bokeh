"""Freeze B-derived local Gaussians, then render new pupil settings using only an NPZ.

Export uses a held-out observation and learned parameters. Replay does not
require the training set or a network. Lens controls are supplied explicitly.
"""

import argparse
import base64
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_gs_scene import LocalGS
from src.ff_optical_gs import display
from src.ff_quadrature import pupil

SCENES = {91: "金属方格", 203: "墨滴与景物", 285: "多层玩具架"}
STEPS = 17
STOPS = (0.0, 5.6, 2.8, 2.0, 1.4)


def aperture(radius, n=32, *, scheme="split"):
    return pupil(n, 1.0, device="cuda", dtype=torch.float32, scheme=scheme) * float(radius)


def select_light(samples, unit, side="full", index=None):
    """Choose from a fixed quadrature, preserving photon weights within one side."""
    if samples.ndim != 4 or unit.shape != (len(samples), 2):
        raise ValueError("Expected a stack of sub-aperture colours")
    if index is not None:
        if not 1 <= index <= len(unit) or side != "full":
            raise ValueError("Use one pupil position, one-based, or select a side")
        return samples[index - 1]
    if side == "full":
        return samples.mean(0)
    if side not in ("left", "right") or len(unit) % 2:
        raise ValueError("Split pupils require an even number of samples")
    mask = unit[:, 0] < 0 if side == "left" else unit[:, 0] > 0
    if mask.sum() * 2 != len(unit):
        raise ValueError("An equal split requires antipodal points off the centre line")
    return samples[mask].mean(0)


def rgb(value):
    return (display(value) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


@torch.inference_mode()
def export(root):
    from route3_ff_optics.data import OUT, dump, split
    from route3_ff_optics.train import settings

    from src.ff_query_surfaces import render

    from .data import load_bank, load_base, load_trained

    base = load_base()
    reader, _ = load_trained("coherent")
    start = time.monotonic()
    for idx, title in SCENES.items():
        folder = root / str(idx)
        if (folder / "export.json").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        name = next(k for k in split()[1] if k.startswith(f"training-{idx:03}-"))
        src = OUT / "batch" / name
        inputs = np.load(src / "x.npy")[:, :, :5]
        signal = torch.as_tensor(inputs.copy(), device="cuda").permute(2, 0, 1)[None].contiguous()
        bank = load_bank(name, (0, 0, 512, 0), signal, "long")
        target = base(signal)
        revised = reader(target, signal, bank).merged()
        raw = inputs[:, :, :3]
        meta = json.loads((src / "settings.json").read_text())
        commands = torch.as_tensor(settings(meta), device="cuda")
        result = {
            "scene": name,
            "title": title,
            "focus": meta["focus"],
            "strength": meta["strength"],
            "tests": {},
        }
        for code, net_output in (("base", target), ("query", revised)):
            instance = LocalGS.encode(net_output)
            out = folder / f"{code}.npz"
            if not out.exists():
                instance.store(out)
            unpacked = LocalGS.load(out)
            for x, y in [(instance.front, unpacked.front), (instance.rear, unpacked.rear)]:
                for key in vars(x):
                    torch.testing.assert_close(getattr(x, key), getattr(y, key), atol=0.0, rtol=0.0)
            closed = rgb(unpacked.render(aperture(0)[:1], 1.0))
            np.testing.assert_array_equal(closed, raw)
            ref = render(net_output, commands, aperture(1.0), base_mode="adaptive", chunk=8)
            errors = []
            for j, (focus, radius) in enumerate(commands.tolist()):
                restored = unpacked.render(aperture(radius), focus)
                error = (ref[j] - restored).abs().max()
                if error > 3.0e-6:
                    raise ValueError((name, j, float(error)))
                errors.append(float(error))
            result["tests"][code] = {
                "max_error_linear": max(errors),
                "max_error_closed": 0,
                "size": out.stat().st_size,
                "count": 2 * 512**2,
            }
        dump(folder / "export.json", result)
        print(idx, result["tests"], round(time.monotonic() - start, 3), flush=True)


@torch.inference_mode()
def replay(path, dest, focus, radius, samples, *, scheme="split", side="full", index=None):
    if dest.exists():
        raise FileExistsError(dest)
    scene = LocalGS.load(path)
    if (
        not np.isfinite(focus)
        or not 0 <= radius <= 96
        or not 1 <= samples <= 256
        or (samples > 1 and samples % 2)
    ):
        raise ValueError("Use finite focus and a pupil radius in [0,96]")
    unit = aperture(1.0, samples, scheme=scheme)
    individual = scene.render(unit * radius, focus, radius=radius, per_ray=True)
    value = select_light(individual, unit, side, index)
    if not torch.isfinite(value).all():
        raise FloatingPointError("Nonfinite scene render")
    with dest.open("xb") as fp:
        out = (
            (display(value) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
            if scene.filtered
            else rgb(value)
        )
        ok, encoded = cv2.imencode(".png", out[:, :, ::-1])
        if not ok:
            raise OSError(dest)
        fp.write(encoded)


@torch.inference_mode()
def sweep(root, selected=None):
    for idx, title in SCENES.items():
        if selected and idx not in selected:
            continue
        start = time.monotonic()
        folder = root / str(idx)
        cfg = json.loads((folder / "export.json").read_text())
        methods = [LocalGS.load(folder / f"{key}.npz") for key in ("base", "query")]
        for i, stop in enumerate(STOPS):
            path = folder / f"lossless-{i}"
            path.mkdir(exist_ok=True)
            count = STEPS if stop else 1
            for j in range(count):
                dest = path / f"{j:02}.webp"
                if dest.exists():
                    continue
                radius = 1.4 * cfg["strength"] / stop if stop else 0
                pts = aperture(radius)
                if not stop:
                    pts = pts[:1]
                pair = np.hstack([rgb(part.render(pts, 1 - j / (STEPS - 1))) for part in methods])
                ok, b = cv2.imencode(".webp", pair[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 101])
                if not ok:
                    raise OSError(dest)
                np.testing.assert_array_equal(cv2.imdecode(b, cv2.IMREAD_COLOR)[:, :, ::-1], pair)
                if not stop:
                    np.testing.assert_array_equal(pair[:, :512], pair[:, 512:])
                with dest.open("xb") as output:
                    output.write(b)
            print(title, stop, round(time.monotonic() - start, 2), flush=True)


def publish(root):
    from route3_ff_optics.data import OUT

    library = []
    for idx, title in SCENES.items():
        folder = root / str(idx)
        info = json.loads((folder / "export.json").read_text())
        values = []
        for i, stop in enumerate(STOPS):
            paths = [folder / f"lossless-{i}/{j:02}.webp" for j in range(STEPS if stop else 1)]
            for x in paths:
                if cv2.imread(str(x)).shape != (512, 1024, 3):
                    raise ValueError(x)
            values.append([base64.b64encode(p.read_bytes()).decode() for p in paths])
        refs = []
        truth = np.load(OUT / "batch" / info["scene"] / "optics.npy").reshape(512, 512, 4, 3)
        for j in range(4):
            ok, data = cv2.imencode(".webp", truth[:, :, j, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 101])
            if not ok:
                raise OSError(info["scene"])
            np.testing.assert_array_equal(cv2.imdecode(data, cv2.IMREAD_COLOR)[:, :, ::-1], truth[:, :, j])
            refs.append(base64.b64encode(data).decode())
        library.append(
            {
                "label": title,
                "id": str(idx).zfill(3),
                "focus": info["focus"],
                "strength": info["strength"],
                "images": values,
                "ref": refs,
            }
        )
    template = Path(__file__).with_name("lens.html").read_text()
    body = json.dumps(
        {"clips": library, "stops": STOPS, "steps": STEPS}, separators=(",", ":"), ensure_ascii=False
    )
    with (root / "lens-verified.html").open("x") as output:
        output.write(template.replace("__PACK__", body))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["export", "sweep", "publish", "render"])
    p.add_argument("path", type=Path)
    p.add_argument("--output", type=Path, help="A new PNG path for render")
    p.add_argument("--focus", type=float, default=0.0, help="Normalized inverse depth. 1 near, 0 far")
    p.add_argument("--radius", type=float, default=4.0, help="Defocus radius at unit separation in pixels")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument(
        "--pattern",
        choices=["split", "legacy"],
        default="split",
        help="The B native K16 labels use legacy with 16 samples",
    )
    choose = p.add_mutually_exclusive_group()
    choose.add_argument(
        "--side",
        choices=["full", "left", "right"],
        default="full",
        help="Select pupil side, not image side",
    )
    choose.add_argument("--pupil-index", type=int, help="Select one position in the aperture (one-based)")
    p.add_argument("--scenes", type=int, nargs="+", choices=sorted(SCENES), help="Subset for sweep")
    args = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if args.task == "render":
        if args.output is None:
            p.error("Supply --output path.png")
        replay(
            args.path,
            args.output,
            args.focus,
            args.radius,
            args.samples,
            scheme=args.pattern,
            side=args.side,
            index=args.pupil_index,
        )
    elif args.task == "export":
        export(args.path)
    elif args.task == "sweep":
        sweep(args.path, args.scenes)
    else:
        publish(args.path)
