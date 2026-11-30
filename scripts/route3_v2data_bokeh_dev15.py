"""Evaluate frozen specialist bokeh adapters on the camfix development cases."""
import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from route3_v2data_baseline_dev3 import ROOT, SHAPE, central_square, coc_slope, model_canvas, p1_control, read, write
from route3_v2data_baseline_dev3_methods import CONFIGS, DEPTHS, REPOSITORIES, q8, renderer, unit_range

OUT = ROOT / "outputs/route3-v2data-bokeh-baselines-dev15-2026-11-30"
CAMFIX = ROOT / "outputs/route3-v2data-ffgs-baselines-camfix-2026-11-30"
LEGACY = ROOT / "outputs/route3-baseline-dev3-2026-11-20-01"
IDEAL = ROOT.parent / "route3-cache/stage3-baseline-dev15-20261124"
SAME_DEPTH = ("bokehme", "mpib", "drbokeh")
FRAMES = (1, 30, 60)
PANEL_SCENES = ("003", "004", "005", "008")
OUR = "v2-4k-query"


def packets(output):
    for path in sorted((output / "inputs").glob("development-*/f*.json")):
        meta = read(path)
        yield path.parent.name, meta["frame"], path, meta


def arrays(path, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part.npz")
    np.savez(temporary, **fields)
    temporary.replace(path)


def output_frame(output, label, scene, frame):
    return output / "predictions" / label / scene / f"f{frame:03d}"


def configure_gpu(max_gib=24):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    allowed = max_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., allowed))
    torch.set_num_threads(3)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    return torch


def prepare(output):
    import torch

    import route3_v2data_E0_v4_optics as optics
    from route3_v2data_E0_evaluate import EInputs
    from route3_v2data_ffgs import case_targets, disp, jobs, observed_target, p2_focus, reference

    configure_gpu(8)
    inputs = EInputs(optics.v3.MODE)
    model, _, geometry_sha = optics.checkpoint("v2", 4000, stitch=False)
    failures = []
    prepared = 0
    with torch.inference_mode():
        for cohort, scene, frame, unit, _, cases in jobs():
            if cohort != "development":
                continue
            stem = output / "inputs" / scene / f"f{frame:03d}"
            if stem.with_suffix(".json").is_file():
                prepared += 1
                continue
            try:
                rgb, K = observed_target(unit, scene, frame)
                gt = reference(unit, scene, frame, K)
                label = unit / "labels" / f"f{frame:03d}-pinhole.npz"
                with np.load(label) as a:
                    bg = gt["valid"] & ~np.isin(a["object_id"], gt["foreground"])
                old_support = CAMFIX / "optical-support" / scene / f"f{frame:03d}.npz"
                if not old_support.is_file():
                    raise FileNotFoundError(old_support)
                targets, skips = case_targets(cases, unit, scene, gt, K, cache=old_support)
                depth = optics.predict(model, inputs.native(scene, frame))["decoded"][0, 0].reciprocal().cpu().numpy()
                cases = []
                for case, subject, _, _ in targets:
                    ground_focus = p2_focus(gt["gt"], subject)
                    own_focus = p2_focus(depth, subject)
                    if ground_focus is None or own_focus is None:
                        skips.append(dict(case=case["id"], focus_index=case["focus_index"],
                                          fstop=case["fstop"], error="No valid pixels for shared P2 subject"))
                        continue
                    cases.append(dict(case, gt_focus=ground_focus, our_focus=own_focus))
                target_rgb = disp(torch.as_tensor(rgb, dtype=torch.float32))
                arrays(stem.with_suffix(".npz"), rgb=target_rgb, K=K, gt=gt["gt"], depth=depth, background=bg)
                write(stem.with_suffix(".json"), dict(scene=scene, frame=frame, cases=cases, skips=skips))
                prepared += 1
                print("PREPARED", scene, frame, prepared, flush=True)
            except (ValueError, KeyError, OSError, RuntimeError, FloatingPointError) as error:
                failures.append(dict(scene=scene, frame=frame, reason=str(error)))
                print("PREPARATION_SKIP", scene, frame, str(error), flush=True)
    write(output / "preparation.json", dict(frames=prepared, geometry_sha256=geometry_sha, failures=failures))


def render_frozen(output, method, arm, *, packet_source=None, optical_support=None, memory_gib=24, inventory_tag=""):
    started = time.monotonic()
    conf_path = ROOT / "configs" / CONFIGS[method]
    config = read(conf_path)
    repo = ROOT.parent / REPOSITORIES[method]
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    old = read(LEGACY / "inventory" / f"{method}-native.json")
    config_sha = hashlib.sha256(conf_path.read_bytes()).hexdigest()
    inventory = dict(method=method, arm=arm, author_commit=commit, config=CONFIGS[method], config_sha256=config_sha,
                     depth=DEPTHS[method] if arm == "native" else "v2@4k decoded front",
                     environment=Path(sys.executable).parent.parent.name, failures=[])
    label = f"{method}-{arm}"
    rows = 0
    try:
        if commit != old["author_commit"] or config_sha != old["config_sha256"]:
            raise ValueError("Repository or config does not match the frozen 11-20 inventory")
        torch = configure_gpu(memory_gib) if method != "deeplens" else None
        cv2.setNumThreads(2)
        infer, render = renderer(method, repo, config, arm)
        response = 1.
        if method in ("magicbokeh", "bokehdiff"):
            control = read(LEGACY / "calibration" / method / "control.json")
            response = control["radius_per_native_strength"]
            inventory["calibration"] = control
        for scene, frame, path, meta in (packets(output) if packet_source is None else packet_source):
            dest = output_frame(output, label, scene, frame)
            if dest.with_suffix(".json").is_file() and method != "bokehdiff":
                rows += len(read(dest.with_suffix(".json"))["rows"])
                continue
            try:
                with np.load(path.with_suffix(".npz")) as inputs:
                    rgb = q8(model_canvas(inputs["rgb"])).astype(np.float32) / 255
                    K = inputs["K"]
                    if arm == "native":
                        disparity, state = infer(rgb)
                        _, fit = p1_control(disparity, inputs["gt"], inputs["background"], 1.)
                        a, b = fit["a"], fit["b"]
                    else:
                        inv = np.reciprocal(inputs["depth"].astype(np.float64))
                        disparity, state = model_canvas(unit_range(inv)), None
                        a = 1 / np.ptp(inv)
                        b = -float(inv.min()) * a
                        fit = None
                root = CAMFIX/"optical-support" if optical_support is None else optical_support
                support = root / scene / f"f{frame:03d}.npz"
                with np.load(support) as cached:
                    subjects = {case["id"]:cached[case["id"] + "/subject"] for case in meta["cases"]}
            except (ValueError, KeyError, OSError, RuntimeError, FloatingPointError) as error:
                inventory["failures"].append(dict(scene=scene, frame=frame, reason=str(error)))
                print("DEPTH_SKIP", label, scene, frame, str(error), flush=True)
                continue
            predictions, audits = {}, []
            for case in meta["cases"]:
                for mode in ("P", "G"):
                    key = f"{case['id']}/{mode}"
                    try:
                        # P1 maps a metric focus through the per-frame affine fit.
                        focus = (case["focus_m"] if arm == "native" else case["our_focus"]) if mode == "P" else case["gt_focus"]
                        slope = coc_slope(K, case["fstop"], focus) * SHAPE[0] / 512 / abs(a) / response
                        seed = 42 + 60 * int(scene.split("-")[1]) + frame - 1
                        begin = time.monotonic()
                        result, audit = render(rgb, disparity, a / focus + b, slope, state, subjects[case["id"]], seed)
                        if torch is not None:
                            torch.cuda.synchronize()
                        picture = central_square(result.astype(np.float32) / 255)
                        if not np.isfinite(picture).all() or picture.shape != (512, 512, 3):
                            raise ValueError("Invalid adapter image")
                        preds = dict(case=case["id"], mode=mode, fstop=case["fstop"], focus_index=case["focus_index"],
                                     focus_m=focus, protocol="P1" if mode == "P" and arm == "native" else mode)
                        used_inverse = (audit["focus_used"] - b) / a
                        audits.append(dict(**preds, audit=audit,
                                           focus_used_m=1 / used_inverse if used_inverse > 0 else None,
                                           seconds=time.monotonic() - begin))
                        predictions[key] = picture
                    except (ValueError, KeyError, OSError, RuntimeError, FloatingPointError, TypeError, AssertionError) as error:
                        inventory["failures"].append(dict(scene=scene, frame=frame, case=case["id"], mode=mode, reason=str(error)))
                        print("RENDER_SKIP", label, scene, key, str(error), flush=True)
                        if torch is not None:
                            torch.cuda.empty_cache()
            arrays(dest.with_suffix(".npz"), **predictions)
            write(dest.with_suffix(".json"), dict(rows=audits, fit=fit))
            rows += len(audits)
            print("RENDERED", label, scene, frame, rows, flush=True)
    except (ValueError, KeyError, OSError, RuntimeError, ImportError) as error:
        inventory["failures"].append(dict(reason=f"{type(error).__name__}: {error}"))
        raise
    finally:
        inventory.update(completed=rows, wall_seconds=time.monotonic() - started)
        write(output / "inventory" / f"{label}{inventory_tag}.json", inventory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "render", "ours", "ideal", "collect"))
    parser.add_argument("--method", choices=tuple(CONFIGS))
    parser.add_argument("--arm", choices=("native", "shared-depth"), default="native")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.action == "render":
        if args.method is None or (args.arm == "shared-depth" and args.method not in SAME_DEPTH):
            parser.error("Select a supported method and depth condition")
        render_frozen(args.output, args.method, args.arm)
    elif args.action == "prepare":
        prepare(args.output)
    else:
        from route3_v2data_bokeh_dev15_report import collect, ideal, ours
        {"collect": collect, "ideal": ideal, "ours": ours}[args.action](args.output)


if __name__ == "__main__":
    main()
