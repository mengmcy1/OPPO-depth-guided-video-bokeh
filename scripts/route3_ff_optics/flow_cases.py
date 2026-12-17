"""Locate discrepancies in the 27-clip fixed-focus presentation table.

Render the original lossless pairs in the route3 environment. Measure RAFT
in conda-magicbokeh with the same two-item batches as the archived table.
"""

import argparse
import json
import time

import cv2
import numpy as np
import torch

from .data import OUT, dump

CASES = ("tilt-10", "sequence-13")
ROOT = OUT / "flow"
ARCH = OUT.parent / "route3-ff-full-review-2026-12-17"
NAMES = ("raw", "ref", "ATB", "single")


def average_check():
    table = {
        path.stem: json.loads(path.read_text())["values"] for path in (ARCH / "measured").glob("*.json")
    }
    if len(table) != 27:
        raise ValueError("Incomplete original development table")

    def paired(metric, excluded=()):
        codes = [k for k in sorted(table) if k not in excluded]
        a, b = np.array([[table[k][arm][metric] for arm in ("single", "ATB")] for k in codes]).T
        dif = a - b
        samples = np.random.default_rng(1217).choice(dif, (10000, len(codes)), replace=True)
        return {
            "n": len(codes),
            "single": a.mean(),
            "ATB": b.mean(),
            "mean": dif.mean(),
            "median": np.median(dif),
            "wins": int(((dif > 0) if metric in ("PSNR", "SSIM") else (dif < 0)).sum()),
            "mean_ci95": np.percentile(samples.mean(1), [2.5, 97.5]).tolist(),
            "median_ci95": np.percentile(np.median(samples, axis=1), [2.5, 97.5]).tolist(),
            "delta": dict(zip(codes, dif)),
        }

    return {
        k: {
            "all": paired(k),
            "without": paired(k, CASES),
            "without_tilt": paired(k, CASES[:1]),
            "without_sequence": paired(k, CASES[1:]),
        }
        for k in ("FD", "RM")
    }


@torch.inference_mode()
def reconstruct():
    from route3_ff_motion.edge_validate import (
        RADIUS,
        SAVE,
        background_gain,
        evaluate,
        fields,
        read,
        read_input,
        resize,
        simulator,
        source,
    )

    net = simulator(("adaptive",))
    t0 = time.monotonic()
    for code in CASES:
        folder, q, f, m = source(code)
        meta = read(folder / "scene.json")
        assert meta["ro"] == 0.0 and max(map(abs, meta.get("bg_velocity", [0, 0]))) == 0
        loc = ROOT / code
        loc.mkdir(parents=True)
        ratio = read(SAVE.parent / f"augmented/{code}.json")["estimates"]["aug"]["used"]
        radius = background_gain(q, f, m, RADIUS, 8)["native_px"]
        samples = []
        frames = []
        support = []
        for i, mask, z, adj in fields(q, m):
            src = read_input(folder, i)
            v, _ = evaluate(
                net, src, mask, z, float(f[i]), adj, RADIUS * 0.8, radius * 0.8, ratio, ["single"], i
            )
            atb = cv2.imread(str(folder / f"atb/{i + 1:05d}.png"))[:, :, ::-1]
            with np.load(folder / f"frames/{i:03}.npz") as data:
                ref = resize(data["ref"])
                original = resize(data["raw"])
                np.testing.assert_array_equal(original, resize(src)[:, :, ::-1])
                a = data["subject"].astype("f")
                true = a > 0.5
                iou = float((m[i] & true).sum() / (m[i] | true).sum())
                support.append(resize(a))
            frames.append(np.stack([original, ref, atb, v["single"]]))
            y, x = np.nonzero(mask)
            area = int(mask.sum())
            samples.append(
                {
                    "frame": i + 1,
                    "iou": iou,
                    "area": area,
                    "center": [float(x.mean()), float(y.mean())],
                    "focus": float(f[i]),
                    "delta_focus_px": float((f[i] - f[i - 1]) * RADIUS * 0.8) if i else 0.0,
                    "core_q": float(np.median(z[mask])),
                    "bg_q": float(np.median(z[~mask])),
                }
            )
        with (loc / "raw.npy").open("xb") as file:
            np.save(file, np.stack(frames))
        with (loc / "alpha.npy").open("xb") as file:
            np.save(file, np.stack(support))
        dump(
            loc / "meta.json",
            {
                "scene": meta,
                "controls": samples,
                "radius": radius,
                "ratio": ratio,
                "velocity_576": (np.asarray(meta["velocity"]) * 0.8).tolist(),
            },
        )
        print(code, round(time.monotonic() - t0, 1), flush=True)
    dump(ROOT / "paired.json", average_check())


def load_raft():
    import os

    os.environ.setdefault("TORCH_HOME", str(OUT.parents[1] / "models/metrics"))
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    weights = Raft_Large_Weights.C_T_SKHT_V2
    return raft_large(weights=weights).cuda().eval(), weights.transforms()


def pair_flow(batch, model, transform):
    # Use the same memory layout, normalized input and batch size as quality().
    x = (
        torch.from_numpy(batch).to("cuda").transpose(0, 1).permute(0, 1, 4, 2, 3).contiguous().float()
        / 255.0
    )
    result = []
    for i in range(1, x.size(1)):
        a, b = transform(x[:, i - 1], x[:, i])
        result.append(model(a, b)[-1])
    return torch.stack(result), x


@torch.inference_mode()
def reference():
    model, transform = load_raft()
    for code in CASES:
        folder = ROOT / code
        frames = np.load(folder / "raw.npy", mmap_mode="r")
        archive = json.loads((ARCH / "measured" / (code + ".json")).read_text())["values"]
        check = {}
        fields = {}
        for method in ["single", "ATB", "raw"]:
            values, x = pair_flow(
                np.ascontiguousarray(frames[:, [1, NAMES.index(method)]]), model, transform
            )
            if "ref" in fields:
                torch.testing.assert_close(values[:, 0], fields["ref"], rtol=1e-5, atol=1e-5)
            fields[method] = values[:, 1]
            fields["ref"] = values[:, 0]
            fd = (values[:, 1] - values[:, 0]).abs().mean((1, 2, 3)).cpu().numpy()
            error = x[1] - x[0]
            rm = error.diff(dim=0).abs().mean((1, 2, 3)).cpu().numpy()
            psnr = float(-10 * error.square().mean().log10())
            check[method] = {
                "FD": float(fd.mean()),
                "RM": float(rm.mean()),
                "PSNR": psnr,
                "pair_fd": fd.tolist(),
                "pair_rm": rm.tolist(),
            }
            print(code, method, check[method]["FD"], fd.round(3), flush=True)
            if method in archive:
                for key in ["FD", "RM", "PSNR"]:
                    np.testing.assert_allclose(check[method][key], archive[method][key], rtol=0, atol=2e-5)
        with (folder / "raft.npy").open("xb") as file:
            np.save(file, torch.stack([fields[m] for m in NAMES], 1).cpu().numpy())
        dump(folder / "replay.json", check)


def support(alpha, frames, velocity):
    """Conservative foreground cores and pairwise unoccluded, static reference pixels."""
    h, w = alpha.shape[-2:]
    y, x = np.mgrid[:h, :w].astype("f")
    core = []
    clear = []
    for i in range(len(alpha) - 1):
        q = alpha[i]
        following = alpha[i + 1]
        at = cv2.remap(following, x + velocity[0], y + velocity[1], cv2.INTER_LINEAR)
        core.append(cv2.erode(((q > 0.999) & (at > 0.999)).astype("uint8"), np.ones((11, 11), "uint8")) > 0)
        apart = cv2.distanceTransform((np.maximum(q, following) <= 1.0e-4).astype("uint8"), cv2.DIST_L2, 5)
        same = (frames[i, 1] == frames[i + 1, 1]).all(-1) & (frames[i, 0] == frames[i + 1, 0]).all(-1)
        clear.append(np.where(same, apart, 0))
    return np.stack(core), np.stack(clear)


@torch.inference_mode()
def perturb():
    """Sensitivity only. Never enter modified pairs in the reported evaluation."""
    net, transform = load_raft()
    for code in CASES:
        start = time.monotonic()
        folder = ROOT / code
        x = np.load(folder / "raw.npy", mmap_mode="r")
        a = np.load(folder / "alpha.npy", mmap_mode="r")
        v = json.loads((folder / "meta.json").read_text())["velocity_576"]
        core, dist = support(a, x, v)
        noise = np.random.default_rng(1217).choice([-1, 1], size=dist.shape[1:]).astype("f")
        for trial in ("freeze", "texture1", "texture2", "texture1b", "texture4"):
            if (folder / (trial + ".json")).exists():
                continue
            if trial == "texture1b":
                noise = np.random.default_rng(489).choice([-1, 1], size=dist.shape[1:]).astype("f")
            response = []
            for i, d in enumerate(dist):
                # Only modify pixels >8px from either exposure and confirmed static
                # in both reference and raw frames. Taper weights by a 4px ramp.
                ramp = np.clip((d - 8.0) / 4.0, 0, 1)
                out = {}
                for idx in [2, 3]:
                    data = x[i : i + 2, [1, idx]].astype("f")
                    original = data.copy()
                    if trial == "freeze":
                        data[1, 1] += np.rint((data[0, 1] - data[1, 1]) * ramp[..., None])
                    else:
                        amplitude = int(trial[7])
                        signal = noise * np.rint(ramp * amplitude)
                        # No clipping: all four images receive exactly the same byte offset.
                        available = (data.min((0, 1, 4)) >= amplitude) & (
                            data.max((0, 1, 4)) <= 255 - amplitude
                        )
                        data += (signal * available)[None, None, :, :, None]
                        np.testing.assert_array_equal(data[1] - data[0], original[1] - original[0])
                        np.testing.assert_array_equal(
                            data[:, 1] - data[:, 0], original[:, 1] - original[:, 0]
                        )
                    assert (data[:, :, d <= 8] == original[:, :, d <= 8]).all()
                    flow, _ = pair_flow(data.astype("uint8"), net, transform)
                    fd = (flow[0, 0] - flow[0, 1]).abs().mean(0).cpu().numpy()
                    estimate = flow[0, 1].cpu().numpy()
                    out[NAMES[idx]] = {
                        "fd": float(fd.mean()),
                        "bg": float(fd[d > 12].mean()),
                        "fg": float(fd[core[i]].mean()),
                        "static_abs": float(np.abs(estimate[:, d > 12]).mean()),
                        "abs_image_change": float(abs(data - original).mean()),
                        "largest_image_change": float(abs(data - original).max()),
                    }
                response.append(out)
            result = {k: float(np.mean([r[k]["fd"] for r in response])) for k in ("ATB", "single")}
            print(code, trial, result, round(time.monotonic() - start, 1), flush=True)
            dump(folder / (trial + ".json"), {"means": result, "frames": response})


@torch.inference_mode()
def interventions(*, fixed_gap=False):
    """Hold optics or change the mask alone. Diagnostic changes, no training."""
    from route3_ff_motion.edge_validate import (
        RADIUS,
        SAVE,
        background_gain,
        evaluate,
        fields,
        read,
        read_input,
        simulator,
        source,
    )

    net = simulator(("adaptive",))
    for code in CASES:
        loc = ROOT / code
        data = json.loads((loc / "meta.json").read_text())
        folder, q, f, m = source(code)
        ratio = read(SAVE.parent / f"augmented/{code}.json")["estimates"]["aug"]["used"]
        radius = background_gain(q, f, m, RADIUS, 8)["native_px"]
        truth = []
        for j in range(len(m)):
            with np.load(folder / f"frames/{j:03}.npz") as sample:
                truth.append(sample["subject"].astype("f") > 0.5)
        gt = list(fields(q, np.stack(truth)))
        ref = float(np.median(f))
        out = []
        for i, mask, z, adj in fields(q, m):
            img = read_input(folder, i)

            def run(m, z, f0, pair, *, img=img, radius=radius, ratio=ratio, i=i):
                batch, _ = evaluate(
                    net, img, m, z, f0, pair, RADIUS * 0.8, radius * 0.8, ratio, ["single"], i
                )
                return batch["single"]

            if fixed_gap:
                # Negative control: a plane at the same excessive separation
                # throughout the clip. Shift the origin without changing subject
                # signed defocus. Use the first-frame focus as the new origin.
                fixed = float(max(f))
                gap = float(np.median(f))
                normalized = np.clip(z - float(f[i]) + fixed, 0, 1)
                normalized[~mask] = fixed - gap
                constant = run(mask, normalized, fixed, adj)
                varying = z.copy()
                varying[~mask] = 0.0
                covarying = run(mask, varying, float(f[i]), adj)
                out.append(np.stack([constant, covarying]))
                continue
            # Factor 1: change only track and its derived neighbourhood evidence.
            withmask = run(gt[i][1], z, float(f[i]), gt[i][3])
            # Factor 2: hold the focus command, keep measured disparity untouched.
            held = run(mask, z, ref, adj)
            # Factor 3: correct only background in the supplied disparity field.
            # Use the *predicted* segmentation. The plane spacing is from the generator.
            corrected = z.copy()
            corrected[~mask] = float(f[i]) - data["scene"]["k"] / RADIUS
            if corrected.min() < 0:
                raise ValueError("Unreachable commanded background")
            plane = run(mask, corrected, float(f[i]), adj)
            out.append(np.stack([withmask, held, plane]))
        with (loc / ("gap.npy" if fixed_gap else "controls.npy")).open("xb") as fp:
            np.save(fp, np.stack(out))
        print(code, ref, data["scene"]["k"], flush=True)


@torch.inference_mode()
def test_controls(*, fixed_gap=False):
    model, transform = load_raft()
    for code in CASES:
        loc = ROOT / code
        y = np.load(loc / ("gap.npy" if fixed_gap else "controls.npy"), mmap_mode="r")
        x = np.load(loc / "raw.npy", mmap_mode="r")
        result = {}
        for k, name in enumerate(
            ["constant", "covarying"] if fixed_gap else ["true_mask", "held_focus", "true_gap"]
        ):
            flow, pair = pair_flow(np.stack([x[:, 1], y[:, k]], axis=1), model, transform)
            residual = pair[1] - pair[0]
            rm = residual.diff(dim=0).abs().mean((1, 2, 3)).cpu().numpy()
            fd = (flow[:, 1] - flow[:, 0]).abs().mean((1, 2, 3)).cpu().numpy()
            result[name] = {
                "fd": float(fd.mean()),
                "rm": float(rm.mean()),
                "psnr": float(-10 * residual.square().mean().log10()),
                "pair_fd": fd.tolist(),
                "pair_rm": rm.tolist(),
            }
            print(code, name, fd.mean(), rm.mean(), result[name]["psnr"], flush=True)
        dump(loc / ("gap.json" if fixed_gap else "interventions.json"), result)


def distribution(code):
    folder = ROOT / code
    x = np.load(folder / "raw.npy", mmap_mode="r")
    a = np.load(folder / "alpha.npy", mmap_mode="r")
    fields = np.load(folder / "raft.npy", mmap_mode="r")
    spec = json.loads((folder / "meta.json").read_text())
    v = spec["velocity_576"]
    core, dist = support(a, x, v)
    fd = np.abs(fields[:, [2, 3]] - fields[:, 1:2]).mean(2)
    diff = fd[:, 1] - fd[:, 0]
    peak = int(fd[:, 1].mean((1, 2)).argmax())
    delta = np.abs(x[1:, 3].astype("f") - x[:-1, 3]).max(-1)
    still = (dist > 8) & (delta == 0)
    maps = {
        "core": core,
        "known_static": dist > 0,
        "static8": dist > 8,
        "static16": dist > 16,
        "flat_static8": still,
        "close_static8": (dist > 8) & (delta <= 1),
        "other": (dist == 0) & ~core,
        "near_static": (dist > 0) & (dist <= 8),
    }
    # Eligibility is defined before examining error size. Within it, show
    # a high-FD window, not a random patch or the average of the frame.
    sizes = [32, 16, 8]
    box = None
    for size in sizes:
        admissible = cv2.erode(still[peak].astype("uint8"), np.ones((size, size), "uint8")) > 0
        score = cv2.blur(diff[peak], (size, size))
        m = size // 2
        score[~admissible] = -np.inf
        score[:m] = score[-m:] = score[:, :m] = score[:, -m:] = -np.inf
        if not np.isfinite(score.max()):
            continue
        y, u = map(int, np.unravel_index(score.argmax(), score.shape))
        box = (u - m, y - m, size)
        break
    l, t, w = box
    roi = np.s_[t : t + w, l : l + w]
    assert still[peak][roi].all()
    patch = {
        "x": l,
        "y": t,
        "size": w,
        "frame": peak + 1,
        "next": peak + 2,
        "expected": [0, 0],
        "values": {},
    }
    for j, n in enumerate(NAMES):
        shift = fields[peak, j, :, t : t + w, l : l + w].mean((1, 2))
        change = abs(x[peak + 1, j][roi].astype("f") - x[peak, j][roi])
        patch["values"][n] = {
            "flow": shift.tolist(),
            "rgb_mad": float(change.mean()),
            "rgb_max": float(change.max()),
        }
    zones = {}
    for key, mask in maps.items():
        rec = {
            "share": float(mask.mean()),
            "gap_share": float(diff[mask].sum(dtype="d") / diff.sum(dtype="d")),
            "peak_gap_share": float(diff[peak][mask[peak]].sum(dtype="d") / diff[peak].sum(dtype="d")),
        }
        for j, name in enumerate(["ATB", "single"]):
            part = fd[:, j][mask]
            rec[name] = {
                "fd_mass": float(part.sum(dtype="d") / diff.size),
                "inside": float(part.mean()),
                "fraction": float(part.sum(dtype="d") / fd[:, j].sum(dtype="d")),
            }
        if key in ["core", "static8"]:
            directed = v if key == "core" else [0, 0]
            target = np.asarray(directed, dtype="f")[None, :, None, None]
            for idx, method in enumerate(NAMES):
                fit = np.abs(fields[:, idx] - target).mean(1)
                dt = np.abs(x[1:, idx].astype("f") - x[:-1, idx])
                rec.setdefault(method, {})
                rec[method].update(
                    true_velocity_mae=float(fit[mask].mean()), rgb_mad=float(dt.mean(-1)[mask].mean())
                )
        zones[key] = rec
    ctr = spec["controls"]
    focus = np.array([c["focus"] for c in ctr])
    overlap = np.array([c["iou"] for c in ctr])
    drifts = np.diff([c["center"] for c in ctr], axis=0) - np.asarray(v)
    task = {
        "velocity": v,
        "peak_1based": peak + 1,
        "focus_range": [float(focus.min()), float(focus.max())],
        "max_focus_step_px": max(abs(c["delta_focus_px"]) for c in ctr),
        "iou_min": float(overlap.min()),
        "iou_rest_min": float(overlap[1:].min()),
        "first_center_drift": drifts[0].tolist(),
        "max_center_drift_rest": float(np.linalg.norm(drifts[1:], axis=1).max()),
    }
    return {"regions": zones, "patch": patch, "track": task}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    tasks = {
        "reconstruct": reconstruct,
        "reference": reference,
        "perturb": perturb,
        "interventions": interventions,
        "gap": lambda: interventions(fixed_gap=True),
        "score_gap": lambda: test_controls(fixed_gap=True),
        "controls": test_controls,
        "analysis": lambda: dump(ROOT / "distribution.json", {c: distribution(c) for c in CASES}),
    }
    p.add_argument("stage", choices=tasks)
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4 if args.stage in ("reference", "perturb", "controls") else 2)
    tasks[args.stage]()
