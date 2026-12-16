"""Check the four previously fixed 25-frame synthetic clips with common camera controls.

The legacy input already includes per-frame disparity and focus. Use the
frozen 3DGS rear prediction, learned layer spacing and the K96 renderer.
No access to reference colours, true alphas or per-layer geometry in inference.
"""

import argparse
import json
import time

import cv2
import numpy as np
import torch
from route3_ff_video import DEFAULT, ROOT, clip_ranges, letters

ARCHIVE = ROOT / "outputs/any2bokeh-mpib-public-proxy-200-20260928/clips"
OUT = ROOT / "outputs/route3-ff-ppt-metrics-2026-12-16"
SCENES = ("repro_004", "repro_006", "repro_003", "repro_000")


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False, ensure_ascii=False)


def clips():
    protocol = json.loads((ROOT / "03_实验记录/records/efficiency-3a-20260930.json").read_text())["protocol"]
    assert tuple(protocol["scenes"]) == SCENES and protocol["K"] == [4, 8, 16, 32]
    for name, k in zip(SCENES, protocol["K"]):
        yield name, k, ARCHIVE / name, OUT / name


def prepare():
    from depth_anything_3.api import DepthAnything3
    from route3_v2data_prior_da3 import run_mode

    net = DepthAnything3.from_pretrained(str(ROOT / "models/DA3NESTED-GIANT-LARGE-1.1")).eval().cuda()
    for name, k, src, dest in clips():
        inputs = dest / "inputs"
        inputs.mkdir(parents=True)
        info = json.loads((src / "pred_any2bokeh/input_check.json").read_text())
        assert (info["scene"], info["K"], info["frames"], info["resolution"]) == (name, k, 25, [1024, 576])
        imgs = []
        for i in range(25):
            small, roi = letters(cv2.imread(str(src / f"rgb/{i:05d}.png")))
            assert tuple(roi) == (0, 112, 512, 288)
            np.save(inputs / f"{i:06d}.npy", small)
            imgs.append(small)
        rows = []
        for start, end in clip_ranges(25, 11):
            data, record = run_mode(
                net, "estimated", list(range(end - start)), imgs[start:end], None, None, 392
            )
            np.savez(inputs / f"prior-{start:06d}.npz", **data)
            rows.append(dict(start=start, end=end, **record))
        write(dest / "prior.json", rows)
        print("prepared", name, flush=True)


def render(srgb=False):
    from route3_ff_pupil import encode, render_frame
    from route3_ff_video import estimate

    from src.aperture_renderer import linear_to_srgb
    from src.ff_detail import lift
    from src.ff_disparity import disparity_surfaces
    from src.ff_pupil import step_backing

    for name, k, src, dest in clips():
        start = time.monotonic()
        targets = dest / ("pred_srgb" if srgb else "pred_3dgs")
        targets.mkdir()
        files = sorted((src / "disparity").glob("*.png"))
        assert len(files) == 25
        audit = []
        for i, small, fields in estimate(dest, DEFAULT / "layers-v3/step-2400.pt", save=False):
            obs = cv2.imread(str(src / f"rgb/{i:05d}.png"))
            rgb, fields = lift(obs, small, fields, (0, 112, 512, 288), (1024, 576))
            assert files[i].stem.startswith(f"{i:05d}_zf_")
            focus = float(files[i].stem.split("_zf_")[1])
            q = cv2.imread(str(files[i]), cv2.IMREAD_UNCHANGED)
            assert q.dtype == np.uint8 and q.shape == rgb.shape[:2]
            q = q.astype("f") / 255
            lens = fields["K"][0, 0] * 0.025 / 1.4
            mask = np.zeros(q.shape, bool)
            fields, focal = disparity_surfaces(fields, q, focus, k, lens, mask, None)
            error = float(abs(lens * (1 / fields["z"] - 1 / focal) - k * (q - focus)).max())
            assert error < 1.0e-4
            if srgb:
                # Estimate geometry and rear radiance in linear light in both arms.
                # Change only the space of prefiltering, compositing and pupil averaging.
                visible, f, report = step_backing(rgb, fields, mask, focal, float(lens), resolve=True)
                f = dict(f, rear=linear_to_srgb(torch.as_tensor(f["rear"])).clamp(0, 1).numpy())
                v = linear_to_srgb(torch.as_tensor(visible)).clamp(0, 1).numpy()
                im, _ = render_frame(v, f, focal, mask, None, backing="none")
                pred = (im.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()
                if i == 12:
                    np.testing.assert_array_equal(pred, cv2.imread(str(dest / "probe-srgb.png"))[:, :, ::-1])
            else:
                im, report = render_frame(rgb, fields, focal, mask, None)
                pred = encode(im)
            if not cv2.imwrite(
                str(targets / f"{i:05d}.png"), pred[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2]
            ):
                raise OSError(name)
            if i == 0:
                if srgb:
                    z, _ = render_frame(
                        linear_to_srgb(torch.as_tensor(rgb)).numpy(),
                        fields,
                        focal,
                        mask,
                        None,
                        samples=1,
                        stop=float("inf"),
                    )
                    zero = (z.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()
                else:
                    z, _ = render_frame(rgb, fields, focal, mask, None, samples=1, stop=float("inf"))
                    zero = encode(z)
                report["closed_aperture_mae"] = float(abs(zero.astype("f") - obs[:, :, ::-1]).mean())
                assert report["closed_aperture_mae"] < 0.01
            audit.append(dict(index=i, focus=focus, max_radius_error_before_backing=error, **report))
            if i % 5 == 0:
                print(name, i + 1, round(time.monotonic() - start, 1), flush=True)
        assert len(audit) == 25
        write(
            dest / ("srgb.json" if srgb else "render.json"),
            {"K": k, "frames": audit, "samples": 96, "seconds": time.monotonic() - start},
        )


def davis():
    import imageio_ffmpeg
    from evaluate_davis_vepi import author_module, scores
    from route3_ff_atb_review import gs_folder

    base = ROOT / "outputs"
    prior = base / "davis-baselines-20260929/any2bokeh/evaluation/scores"
    archive = base / "route3-ff-atb-2026-12-16"
    config = json.loads((ROOT / "configs/davis-eval-v2.json").read_text())
    assert imageio_ffmpeg.__version__ == config["vepi"]["codec"]["imageio_ffmpeg"]
    evaluator = author_module(config)
    results = {}
    for code in ["swan", "goat", "libby", "dog"]:
        name = "blackswan" if code == "swan" else code
        old = json.loads((prior / f"{name}.json").read_text())
        assert old["frames"] == 25 and old["unmodified_author_entrance_equal"]
        results[name] = {"ATB_W8": old["VEPI_public_mp4"]}
        files = {
            "current": base / "route3-ff-pupil-2026-12-16" / code / "bokeh.mp4",
            "C": gs_folder(code) / "bokeh.mp4",
            "ATB_W4": None,
        }
        for j in range(25):
            reference = cv2.imread(str(ROOT / config["derived"] / "eval" / name / f"rgb/{j:05}.jpg"))
            small = cv2.resize(reference, (1280, 720), interpolation=cv2.INTER_AREA)
            original = cv2.imread(str(archive / code / f"input/{j + 1:05}.png"))
            np.testing.assert_array_equal(small, original)
        for method, path in files.items():
            dst = OUT / "davis" / name / method
            dst.mkdir(parents=True)
            if path is None:
                for j in range(25):
                    (dst / f"{j:05}.png").symlink_to((archive / code / f"atb/{j + 1:05}.png").resolve())
            else:
                cap = cv2.VideoCapture(str(path))
                try:
                    for j in range(25):
                        ok, x = cap.read()
                        if not ok:
                            raise OSError(path)
                        y = cv2.resize(x, (1024, 576), interpolation=cv2.INTER_AREA)
                        if not cv2.imwrite(str(dst / f"{j:05}.png"), y, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
                            raise OSError(dst)
                finally:
                    cap.release()
            row = scores(config, name, dst, dst / "clip.mp4", evaluator)
            write(dst / "diagnostics.json", row)
            results[name][method] = row["VEPI_public_mp4"]
        print(name, results[name], flush=True)
    results["mean"] = {k: float(np.mean([a[k] for a in results.values()])) for k in results["dog"]}
    write(OUT / "davis.json", results)
    print(results["mean"], flush=True)


def score(srgb=False):
    import subprocess
    import sys

    for method in ["pred_srgb"] if srgb else ["pred_any2bokeh", "pred_3dgs"]:
        args = [
            sys.executable,
            str(ROOT / "scripts/evaluate_renderer_pilot.py"),
            "--input",
            str(ARCHIVE),
            "--only",
            ",".join(SCENES),
            "--torchmetrics",
            "--per-frame",
            "--author-rm",
            "--reference-dir",
            "gt_mpib_public_srgb",
            "--reference-label",
            "MPIB_public",
            "--prediction-dir",
            method,
            "--report",
            str(OUT / (method + ".json")),
            "--scope",
            "Four prior efficiency clips, common 25-frame given inputs, descriptive only",
        ]
        if method != "pred_any2bokeh":
            args += ["--prediction-root", str(OUT)]
        subprocess.run(args, check=True)


def read(path):
    return json.loads(path.read_text())


def verify_davis():
    results = read(OUT / "davis.json")
    for name in ["blackswan", "dog", "goat", "libby"]:
        for arm in ["current", "ATB_W4", "C"]:
            data = read(OUT / "davis" / name / arm / "diagnostics.json")
            assert data["unmodified_author_entrance_equal"] and len(data["frame_mp4"]) == 25
            np.testing.assert_allclose(np.mean(data["frame_mp4"]), results[name][arm])
    for arm in results["mean"]:
        np.testing.assert_allclose(
            results["mean"][arm], np.mean([v[arm] for k, v in results.items() if k != "mean"])
        )
    return results


def zones(srgb=False):
    # Secondary diagnostic only. Fixed-width boundary of changes in the given PNG disparity.
    totals = {name: np.zeros((3, 4 if srgb else 3), "float64") for name in SCENES}
    for name, k, src, dest in clips():
        info = read(dest / "render.json")
        assert len(info["frames"]) == 25 and info["K"] == k and info["frames"][0]["closed_aperture_mae"] < 0.01
        for idx, disparity in enumerate(sorted((src / "disparity").glob("*.png"))):
            q = cv2.imread(str(disparity), cv2.IMREAD_GRAYSCALE)
            edge = cv2.morphologyEx(q, cv2.MORPH_GRADIENT, np.ones((5, 5), "uint8")) > 0
            sharp = k * abs(q.astype("f") / 255 - info["frames"][idx]["focus"]) <= 1.0
            f = f"{idx:05d}.png"
            ref = cv2.imread(str(src / "gt_mpib_public_srgb" / f)).astype("f") / 255.0

            def squared(file, ref=ref):
                return np.square(cv2.imread(str(file)).astype("f") / 255.0 - ref).sum(-1)

            atb = squared(src / "pred_any2bokeh" / f)
            ours = squared(dest / "pred_3dgs" / f)
            errors = [atb, ours]
            if srgb:
                errors.append(squared(dest / "pred_srgb" / f))
            for z, valid in enumerate([edge, ~edge & sharp, ~edge & ~sharp]):
                totals[name][z] += np.array([valid.sum()] + [e[valid].sum(dtype="float64") for e in errors])
        assert totals[name][:, 0].sum() == 1024 * 576 * 25
    values = sum(totals.values())
    write(
        OUT / ("regions-colour.json" if srgb else "regions.json"),
        {name: row.tolist() for name, row in totals.items()},
    )
    if srgb:
        original = read(OUT / "regions.json")
        for name, row in totals.items():
            np.testing.assert_allclose(original[name], row[:, :3])
        return {
            "sse_recovery": float((values[:, 2] - values[:, 3]).sum() / (values[:, 2] - values[:, 1]).sum()),
            "areas": {
                k: float(10 * np.log10(3 * n / e3))
                for k, (n, _, _, e3) in zip(["edge", "inside", "defocus"], values)
            },
        }
    return {
        k: {
            "pixel_fraction": n / values[:, 0].sum(),
            "atb_psnr": 10 * np.log10(3 * n / e1),
            "ours_psnr": 10 * np.log10(3 * n / e2),
            "added_sse_fraction": (e2 - e1) / (values[:, 2] - values[:, 1]).sum(),
        }
        for k, (n, e1, e2) in zip(["edge", "inside", "defocus"], values)
    }


def report(srgb=False):
    records = ROOT / "03_实验记录/records"
    historical = read(records / "any2bokeh-mpib-public-proxy-200-20260928.json")
    previous = {r["scene"]: r for r in historical["rows"]}
    keys = ["PSNR_TorchMetrics", "SSIM_TorchMetrics", "LPIPS", "FD", "RM"]
    summary = {}
    for method in ["pred_any2bokeh", "pred_3dgs"] + (["pred_srgb"] if srgb else []):
        rows = read(OUT / (method + ".json"))["rows"]
        assert len(rows) == 4 and {row["scene"] for row in rows} == set(SCENES)
        by_clip = {}
        for row in rows:
            name = row["scene"]
            assert len(row["per_frame"]["PSNR"]) == 25 and len(row["per_frame"]["flow_transitions"]) == 24
            if method == "pred_any2bokeh":
                for k in ["PSNR_clip_mse", "LPIPS", "FD", "RM"]:
                    np.testing.assert_allclose(row[k], previous[name][k], atol=1.0e-5)
            by_clip[name] = {k: row[k] for k in keys}
        summary[method] = {
            "clips": by_clip,
            "mean": {k: np.mean([v[k] for v in by_clip.values()]) for k in keys},
        }
    record = {
        "base": "d36c74c",
        "date": "2026-12-16",
        "device": "RTX 5090 32 GiB, GPU0",
        "source": "Previous 3A four fixed videos (first of each strength, repro_004,006,003,000). 25 frames x 1024x576 per clip. Non-held-out MPIB-public sRGB synthetic proxy. No independent test scenes or retraining.",
        "input": "Same PNG8 RGB, disparity, focal disparity and strength K=4,8,16,32. Use radius K*abs(q-zf) with q in [0,1]. No GT alpha, SAM, learned coverage or VDA front prediction. Rear from DA3 estimated 392, window 11, A and v3 step 2400. K96 front/rear filtering and non-subject step correction in linear light. Legacy ATB W8/D8 PNG outputs reused.",
        "metric": "Per-clip TorchMetrics PSNR/SSIM. LPIPS SqueezeNet 0.1 on PNG. FD via RAFT-Large C_T_SKHT_V2. RM over all 24 adjacent pairs. Equal video weight. No FVD for 4 clips. Region check uses sums across all clips. Boundary is the 5x5 spatial range of supplied quantized disparity > 0, rest split by radius <=1px.",
        "synthetic": summary,
        "diagnostic": read(records / (OUT.name + ".json"))["diagnostic"] if srgb else zones(),
        "vepi": verify_davis(),
        "davis": "First 25 frames, legacy MP4 scoring (libx264 q8, 20 fps). References checked against input. W8 historical scores vs four recent W4 ATB and C and current VDA demos. GS uses decoded 720p MP4 and downsample. Different tracking and input controls, no universal rank.",
        "artifacts": {
            "root": str(OUT.relative_to(ROOT)),
            "summary": "汇总.md",
            "cases": ["pred_any2bokeh.json", "pred_3dgs.json", "davis.json", "regions.json"],
        },
    }
    if srgb:
        for _, _, _, dest in clips():
            a, b = [read(dest / f)["frames"] for f in ["render.json", "srgb.json"]]
            assert len(a) == len(b) == 25 and a == b
        record["post_hoc"] = (
            "After viewing the primary results, test sRGB averaging on frame 13 per clip, then on all 100 frames. Freeze disparity, layer decisions, prior and K96. Convert both layers to sRGB before prefiltering/compositing and remove final transfer. Does not change the linear default or validate sRGB as a lens model."
        )
        probes = read(OUT / "colour.json")
        assert all(v["baseline_replay_mae"] == 0 for v in probes.values())
        record["srgb_diagnostic"] = zones(True)
        record["artifacts"]["cases"] += ["pred_srgb.json", "regions-colour.json", "colour.json"]
    write(records / (OUT.name + ("-colour" if srgb else "") + ".json"), record)
    print({m: v["mean"] for m, v in summary.items()}, record.get("srgb_diagnostic", record["diagnostic"]))


def colour_probe():
    """Post-hoc colour-space diagnostic on the middle frame only, with the same geometry."""
    from route3_ff_pupil import encode, render_frame
    from route3_ff_video import estimate

    from src.aperture_renderer import linear_to_srgb
    from src.ff_detail import lift
    from src.ff_disparity import disparity_surfaces
    from src.ff_pupil import step_backing

    def display(c):
        return linear_to_srgb(torch.as_tensor(c)).clamp(0, 1).numpy()

    def psnr(a, ref):
        return float(-10 * np.log10(((a.astype("float64") - ref) ** 2).mean() / 255**2))

    rows = {}
    for name, k, src, dest in clips():
        index = 12
        fname = f"{index:05d}.png"
        _, small, fields = next(
            t for t in estimate(dest, DEFAULT / "layers-v3/step-2400.pt", save=False) if t[0] == index
        )
        image = cv2.imread(str(src / "rgb" / fname))
        rgb, fields = lift(image, small, fields, (0, 112, 512, 288), (1024, 576))
        path = sorted((src / "disparity").glob("*.png"))[index]
        q = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype("f") / 255.0
        m = np.zeros_like(q, dtype=bool)
        lens = float(fields["K"][0, 0]) * 0.025 / 1.4
        f = float(path.stem.split("_zf_")[1])
        fields, focus = disparity_surfaces(fields, q, f, k, lens, m, None)
        visible, fields, _ = step_backing(rgb, fields, m, focus, lens, resolve=True)
        # Re-render both branches from the exact same resolved fields.
        before, _ = render_frame(visible, fields, focus, m, None, backing="none")
        original = encode(before)
        saved = cv2.imread(str(dest / "pred_3dgs" / fname))[:, :, ::-1]
        delta = abs(original.astype("f") - saved)
        if delta.mean() > 0.001:
            raise RuntimeError("Nonmatching baseline replay")
        changed = dict(fields, rear=display(fields["rear"]))
        after, _ = render_frame(display(visible), changed, focus, m, None, backing="none")
        diagnostic = (after.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()
        paired = dest / "probe-srgb.png"
        if paired.exists() or not cv2.imwrite(str(paired), diagnostic[:, :, ::-1]):
            raise OSError(paired)
        reference = cv2.imread(str(src / "gt_mpib_public_srgb" / fname))[:, :, ::-1]
        atb = cv2.imread(str(src / "pred_any2bokeh" / fname))[:, :, ::-1]
        rows[name] = {
            "baseline_replay_mae": float(delta.mean()),
            "linear": psnr(original, reference),
            "srgb": psnr(diagnostic, reference),
            "atb": psnr(atb, reference),
        }
        print(name, rows[name], flush=True)
    write(OUT / "colour.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=["prepare", "render", "davis", "score", "report", "colour", "srgb", "score-srgb", "finalize"],
    )
    opt = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        if opt.mode == "prepare":
            prepare()
        elif opt.mode == "davis":
            davis()
        elif opt.mode == "score":
            score()
        elif opt.mode == "srgb":
            render(True)
        elif opt.mode == "score-srgb":
            score(True)
        elif opt.mode == "colour":
            colour_probe()
        elif opt.mode == "finalize":
            report(True)
        elif opt.mode == "report":
            report()
        else:
            render()
