"""Evaluate a learned near occluder without using reference geometry to select changed pixels."""

import argparse
import json
import subprocess
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

from route3_ff_motion.camera_report import CODES
from route3_ff_motion.local_eval import evaluate_real, receive
from route3_ff_motion.movie_inputs import N
from route3_ff_motion.stability import HOME, PREVIOUS, encoded, read

BASE = HOME / "near"


def arms(mode):
    if mode.startswith("cross"):
        return ("S32", "visible", "cross_gs", "cross_pull")
    if mode.startswith("support"):
        return ("S32", "near_gs", "subject", "aperture", "central", "visible", "focused")
    if mode.startswith("back"):
        return ("S32", "near_gs", "subject", "extension", "aperture", "two_plates")
    return ("S32", "near_pull", "near_gs")


def inference(clip, net, gs, stats, mode):
    from route3_ff_controlled import RADIUS

    from route3_ff_motion.near_probe import CODES as BLOCKED
    from route3_ff_motion.near_probe import H, W, common, display, metrics
    from src.ff_near import render_ablation

    if mode.endswith("depth"):
        assert clip.code in BLOCKED
        row = read(clip.root / "scene.json")
        bins = np.rint(255 * (0.56 + np.array([-row["k"], 0, row["ro"]]) / RADIUS)).astype("uint8")
    for j in range(clip.n):
        x, m, q, fd, adj = clip.frame(j)
        if mode.endswith("depth"):
            with np.load(clip.root / f"frames/{j:03}.npz") as f:
                q = common(bins[f["ids"]].astype("f") / 255)
                fd = 0.56
        y = gs(
            x,
            None,
            None,
            m,
            q,
            fd,
            strength=clip.strength,
            adjacent=adj,
            samples=32,
            scheme="split",
            keep_float=True,
        )["adaptive"]
        obs = common(x) if clip.synthetic else x
        signed = (q - fd) * clip.strength
        variants, state, weight = render_ablation(net, obs, m, signed, y, gs.fast, plates=mode.split("_")[0])
        views = {k: encoded(v) for k, v in variants.items()}
        assert tuple(views) == arms(mode) and all(torch.isfinite(v).all() for v in variants.values())
        hit = views["cross_gs" if mode.startswith("cross") else "near_gs"].astype("f") - views["S32"]
        diags = {
            "near_occupancy": float(state.opacity.mean()),
            "active_pull": float((weight[0] > 0.1).float().mean()),
            "active_gs": float((weight[1] > 0.1).float().mean()),
            "mae": float(abs(hit).mean()),
        }
        # All outputs are final before seeing the diagnostic labels.
        if clip.code in BLOCKED:
            with np.load(clip.root / f"frames/{j:03}.npz") as f:
                sel = common((f["ids"] == 2).astype("f"))
                truth = common(f["ref"])
            known = read(clip.root / "scene.json")
            left = round(known["pole_x"]) - 72
            masks = {"full": np.ones((H, W), bool)}
            with np.load(HOME / f"pole/{clip.code}-{j:02}.npz") as z:
                for k in z.files:
                    masks[k] = np.pad(z[k], ((0, 0), (left, W - 144 - left)))
            diags["sse"] = metrics(truth, views, masks)
            occ = sel > 0.5
            a = state.opacity[0, 0].cpu().numpy()
            r = state.radius[0, 0].cpu().numpy()
            target = known["ro"] * 0.8
            diags["diagnostic"] = [
                float(occ.mean()),
                float((occ & (a > 0.5)).sum() / max(1, (occ | (a > 0.5)).sum())),
                float(abs(signed[occ] - target).mean()),
                float(abs(r[occ] - target).mean()),
                float(np.median(signed[occ])),
                float(np.median(r[occ])),
                float(
                    (weight[1][0, 0].cpu().numpy() * common(masks["near_edge"].astype("f"))).sum()
                    / common(masks["near_edge"].astype("f")).sum()
                ),
            ]
            if j == 5:
                display(clip.code, {"truth": truth, **views}, mode + "-near")
        stats.append(diags)
        yield j, x[:, :, ::-1], views


@torch.inference_mode()
def run(codes, mode):
    from route3_ff_motion.camera import NETS, Clip
    from route3_ff_motion.near_probe import CODES as BLOCKED
    from route3_ff_motion.near_probe import common, psnr
    from route3_ff_motion.render import Render, restore
    from src.ff_near import NearLayer

    synthetic = all(c in CODES for c in codes)
    real = {p.stem for p in (PREVIOUS / "show").glob("*.json") if not p.stem.endswith("-detail")} - {
        "head",
        "methods",
        "horse",
    }
    if not synthetic and not all(c in real for c in codes):
        raise ValueError("Only the archived development set")
    out = BASE / mode
    out.mkdir(exist_ok=True)
    gs = Render(
        HOME / "raster",
        {**NETS, "weights": PREVIOUS / "matched/net.pt"},
        ("adaptive",),
        device_controls=True,
        prune=True,
    )
    net = restore(NearLayer(), BASE / "net.pt")
    todo = [c for c in codes if not (out / (c + ".json")).exists()]
    start = time.monotonic()
    proc = None
    if synthetic and todo:
        proc = subprocess.Popen(
            [
                str(ROOT.parent / "envs/conda-magicbokeh/bin/python"),
                "-u",
                "-m",
                "route3_ff_motion.near_eval",
                "--receive",
                "--mode",
                mode,
            ],
            stdin=subprocess.PIPE,
        )
    try:
        for code in todo:
            clip = Clip(code)
            stats = []
            stream = inference(clip, net, gs, stats, mode)
            if synthetic:
                data = np.empty((N, 1 + len(arms(mode)), 576, 1024, 3), np.uint8)
                for i, _, views in stream:
                    with np.load(clip.root / f"frames/{i:03}.npz") as z:
                        data[i, 0] = common(z["ref"])
                    for k, key in enumerate(arms(mode)):
                        data[i, k + 1] = views[key]
                assert len(stats) == N
                if code in BLOCKED:
                    rows = {k: np.sum([v["sse"][k] for v in stats], 0) for k in stats[0]["sse"]}
                    observed = read(HOME / f"pole/{code}-observed.json")["psnr"]
                    score = psnr(rows, arms(mode))
                    ref = "given_depth" if mode.endswith("depth") else "S32"
                    for k in rows:
                        if score[k]["S32"] is not None:
                            assert abs(score[k]["S32"] - observed[k][ref]) < 1e-4
                    print(code, mode, round(time.monotonic() - start, 2), score["near_edge"], flush=True)
                proc.stdin.write((json.dumps(code) + "\n").encode())
                proc.stdin.write(memoryview(data).cast("B"))
                proc.stdin.flush()
            else:
                v = evaluate_real(clip, stream, out)
                old = read(PREVIOUS / f"show/{code}.json")["metrics"]["S32"]
                assert abs(old["temporal"] - v["S32"]["temporal"]) < 1.0e-6
                print(
                    code,
                    round(time.monotonic() - start, 2),
                    [round(v[k]["temporal"], 5) for k in arms(mode)],
                    flush=True,
                )
            aux = out / (code + "-support.json")
            if not aux.exists():
                put(aux, stats)
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Scoring failed")
    for code in codes:
        if synthetic and not mode.endswith("depth"):
            old = read(PREVIOUS / f"refitsyn/{code}.json")["mean"]["S32"]
            now = read(out / (code + ".json"))["mean"]["S32"]
            assert abs(old["PSNR"] - now["PSNR"]) < 1e-5
    print("seconds", round(time.monotonic() - start, 2), "fallbacks", gs.fast.fallbacks, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        choices=["primary", "depth", "back", "back_depth", "support", "support_depth", "cross", "cross_depth"],
        default="primary",
    )
    p.add_argument("--receive", action="store_true")
    p.add_argument("codes", nargs="*")
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.receive:
        receive(BASE / args.mode, arms(args.mode))
    else:
        from route3_ff_motion.near_probe import CODES as BLOCKED

        run(args.codes or BLOCKED, args.mode)
