"""Legacy image and motion measures on the current eleven-frame clips.

Run in the archived metrics environment, after edge_validate --export-metrics.
FVD is a small-sample, within-development diagnostic. Keep length 11 rather
than repeating frames to mimic the old 25-frame benchmark.
"""

import argparse
import copy
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

from route3_ff_motion.camera_report import CODES
from route3_ff_motion.metrics import models, quality

HOME = ROOT / "outputs/route3-ff-full-review-2026-12-17"
ARMS = ("single", "steps", "plate", "both", "ATB")
CDFVD = "a1e037ab7cb087debd2221d14ae4a001ec054201"


def array(base, code, group="quality"):
    batch = np.load(base / group / f"{code}.npy", mmap_mode="r")
    assert batch.shape == (11, 6 if group == "quality" else 3, 576, 1024, 3) and batch.dtype == np.uint8
    return batch


@torch.inference_mode()
def scores(base, group, methods):
    out = HOME / ("measured" if group == "quality" else "earlier-scores")
    out.mkdir(exist_ok=True)
    nets = models()
    start = time.monotonic()
    for code in CODES:
        dest = out / f"{code}.json"
        if dest.exists():
            continue
        batch = array(base, code, group)
        audit = json.loads((HOME / group / f"{code}.json").read_text())
        old = json.loads((ROOT / f"outputs/route3-ff-input-aperture-2026-12-17/single/{code}.json").read_text())
        result = {}
        for j, arm in enumerate(methods, 1):
            # Use one prediction and its own reference per call, as in
            # input_aperture_fast. This fixes the batch size for RAFT.
            pair = np.ascontiguousarray(batch[:, [0, j]])
            line = quality(pair, nets, [arm])[arm]
            target = audit["metrics"]["full"][arm]
            np.testing.assert_allclose([line["PSNR"], line["RM"] * 255], target, atol=1e-4, rtol=0)
            result[arm] = line
        archived = old["quality"]
        if group != "quality":
            archived = json.loads(
                (ROOT / f"outputs/route3-ff-camera-2026-12-17/refitsyn/{code}.json").read_text()
            )["mean"]["S32"]
        delta = {key: abs(value - archived[key]) for key, value in result[methods[0]].items()}
        put(dest, dict(values=result, max_abs_vs_archive=delta))
        print(
            code,
            round(time.monotonic() - start, 1),
            delta,
            round(torch.cuda.max_memory_reserved() / 2**30, 2),
            flush=True,
        )


def low_rank(x, y):
    """Direct sample-space check for the population covariance convention."""
    x, y = x.astype("d"), y.astype("d")
    a = x - x.mean(0)
    b = y - y.mean(0)
    overlap = np.linalg.svd(a @ b.T, compute_uv=False).sum()
    score = np.square(x.mean(0) - y.mean(0)).sum() + (
        np.square(a).sum() + np.square(b).sum() - 2 * overlap
    ) / len(x)
    return float(score)


def extract_features(base, checkpoint, group, methods):
    import cdfvd.fvd as fvd
    from cdfvd.utils.data_utils import preprocess
    from torch.utils.data import DataLoader

    class Bank:
        def __init__(self, arm):
            self.arm = arm

        def __len__(self):
            return len(CODES)

        def __getitem__(self, index):
            video = array(base, CODES[index], group)[:, self.arm].copy()
            return preprocess(
                torch.from_numpy(video), resolution=256, sequence_length=11, sample_every_n_frames=1
            )

    evaluator = fvd.cdfvd(
        "videomae",
        ckpt_path=str(checkpoint),
        n_real="full",
        n_fake="full",
        seed=42,
        compute_feats=True,
        half_precision=False,
        device="cuda",
    )
    empty = copy.deepcopy(evaluator.fake_stats)
    bank = {}
    values = {}
    for index, key in enumerate(("ref", *methods)):
        data = DataLoader(Bank(index), batch_size=16, shuffle=False, num_workers=0)
        if index == 0:
            stats = evaluator.compute_real_stats(data)
        else:
            evaluator.fake_stats = copy.deepcopy(empty)
            stats = evaluator.compute_fake_stats(data)
        bank[key] = stats.get_all()
        assert bank[key].shape == (len(CODES), 1408) and np.isfinite(bank[key]).all()
        if index > 0:
            score = float(evaluator.compute_fvd_from_stats())
            check = low_rank(bank["ref"], bank[key])
            values[key] = dict(public=score, rank_check=check)
            print(key, score, check, flush=True)
    archive = HOME / "features-11.npz"
    if group != "quality":
        with np.load(archive) as baseline:
            np.testing.assert_array_equal(bank["ref"], baseline["ref"])
            bank["single"] = baseline["single"]
        archive = HOME / "features-11-earlier.npz"
    with archive.open("xb") as stream:
        np.savez_compressed(stream, **bank, ids=CODES)
    return bank, values


def fvd_diagnostic(base, group, methods):
    start = time.monotonic()
    repo = ROOT.parent / "content-debiased-fvd"
    checkpoint = ROOT / "models/metrics/VideoMAE2/mae-g/vit_g_hybrid_pt_1200e_ssv2_ft.pth"
    assert checkpoint.stat().st_size == 2023804201
    assert subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() == CDFVD
    sys.path.insert(0, str(repo))
    with (ROOT / "logs/fvd-gpu0.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        bank, values = extract_features(base, checkpoint, group, methods)
    for k in methods:
        effects = []
        for j in range(len(CODES)):
            selected = np.arange(len(CODES)) != j
            pair = bank["ref"][selected]
            effects.append(low_rank(pair, bank[k][selected]) - low_rank(pair, bank["single"][selected]))
        values[k]["leave_one_out_delta_range"] = [min(effects), max(effects)]
        assert np.isfinite(values[k]["public"])
    put(
        HOME / ("fvd-11.json" if group == "quality" else "fvd-11-earlier.json"),
        dict(
            n=len(CODES),
            frames=11,
            complete_tubelets=5,
            author=CDFVD,
            values=values,
            seconds=time.monotonic() - start,
            peak_GiB=torch.cuda.max_memory_reserved() / 2**30,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("temp", type=Path)
    p.add_argument("action", choices=["scores", "fvd"])
    p.add_argument("--earlier", action="store_true")
    args = p.parse_args()
    group = "earlier" if args.earlier else "quality"
    methods = ("original", "first") if args.earlier else ARMS
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    if args.action == "scores":
        scores(args.temp, group, methods)
    else:
        fvd_diagnostic(args.temp, group, methods)
