"""Cold RGB-to-encoded-file smoke measurement, not the given-input timing table.

Use subprocesses so the separate VDA environment is also visible to the
device-memory sampler. Never use the measured runtime to compare other hardware.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import cv2

from src.ff_video_io import dump

from .edge_profile import device_read, exclusive
from .motion_variants import PRIORS
from .overall_real import parser
from .stats import read


def process_tree(pid, parent):
    while pid > 1:
        if pid == parent:
            return True
        try:
            text = (Path("/proc") / str(pid) / "stat").read_text()
        except FileNotFoundError:
            return True
        pid = int(text.rsplit(")", 1)[1].split()[1])
    return False


def run(args):
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if not gpu.isdecimal():
        raise ValueError("Explicitly choose one physical GPU")
    results = {}
    for prior in PRIORS:
        path = args.out / ("rgb-" + prior)
        report = args.out / ("rgb-" + prior + ".json")
        if report.exists():
            results[prior] = read(report)
            if results[prior]["gpu"] != gpu:
                raise ValueError("Device changed")
            continue
        exclusive(gpu)
        cmd = [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "route3_ff_query.infer",
            str(args.source / "eval/goat/rgb"),
            str(path),
            "--prior",
            prior,
            "--subject",
            "multiple",
            "--reuse-flow",
            "--hold",
            "near",
            "--repair-edges",
            "--cover-weights",
            str(args.archive / "models/motion_gs/ema.pt"),
            "--step-weights",
            str(args.steps),
            "--scales",
            "1",
            "--no-refine",
            "--no-open-gaps",
            "--lens",
            "sharp",
        ]
        mem = []
        shared = False
        start = time.monotonic()
        with subprocess.Popen(cmd) as runner:
            while runner.poll() is None:
                mem.append(int(device_read(gpu, "gpu=memory.used")))
                shared |= any(
                    not process_tree(int(p), runner.pid)
                    for p in device_read(gpu, "compute-apps=pid").splitlines()
                    if p
                )
                try:
                    runner.wait(timeout=0.18)
                except subprocess.TimeoutExpired:
                    pass
            if runner.returncode or shared:
                raise ValueError((prior, runner.returncode, shared))
        total = time.monotonic() - start
        info = read(path / "run.json")
        if info["frames"] != 25 or info["scales"] != [1] or info["frame_wh"] != [1024, 576]:
            raise ValueError("Unexpected output")
        src = cv2.VideoCapture(str(path / "take-00.mp4"))
        for _ in range(25):
            ok, frame = src.read()
            assert ok and frame.shape == (576, 1024, 3)
        assert not src.read()[0]
        src.release()
        # Compare encoded-video inputs to the separate saved 1x arm with
        # the same calibrated focus. This is not the K=16 DAVIS comparison.
        reference = args.visibility / ("cli-dp" if prior == "dpL" else "cli-vda")
        diff = [
            cv2.absdiff(
                cv2.imread(str(path / f"take-00/{j:05}.png")),
                cv2.imread(str(reference / f"take-01/{j:05}.png")),
            )
            for j in range(25)
        ]
        output = dict(
            clip="goat",
            frames=25,
            prior=prior,
            gpu=gpu,
            total_s=total,
            program_s=info["elapsed"],
            setup_s=info["input_seconds"],
            fps=25 / total,
            source=info["original_hwc"],
            output=[1024, 576],
            sampled_gib=max(mem) / 1024,
            checks=len(mem),
            parent_allocated_gib=info["peak_allocated_gib"],
            max_delta=int(max(z.max() for z in diff)),
            mean_delta=float(sum(x.mean() for x in diff) / 25),
        )
        print(output, flush=True)
        dump(report, output)
        results[prior] = output
    dump(args.out / "cold.json", results)


if __name__ == "__main__":
    run(parser().parse_args())
