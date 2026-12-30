"""Track A controlled optical evaluation of Dr.Bokeh (CVPR 2023) on the 30 sealed 3D scenes.

Uses the exact same frozen inputs as Ours, SHARP, and ATB:
  - f030 RGB (512x512)
  - Shared dpL calibrated disparity gauge g (subject=1, backing median=0)
  - Shared blind SAM 2.1 subject mask (passed as alpha_override so all methods share the exact mask)
  - Exact same fixed f/1.4 near & far focus commands and blur radius
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from route3_ff_optics.data import srgb
import src.baselines.drbokeh_cuda as _drb_cuda
from src.baselines.drbokeh import OfficialDrBokeh, map_geometry
from src.ff_disparity import RADIUS as CONTROL_STRENGTH
from src.ff_query_inference import RADIUS as UNIT_RADIUS
from src.ff_video_io import dump

from .sealed_eval_ours import load_gt_srgb, load_zones, score_image
from .sealed_prepare_inputs import CENTER, list_sealed_units


def _load_grid2d_from(drbokeh_repo: Path, repo_root: Path):
    import importlib.util, os, subprocess
    src_dir = drbokeh_repo / "app/cuda-src"
    major, minor = torch.cuda.get_device_capability(0)
    build = repo_root / "logs" / f"drbokeh-launch-grid2d-sm{major}{minor}"
    build.mkdir(parents=True, exist_ok=True)
    cpp = (src_dir / "scatter_cuda.cpp").read_text()
    cuda = (src_dir / "scatter_cuda_kernel.cu").read_text().replace("x.type()", "x.scalar_type()")
    old = """    const int threads = 512;
    const dim3 blocks((w + threads - 1) / threads, (h+threads-1)/threads, batch_size);"""
    new = """    const dim3 threads(16, 16);
    const dim3 blocks((w - ksize + 1 + threads.x - 1) / threads.x,
                      (h - ksize + 1 + threads.y - 1) / threads.y, batch_size);"""
    assert cuda.count(old) == 4
    cuda = cuda.replace(old, new, 1)
    setup = """from setuptools import setup
from torch.utils.cpp_extension import BuildExtension,CUDAExtension
setup(name='scatter_cuda_grid2d',ext_modules=[CUDAExtension('scatter_cuda_grid2d',
    ['scatter_cuda.cpp','scatter_cuda_kernel.cu'],extra_compile_args={'cxx':['-O3'],'nvcc':['-O3','-ccbin=/usr/bin/g++-12']})],
    cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)})
"""
    for name, text in [("scatter_cuda.cpp", cpp), ("scatter_cuda_kernel.cu", cuda), ("setup_grid2d.py", setup)]:
        p = build / name
        p.write_text(text)
    binaries = list(build.glob("scatter_cuda_grid2d*.so"))
    if not binaries:
        env = dict(os.environ, TORCH_CUDA_ARCH_LIST=f"{major}.{minor}", MAX_JOBS="4", CC="/usr/bin/gcc-12", CXX="/usr/bin/g++-12")
        subprocess.run([sys.executable, "setup_grid2d.py", "build_ext", "--inplace"], cwd=build, env=env, check=True)
        binaries = list(build.glob("scatter_cuda_grid2d*.so"))
    assert len(binaries) == 1
    spec = importlib.util.spec_from_file_location("scatter_cuda_grid2d", binaries[0])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sealed-root", type=Path, required=True)
    p.add_argument("--inputs-root", type=Path, required=True)
    p.add_argument("--optical-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--drbokeh-repo", type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=30)
    p.add_argument("--step", type=int, default=1)
    args = p.parse_args()

    repo_root = Path.cwd().resolve()
    sealed_root = args.sealed_root.resolve()
    inputs_root = args.inputs_root.resolve()
    optical_root = args.optical_root.resolve()
    out_root = args.out_root.resolve()
    drbokeh_repo = args.drbokeh_repo.resolve()

    protocol = json.loads((repo_root / "configs/drbokeh-track-a-frozen.json").read_text())
    protocol["cuda_launch"] = "grid2d_16x16"
    protocol["lens"] = 71

    _mod = _load_grid2d_from(drbokeh_repo, repo_root)
    _drb_cuda.load_grid2d = lambda: _mod
    sys.modules["scatter_cuda"] = _mod
    # Shared dpL disparity is always passed into DrBokeh.inference(); MiDaS/DPT is never called.
    import types
    import kornia
    if not hasattr(kornia, "SamplePadding"):
        kornia.SamplePadding = kornia.constants.SamplePadding
    _dp_stub = types.ModuleType("depth_predict")
    class _UnusedDepthInference:
        def inference(self, *a, **kw):
            raise RuntimeError("MiDaS should not be called when shared dpL disparity is supplied")
    _dp_stub.Depth_Inference = _UnusedDepthInference
    sys.modules["depth_predict"] = _dp_stub
    _sal_stub = types.ModuleType("salient")
    class _UnusedSalientInference:
        def inference(self, *a, **kw):
            raise RuntimeError("LDF should not be called when shared SAM2 mask is supplied")
    _sal_stub.Salient_Inference = _UnusedSalientInference
    sys.modules["salient"] = _sal_stub
    adapter = OfficialDrBokeh(drbokeh_repo, protocol, instrument=False)

    units = sorted([d for d in inputs_root.iterdir() if d.is_dir()])[args.start : args.stop : args.step]
    scores_dir = out_root / "scores"
    frames_dir = out_root / "frames"
    scores_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    for idx, unit in enumerate(units, 1):
        name = unit.name
        out_json = scores_dir / f"{name}.json"
        if out_json.is_file():
            print(f"[SKIP] {name}", flush=True)
            continue

        inp_dir = inputs_root / name
        opt_dir = optical_root / name
        meta = json.loads((inp_dir / "meta.json").read_text())
        rgb_u8 = np.load(inp_dir / "rgb_25.npy")[CENTER]
        rgb_f = rgb_u8.astype(np.float32) / 255.0
        mask = np.load(inp_dir / "masks_ctrl.npy")[CENTER].astype(np.float32)[..., None]
        with np.load(inp_dir / "profile_ctrl.npz") as pz:
            profile = pz["profile"][CENTER].astype(np.float32) / 255.0
            near_c = float(pz["near"][CENTER])

        # Exact same calibrated disparity gauge g as Ours / ATB (subject=1, backing median=0)
        g = 1.0 + (0.8 * CONTROL_STRENGTH / UNIT_RADIUS) * (profile - near_c)
        gt = load_gt_srgb(opt_dir)
        zones = load_zones(inp_dir)

        t_sc = time.monotonic()
        scores = {}
        frames = {}
        for shot in ("near", "far"):
            focus_g, rad_px = meta["command"][shot]
            dn, fn, kn, _ = map_geometry(g.astype(np.float64), float(focus_g), float(rad_px))
            params = dict(
                protocol["preprocessing"],
                focal=float(fn),
                lens_effect=float(kn),
                gamma=protocol["gamma"],
                offset=protocol["offset"],
            )
            with torch.no_grad():
                ret = adapter.model.inference(rgb_f, dn.astype(np.float32)[..., None], mask, params)
            pred_np = np.clip(ret["bokeh"], 0.0, 1.0).astype(np.float32)
            pred_t = torch.as_tensor(pred_np, device="cuda").permute(2, 0, 1)
            scores[shot] = score_image(pred_t, gt[shot], zones[shot])
            frames[f"{shot}-drbokeh"] = np.rint(pred_np * 255.0).astype(np.uint8)
        dt = time.monotonic() - t_sc

        np.savez_compressed(frames_dir / f"{name}.npz", **frames)
        dump(
            out_json,
            dict(
                scene_id=name,
                partition=meta["partition"],
                category=meta["category"],
                scores={"drbokeh": scores},
                seconds=round(dt, 2),
            ),
        )
        db = lambda pair: -10 * np.log10(max(pair[1], 1e-12) / max(pair[0], 1e-12))
        print(
            f"[{idx}/{len(units)}] {name} near={db(scores['near']['full']):.2f} "
            f"far={db(scores['far']['full']):.2f} far_rec={db(scores['far']['recoverable']):.2f} ({dt:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
