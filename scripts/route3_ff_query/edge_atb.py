"""Reference ATB worker for the real two-prior comparison.

No strength optimisation. Use RGB, the same per-prior disparity/focus files
as the GS run and the project's frozen W4/O2/D2 runner. No DAVIS labels.
"""
import argparse
import hashlib
import importlib.metadata
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_video_io import dump
from src.ff_video_models import configure_gpu

from .davis import EXAMPLES, N
from .edge_real import camera
from .motion_variants import PRIORS
from .stats import read


def verify(repo, tree, revision):
    """For an export without .git, verify the public source files against a pinned tree."""
    if tree is None:
        current = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True)
        if current.strip() != revision:
            raise ValueError("ATB revision mismatch")
        return
    obj = read(tree)
    if obj["sha"] != revision or obj.get("truncated"):
        raise ValueError("Unexpected ATB source tree")
    expected = {f["path"]: f["sha"] for f in obj["tree"] if f["path"].endswith(".py")
                and f["path"].startswith(("pipelines/", "models/", "utils/"))}
    actual = {x.relative_to(repo).as_posix() for p in ("pipelines", "models", "utils")
              for x in (repo / p).rglob("*.py")}
    if not actual or set(expected) != actual:
        raise ValueError("Unexpected ATB files")
    for name, oid in expected.items():
        data = (repo / name).read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != oid:
            raise ValueError(name)


def model(args, dry):
    from models.unet import UNetSpatioTemporalConditionModel
    from models.vae import AutoencoderKLTemporalDecoder
    from pipelines.any2bokeh_pipe import StableVideoDiffusionPipeline

    if dry:
        return None
    net = UNetSpatioTemporalConditionModel.from_pretrained(
        str(args.checkpoint), subfolder="unet", torch_dtype=torch.float16,
        low_cpu_mem_usage=False, local_files_only=True)
    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        str(args.checkpoint / "vae"), torch_dtype=torch.float16, local_files_only=True)
    pipe = StableVideoDiffusionPipeline.from_pretrained(
        str(args.svd), unet=net, vae=vae, torch_dtype=torch.float16, variant="fp16",
        low_cpu_mem_usage=False, local_files_only=True).to("cuda:0")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def same(metadata, configured):
    if any(metadata[k] != v for k, v in configured.items()):
        raise ValueError("Reference prediction used different controls")


def check_input(src, q, f, root):
    """Verify the actual author loader against the intended absolute defocus map."""
    import csv

    from torchvision.transforms.functional import resize
    from utils.dataset import BokehCocMPIDatasetWholeVid, collate_fn_val_coc_mpi_whole_video

    with tempfile.TemporaryDirectory(dir=root) as tmp:
        wd = Path(tmp)
        (wd / "rgb").mkdir()
        (wd / "depth").mkdir()
        for i, (img, d, z) in enumerate(zip(src, q, f, strict=True), 1):
            (wd / "rgb" / f"{i:05}.png").symlink_to(img.resolve())
            if not cv2.imwrite(str(wd / "depth" / f"{i:05}_zf_{z:.9f}_k_16.000000000.png"), d):
                raise OSError("Cannot write ATB depth")
        csvfile = wd / "input.csv"
        with csvfile.open("w") as stream:
            csv.writer(stream).writerows([["aif_folder", "disp_folder", "k"], [wd / "rgb", wd / "depth", "change"]])
        ds = BokehCocMPIDatasetWholeVid(str(csvfile), sample_size=(576, 1024), group_frames=4, overlap_frames=2)
        batch = collate_fn_val_coc_mpi_whole_video([ds[0]])
        ids = 2 * torch.arange(len(batch["k"]))[:, None] + torch.arange(4)[None]
        valid = ids < N
        if set(ids[valid].tolist()) != set(range(N)) or not torch.all(batch["k"][valid] == 16):
            raise ValueError("Incomplete reference coverage")
        raw = torch.stack([torch.from_numpy(d.copy()).float().sub(float(z) * 255.).abs().div(255.)
                           for d, z in zip(q, f, strict=True)])
        expect = resize(raw[:, None], [576, 1024], antialias=True).sub(.5).div(.5)
        torch.testing.assert_close(batch["coc"][valid], expect[ids[valid]].expand(-1, 3, -1, -1), rtol=0, atol=2e-6)


@torch.inference_mode()
def run(args):
    import route3_v2data_baseline_dev3_video as video

    revision = video.FROZEN["author_commit"]
    verify(args.repo, args.tree, revision)
    sys.path.insert(0, str(args.repo.resolve()))
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    if not args.check_inputs:
        configure_gpu(24)
    pipe = model(args, args.check_inputs)
    for prior in args.priors:
        for code in args.clips:
            m = read(args.out / prior / code / "ready.json")
            tag, _mask, q, focus = camera(args, code, prior)
            if tag != m["track"] or m["focus"] != focus.tolist():
                raise ValueError(code)
            files = [args.source / "eval" / code / "rgb" / f"{j:05}.jpg" for j in range(N)]
            for group in args.groups:
                curve = np.array(m["sweep"] if group == "rack" else m["focus"])
                folder = args.out / ("atb-rack" if group == "rack" else "atb") / prior / code
                cfg = dict(clip=code, revision=revision, frames=N, camera="rgb-" + prior, k=16,
                           track=tag, seed=0, w=4, overlap=2, decode=2, focus=curve.tolist())
                original = args.data / "davis/renders/autoATB" / code if group == "hold" and prior == "vda" else None
                if original:
                    same(read(original / "complete.json"), cfg)
                if args.check_inputs:
                    check_input(files, q, curve, args.out)
                    print("verified", code, prior, group, N, flush=True)
                    continue
                dest = folder / "complete.json"
                if dest.exists():
                    same(read(dest), cfg)
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                torch.manual_seed(0)
                with tempfile.TemporaryDirectory(dir=folder) as work:
                    frames, stats = video.run_clip(pipe, Path(work), files, q, curve, [16.] * N,
                                                   4, 2, range(1, N + 1))
                errors = []
                for j in range(N):
                    im = frames[j+1][:, :, ::-1]
                    if im.shape != (576, 1024, 3) or im.dtype != np.uint8:
                        raise ValueError(im.shape)
                    path = folder / f"{j:05}.png"
                    if path.exists():
                        np.testing.assert_array_equal(cv2.imread(str(path)), im)
                    elif not cv2.imwrite(str(path), im, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                        raise OSError(path)
                    if original:
                        errors.append(cv2.absdiff(im, cv2.imread(str(original / path.name))))
                if errors:
                    d = np.stack(errors)
                    stats["vs_archive"] = dict(max=int(d.max()), mean=float(d.mean()), over1=int((d > 1).sum()))
                dump(dest, dict(**cfg, **stats, gpu=torch.cuda.get_device_name(),
                                versions={k: importlib.metadata.version(k)
                                          for k in ("torch", "torchvision", "diffusers", "transformers")}))
                print("ATB", prior, code, group, stats["clip_render_s"], stats["peak_reserved_gib"],
                      stats.get("vs_archive"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("source", "repo", "svd", "checkpoint", "data", "guard", "out"):
        parser.add_argument("--" + param, type=Path, required=True)
    parser.add_argument("--tree", type=Path)
    parser.add_argument("--groups", nargs="+", choices=("rack", "hold"), default=["hold"])
    parser.add_argument("--priors", nargs="+", choices=PRIORS, default=["dpL"])
    parser.add_argument("--clips", nargs="+", choices=EXAMPLES, default=EXAMPLES)
    parser.add_argument("--check-inputs", action="store_true")
    run(parser.parse_args())
