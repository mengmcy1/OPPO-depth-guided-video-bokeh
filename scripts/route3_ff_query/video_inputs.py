"""Observed video colour and layer-aware displacement transfer for continuous focus pulls."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from src.ff_query_observations import view

from .inputs import DEST, raw_flow, save


def source_indices(j, n):
    if not (0 <= j < n and n >= 5):
        raise ValueError((j, n))
    lo, hi = max(0, j - 12), min(n - 1, j + 12)
    chosen = []
    for intended in (lo, hi, max(lo, j - 4), min(hi, j + 4)):
        available = [k for k in range(lo, hi + 1) if k != j and k not in chosen]
        chosen.append(min(available, key=lambda k: abs(k - intended)))
    assert j not in chosen and len(set(chosen)) == 4
    return chosen


def bidirectional_pairs(rgb, raft, transform):
    """Compute each unordered pair once and keep a reciprocal field only until needed.

    Each flow has leading axis [target to source, source to target]. The
    second visit takes exactly the same pair with that axis reversed.
    Retained CPU copies can span at most twelve video steps. Contiguous
    copies avoid pinning the storage of unrelated fields in the same batch.
    """
    plan = [source_indices(j, len(rgb)) for j in range(len(rgb))]
    pending = {}
    for j, ids in enumerate(plan):
        fresh = [k for k in ids if (j, k) not in pending]
        bank = {}
        if fresh:
            fields = raw_flow(raft, transform, rgb[j], rgb[fresh], pairs=1).cpu().numpy()
            for k, value in zip(fresh, fields, strict=True):
                bank[k] = value
                if k > j and j in plan[k]:
                    pending[k, j] = value[::-1].copy()
        values = [bank[k] if k in bank else pending.pop((j, k)) for k in ids]
        yield j, ids, values
    if pending:
        raise RuntimeError("Unconsumed reverse flow")


def batch_pairs(rgb, raft, transform):
    for j in range(len(rgb)):
        ids = source_indices(j, len(rgb))
        fields = raw_flow(raft, transform, rgb[j], rgb[ids], pairs=1).cpu().numpy()
        yield j, ids, fields


def stream_banks(rgb, q, mask, raft, transform, *, reuse=False, compact=False):
    """Overlap RAFT, CPU correspondence checks and rendering in temporal order.

    q is a floating point relative disparity and all arrays share the output grid.
    Only three sets of flows and observation banks may be in flight at a time.
    """
    if q.shape != mask.shape or q.shape != rgb.shape[:3] or q.dtype != np.float32:
        raise ValueError("Incompatible video observations")

    def pack(j, ids, flow):
        samples = [
            view(rgb[j], q[j], mask[j], rgb[k], q[k], uv, donor_mask=mask[k])[:, :, 1:]
            for k, uv in zip(ids, flow, strict=True)
        ]
        return np.stack(samples)

    def one(j, k, f):
        return view(rgb[j], q[j], mask[j], rgb[k], q[k], f, donor_mask=mask[k], backing_only=True)

    def emit(task):
        result = np.stack([v.result() for v in task]) if compact else task.result()
        return torch.as_tensor(result, device="cuda").permute(0, 3, 4, 1, 2).flatten(0, 1)[None]

    waiting = []
    with ThreadPoolExecutor(4 if compact else 3) as pool:
        batches = bidirectional_pairs if reuse or compact else batch_pairs
        for j, ids, flow in batches(rgb, raft, transform):
            tasks = (
                [pool.submit(one, j, k, f) for k, f in zip(ids, flow, strict=True)]
                if compact
                else pool.submit(pack, j, ids, flow)
            )
            waiting.append((j, tasks))
            if len(waiting) >= 3:
                index, task = waiting.pop(0)
                yield index, emit(task)
        for index, task in waiting:
            yield index, emit(task)


def states(code):
    from route3_ff_motion.rack_atb import source
    from route3_ff_optics.motion import read_rgb

    if code.startswith("take-"):
        root = DEST / "more" / code
        depth = np.load(root / "vda.npy", mmap_mode="r")
        track = np.load(root / "track.npy", mmap_mode="r")
    else:
        root = source(code)
        with np.load(root / "input/controls.npz") as z, np.load(root / "track.npz") as m:
            depth = z["q"]
            track = m["masks"]
    q = np.stack([cv2.resize(a, (1024, 576), interpolation=cv2.INTER_AREA) for a in depth])
    mask = np.stack(
        [
            cv2.resize(a.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
            for a in track
        ]
    )
    rgb = np.stack(
        [cv2.resize(read_rgb(root, i), (1024, 576), interpolation=cv2.INTER_AREA) for i in range(len(q))]
    )
    return rgb, q, mask


def assemble(rgb, q, mask, j, ids, motion, folder):
    banks = []
    for k, f in zip(ids, motion, strict=True):
        obs = view(
            rgb[j], q[j].astype("f") / 255, mask[j], rgb[k], q[k].astype("f") / 255, f, donor_mask=mask[k]
        )
        banks.append(obs[:, :, 1:, :].copy())
    if folder.name.startswith("take-"):
        import zlib

        folder.mkdir(exist_ok=True, parents=True)
        path = folder / f"{j:03}.z"
        # Keep values losslessly; high redundancy is spatial and per channel.
        compact = np.stack(banks).transpose(0, 3, 4, 1, 2).copy()
        payload = zlib.compress(memoryview(compact), 1)
        with path.with_suffix(".tmp").open("xb") as fp:
            fp.write(payload)
        path.with_suffix(".tmp").replace(path)
    else:
        save(folder / f"{j:03}.npy", np.stack(banks))


@torch.inference_mode()
def run(codes):
    from route3_ff_optics.data import dump
    from route3_ff_optics.flow_cases import load_raft

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    net, transform = load_raft()
    t0 = time.monotonic()
    for i, code in enumerate(codes):
        folder = DEST / "video-source" / code
        if (folder / "config.json").exists():
            continue
        rgb, q, m = states(code)
        ids = [source_indices(j, len(q)) for j in range(len(q))]
        with ThreadPoolExecutor(5) as pool:
            work = []
            for j, src in enumerate(ids):
                if (folder / f"{j:03}.npy").is_file() or (folder / f"{j:03}.z").is_file():
                    continue
                f = (
                    raw_flow(net, transform, rgb[j], rgb[src], pairs=1 if code.startswith("take-") else 2)
                    .cpu()
                    .numpy()
                )
                work.append(pool.submit(assemble, rgb, q, m, j, src, f, folder))
                if len(work) >= 6:
                    work.pop(0).result()
            for task in work:
                task.result()
        dump(
            folder / "config.json",
            {
                "name": code,
                "sources": ids,
                "shape": list(rgb.shape),
                "gpu_peak_gib": torch.cuda.max_memory_reserved() / 2**30,
            },
        )
        print(i + 1, code, len(ids), time.monotonic() - t0, flush=True)


if __name__ == "__main__":
    from route3_ff_motion.camera_report import CODES
    from route3_ff_motion.rack_atb import REAL

    p = argparse.ArgumentParser()
    p.add_argument("--codes", nargs="+", default=CODES + REAL)
    codes = p.parse_args().codes
    if codes == ["more"]:
        from .more_inputs import codes as all_extra

        codes = all_extra()
    run(codes)
