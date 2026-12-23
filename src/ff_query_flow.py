"""Bidirectional RAFT correspondences and streaming cross-frame Query observations."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .ff_query_observations import view


@torch.inference_mode()
def raw_flow(net, trans, x, neighbors, pairs=2):
    """Full-resolution forward and backward flow, divided into small batches."""
    if x.shape[-1] != 3 or x.dtype != np.uint8:
        raise ValueError("RGB 8-bit input expected")
    h, w = x.shape[:2]
    if h % 8 or w % 8:
        raise ValueError((h, w))
    t = (
        torch.from_numpy(np.concatenate([x[None], neighbors]))
        .cuda()
        .permute(0, 3, 1, 2)
        .contiguous()
        .float()
        / 255
    )
    results = []
    for b in t[1:].split(pairs):
        a = t[:1].expand_as(b)
        i, j = trans(torch.cat([a, b]), torch.cat([b, a]))
        y = net(i, j)[-1].float()
        results.append(torch.stack(y.chunk(2), dim=1))
    out = torch.cat(results).permute(0, 1, 3, 4, 2)
    if not torch.isfinite(out).all() or out.abs().max() > 60000:
        raise ValueError("Invalid RAFT output")
    return out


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


def stream_banks(rgb, q, mask, raft, transform, *, reuse=False, compact=False, with_flow=False, flow_source=None):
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

    def emit(index, task, flow):
        result = np.stack([v.result() for v in task]) if compact else task.result()
        bank = torch.as_tensor(result, device="cuda").permute(0, 3, 4, 1, 2).flatten(0, 1)[None]
        return (index, bank, flow) if with_flow else (index, bank)

    waiting = []
    with ThreadPoolExecutor(4 if compact else 3) as pool:
        batches = bidirectional_pairs if reuse or compact else batch_pairs
        inputs = batches(rgb, raft, transform) if flow_source is None else flow_source
        for j, ids, flow in inputs:
            tasks = (
                [pool.submit(one, j, k, f) for k, f in zip(ids, flow, strict=True)]
                if compact
                else pool.submit(pack, j, ids, flow)
            )
            waiting.append((j, tasks, flow if with_flow else None))
            if len(waiting) >= 3:
                yield emit(*waiting.pop(0))
        for entry in waiting:
            yield emit(*entry)
