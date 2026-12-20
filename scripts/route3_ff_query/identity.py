"""Frozen-view identity audit, distinct from an RGB similarity score.

The CPU replays observation assembly and the original two readers. Only then
are labels opened. The camera, object IDs and depth are NEVER used to propose,
reject or rank any evidence. The target is the peeled surface at the pinhole,
not every possible surface seen from the pupil.
"""

import time

import cv2
import numpy as np
import torch
from route3_ff_optics.data import DATA, OUT, dump, split

from src.ff_optical_gs import OpticalGS, display
from src.ff_query_observations import view
from src.ff_query_surfaces import Witness

from .data import initial
from .inputs import DEST, INDICES, SOURCES, frames, save
from .stats import read

HERE = DEST / "identity"
SUBSET = (0, 1, 4, 5)


def sensors(name, plane=False, *, cache=True):
    x = np.load(OUT / "batch" / name / "x.npy")[:, :, :5].copy()
    rgb = x[:, :, :3].copy()
    q = x[:, :, 3].astype("f") / 255
    fg = x[:, :, 4] > 128
    prior = np.load(DEST / "depth" / (name + ".npy"), mmap_mode="r")
    flow = np.load(DEST / "flow" / (name + ".npy"), mmap_mode="r")
    stored = np.load(DEST / "source" / (name + ".npy"), mmap_mode="r")
    addresses = []
    values = []
    stack = []
    changed = []
    for index in SUBSET:
        image = frames(name, [SOURCES[index]])[0]
        d = prior[INDICES[index]].astype("f") / 255
        packet, uv = view(rgb, q, fg, image, d, flow[index], return_positions=True, plane=plane)
        if plane:
            np.testing.assert_array_equal(packet[:, :, :2], stored[index, :, :, :2])
            if cache:
                stack.append(packet)
            changed.append(int((packet[:, :, 2] != stored[index, :, :, 2]).any(-1).sum()))
        else:
            np.testing.assert_array_equal(packet, stored[index])
        addresses.append(uv[:, :, 1:])
        values.append(packet[:, :, 1:])
    if plane and cache:
        path = HERE.parent / "identity-plane" / "bank" / (name + ".npy")
        if path.exists():
            np.testing.assert_array_equal(np.load(path), np.stack(stack))
        else:
            save(path, np.stack(stack))
    return x, np.concatenate(values, 2), np.concatenate(addresses, 2), changed


def networks():
    for key, seed in [("coherent", 1217), ("coherent17", 17)]:
        backbone = OpticalGS("none").eval().to(memory_format=torch.channels_last)
        backbone.load_state_dict(
            torch.load(OUT / initial(seed, "adaptive") / "ema.pt", map_location="cpu", weights_only=True)
        )
        net = Witness(update=True).eval().to(memory_format=torch.channels_last)
        net.load_state_dict(
            torch.load(DEST / "weights" / key / "ema.pt", map_location="cpu", weights_only=True)
        )
        yield key, (backbone, net)


def replay(x, features, keys):
    data = torch.from_numpy(x).permute(2, 0, 1)[None].contiguous()
    bank = torch.from_numpy(features).permute(2, 3, 0, 1)[None]
    out = {}
    for model, (base, query) in keys.items():
        layer = base(data)
        result = query(layer, data, bank)
        p = result.weights[0, :, 0].permute(1, 2, 0).contiguous().numpy()
        choice = result.logits[0].argmax(0).numpy()
        out[model] = (p, choice, result.opacity[0, 0].numpy())
    return out


def target(name):
    root = DATA / "units/training" / name / "labels"
    a, z, b, e = np.load(OUT / "batch" / name / "labels.npy").astype("f").transpose(2, 0, 1)
    y, x = np.nonzero((a > 0.98) & (b > 0) & (b < 0.97 * z) & (e > 0))
    with np.load(root / "f030-peeled-color.npz") as f:
        color = display(torch.from_numpy(f["rgb_linear"][y, x].astype("f"))).numpy()
    with np.load(root / "f030-peeled.npz") as f:
        d = f["depth_axial_m"][y, x].astype("d")
        oid = f["object_id"][y, x]
        local = f["local_surface_point"][y, x].astype("d")
        k, pose = f["K"], f["camera_c2w"]
        if not (f["center_visible"][y, x].all() and (oid > 0).all() and (d > 0).all()):
            raise ValueError(name)
    with np.load(root / "scene-geometry.npz") as g:
        matrices = g["object_world_matrices"]
        if g["dynamic_object_ids"].size or not np.allclose(matrices, matrices[29]):
            raise ValueError("This audit assumes static surfaces")
        np.testing.assert_array_equal(g["object_ids"], np.arange(1, matrices.shape[1] + 1))
        np.testing.assert_allclose(g["camera_c2w_opencv"][29], pose)
    # Verify the pixel convention independently using surface-local coordinates.
    obj = matrices[29, oid - 1]
    labelled = np.einsum("ijk,ik->ij", obj, np.column_stack((local, np.ones(len(x)))))[:, :3]
    uv = (labelled - pose[:3, 3]) @ pose[:3, :3] @ k.T
    index = np.column_stack((x + 0.5, y + 0.5))
    residual = np.linalg.norm(uv[:, :2] / uv[:, 2:] - index, axis=1)
    xyz = np.column_stack((index, np.ones(len(x)))) @ np.linalg.inv(k).T * d[:, None]
    world = xyz @ pose[:3, :3].T + pose[:3, 3]
    return (y, x), world, oid, color, residual


def geometric(label_file, world, oid, proposed):
    with np.load(label_file) as z:
        pose = z["camera_c2w"]
        pt = (world - pose[:3, 3]) @ pose[:3, :3] @ z["K"].T
        source = z["object_id"]
        depth = z["depth_axial_m"].astype("d")
        visible = z["center_visible"]
    projected = pt[:, :2] / np.maximum(1.0e-8, pt[:, 2:]) - 0.5
    ref = pt[:, 2:3]

    def correspondence(uv):
        xy = np.floor(uv + 0.5).astype(int)
        inside = ((xy >= 0) & (xy < 512)).all(-1)
        i, j = xy.clip(0, 511).transpose(2, 0, 1)
        present = inside & visible[j, i] & (source[j, i] == oid[:, None]) & (ref > 0)
        return present & (np.abs(depth[j, i] - ref) <= 0.01 * ref)

    seen = correspondence(projected[:, None])
    actual = correspondence(proposed)
    error = np.linalg.norm(proposed - projected[:, None], axis=2)
    return np.broadcast_to(seen, error.shape), actual, error


def tally(mask):
    return {k: int(np.sum(u)) for k, u in mask.items()}


def summarize_candidates(runs, labels, indices, active):
    counts = {}
    n = len(indices[0])
    for name, (wt, pick, alpha) in runs.items():
        p = wt[indices]
        best = pick[indices]
        amount = alpha[indices]
        arg = np.argmax(p, 1)
        norm = p / p.sum(1, keepdims=True).clip(1.0e-7)
        if np.any(p[~active] > 0):
            raise ValueError("Invalid source won")
        got = best < p.shape[1]
        select = np.arange(n)
        methods = {}
        for test, candidates in labels.items():
            hit = candidates[select, arg]
            methods[test] = {
                "best": int(hit.sum()),
                "won_and_hit": int((got & hit).sum()),
                "unconditional_mass": float((p * candidates).sum(dtype="d")),
                "conditional_mass": float((norm * candidates).sum(dtype="d")),
                "blend_mass": float((norm * candidates * amount[:, None]).sum(dtype="d")),
            }
        counts[name] = {
            "won": int(got.sum()),
            "mass": float(p.sum(dtype="d")),
            "blend": float(amount.sum(dtype="d")),
            "checks": methods,
        }
    return counts


def label_checks(name, x, packet, position, plane, *, audit=True):
    indices, world, oid, color, self_error = target(name)
    n = len(world)
    candidates = packet[indices]
    proposed = position[indices]
    target_rgb = x[indices][:, :3]
    valid = candidates[:, :, 5] > 0
    allowed = valid & (candidates[:, :, :3] != target_rgb[:, None]).any(-1)
    matches = np.sqrt(np.square(candidates[:, :, :3].astype("f") / 255 - color[:, None]).mean(2)) < 0.05
    reference = read(DEST / "retrieval" / (name + ".json")) if audit else None
    if audit:
        assert n == reference["coherent"]["edge"]["n"]
    if audit and not plane:
        assert np.any(matches & allowed, axis=1).sum() == reference["coherent"]["edge"]["usable"]
    geom = []
    for j, k in enumerate(SUBSET):
        file = DATA / "units/training" / name / "labels" / f"f{SOURCES[k]:03}-pinhole.npz"
        geom.append(geometric(file, world, oid, proposed[:, 2 * j : 2 * j + 2]))
    visible, actual, offset = [np.concatenate(v, axis=1) for v in zip(*geom, strict=True)]
    close = visible & actual & allowed & (offset <= 2)
    checks = {
        "color": matches & allowed,
        "object_depth": actual & allowed,
        "one": close & (offset <= 1),
        "two": close,
        "four": visible & actual & allowed & (offset <= 4),
        "color_and_two": close & matches,
    }
    return indices, checks, allowed, visible, valid, matches, reference, self_error


@torch.inference_mode()
def run(limit, plane=False):
    root = HERE.parent / "identity-plane" if plane else HERE
    torch.set_num_threads(5)
    cv2.setNumThreads(1)
    keys = dict(networks())
    t = time.monotonic()
    for i, name in enumerate(split()[1][:limit]):
        dest = root / (name + ".json")
        if dest.is_file():
            continue
        x, packet, position, changed = sensors(name, plane)
        runs = replay(x, packet, keys)
        indices, checks, allowed, visible, valid, matches, reference, self_error = label_checks(
            name, x, packet, position, plane
        )
        n = len(indices[0])
        readers = summarize_candidates(runs, checks, indices, allowed)
        if not plane:
            for key, value in readers.items():
                value["prior_color_winner"] = int(reference[key]["edge"]["winner_hit"])
        availability = tally({k: v.any(1) for k, v in checks.items()})
        counts = tally(
            {
                "visible": visible.any(1),
                "allowed": allowed.any(1),
                "raw_color": np.any(valid & matches, axis=1),
                "self_under_two": self_error <= 2,
            }
        )
        category = read(OUT / "batch" / name / "settings.json")["category"]
        item = {
            "name": name,
            "category": category,
            "n": n,
            "counts": counts,
            "self_p99": float(np.quantile(self_error, 0.99)) if n else None,
            "availability": availability,
            "selection": readers,
            "changed_global_samples_per_source": changed,
        }
        dump(dest, item)
        print(i + 1, name, n, counts["visible"], availability, round(time.monotonic() - t, 1), flush=True)


def views(name):
    from route3_ff_optics.context import FRAMES

    _, world, oid, _, _ = target(name)
    root = DATA / "units/training" / name / "labels"
    seen = {}
    for k in FRAMES:
        if k == 30:
            continue
        with np.load(root / f"f{k:03}-pinhole.npz") as data:
            pose = data["camera_c2w"]
            pt = (world - pose[:3, 3]) @ pose[:3, :3] @ data["K"].T
            z = pt[:, 2]
            xy = np.floor(pt[:, :2] / np.maximum(z[:, None], 1e-8)).astype(int)
            ok = ((xy >= 0) & (xy < 512)).all(1) & (z > 0)
            x, y = xy.clip(0, 511).T
            depth = data["depth_axial_m"][y, x].astype("f")
            seen[k] = (
                ok
                & data["center_visible"][y, x]
                & (data["object_id"][y, x] == oid)
                & (abs(depth - z) <= 0.01 * z)
            )
    groups = {
        "all_views": list(seen),
        "four": [SOURCES[j] for j in SUBSET],
        "two": [1, 60],
        "closest_four": [21, 26, 35, 40],
    }
    return {k: int(np.logical_or.reduce([seen[j] for j in g]).sum()) for k, g in groups.items()}


def pool(rows):
    def combine(seq):
        one = seq[0]
        if isinstance(one, dict):
            return {k: combine([s[k] for s in seq]) for k in one}
        return sum(seq)

    count = combine([r["counts"] for r in rows])
    avail = combine([r["availability"] for r in rows])
    hits = combine([r["selection"] for r in rows])
    n = sum(v["n"] for v in rows)
    assert count["four"] <= count["all_views"] <= n
    assert count["visible"] == count["four"]
    assert avail["one"] <= avail["two"] <= avail["four"] <= count["four"]
    assert avail["color_and_two"] <= min(avail["two"], avail["color"])
    for model, s in hits.items():
        for name, v in s["checks"].items():
            if not v["won_and_hit"] <= v["best"] <= avail[name]:
                raise ValueError((name, model))
        if "prior_color_winner" not in s:
            continue
        s["cpu_vs_archive_abs_count_sum"] = sum(
            abs(
                r["selection"][model]["prior_color_winner"]
                - r["selection"][model]["checks"]["color"]["won_and_hit"]
            )
            for r in rows
        )
    return {
        "scenes": len(rows),
        "pixels": n,
        "counts": count,
        "availability": avail,
        "readers": hits,
        "worst_scene_p99_local_reprojection": max(r["self_p99"] or 0 for r in rows),
    }


def summarize(plane=False):
    from concurrent.futures import ThreadPoolExecutor

    root = HERE.parent / "identity-plane" if plane else HERE
    rows = [read(root / (k + ".json")) for k in split()[1]]
    with ThreadPoolExecutor(4) as ex:
        for row, v in zip(rows, ex.map(views, split()[1]), strict=True):
            if v["four"] != row["counts"]["visible"]:
                raise ValueError(row["name"])
            row["counts"].update(v)
    total = pool(rows)
    overall = read(DEST / "retrieval/totals.json")["coherent"]["edge"]
    assert total["pixels"] == overall["n"]
    if not plane:
        assert total["availability"]["color"] == round(overall["usable"] * overall["n"])
    result = {"all": total}
    for group in sorted({r["category"] for r in rows}):
        result[group] = pool([r for r in rows if r["category"] == group])
    dump(DEST / "statistics" / ("identity-plane.json" if plane else "identity.json"), result)
    print(total["counts"], total["availability"])
    print(total["readers"]["coherent"])


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    p.add_argument("--score", action="store_true")
    p.add_argument("--plane", action="store_true")
    args = p.parse_args()
    if args.score:
        summarize(args.plane)
    else:
        run(args.limit, args.plane)
