"""Where does evidence disappear for a physically labelled, disoccluded ray?

For attribution only. Back-project each labelled ray to its nearest central
sample and inspect candidates stored there. This is a correspondence probe:
a real splat can blend several cells. Neither these labels nor the hit flags
are visible to the learned reader. Do not attribute the entire projected
mixture to any one donor from a central-cell diagnostic.
"""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_optics.data import DATA, OUT, dump, split
from route3_ff_optics.train import Data
from route3_ff_optics.visibility import rays

from src.ff_optical_gs import bounded_sheet, display, project, pull_views
from src.ff_query_surfaces import render

from .data import load_bank
from .identity import SUBSET, geometric, networks, sensors
from .inputs import DEST, SOURCES
from .pupil_capture import FRAMES
from .static import Arms
from .stats import read
from .tables import write_csv

HERE = DEST / "pupil/ray-identity"
STATES = ("outside", "unseen", "no_match", "missed_position", "not_top", "top_correct")


def predict(x, packet, readers):
    base, reader = readers
    frame = torch.from_numpy(x).permute(2, 0, 1)[None].contiguous()
    bank = torch.from_numpy(packet).permute(2, 3, 0, 1)[None]
    y = reader(base(frame), frame, bank)
    alpha = y.opacity[0, 0].numpy()
    probs = y.weights[0, :, 0].permute(1, 2, 0).contiguous().numpy()
    pick = y.logits[0].argmax(0).numpy()
    depth = y.base.d[0, 1].numpy()
    offset = y.base.gs[0, 6:8].permute(1, 2, 0).numpy() * 0.2
    return probs, alpha, pick, depth, offset


def positions(label, foreground, valid, matrices, focus):
    with np.load(label) as z:
        mask = valid & (~foreground) & z["hidden"] & z["recoverable"]
        i, y, x = np.nonzero(mask)
        ids = z["object_id"][mask]
        depth = z["depth_axial_m"][mask].astype("d")
        K, pose = z["K"], z["camera_c2w"]
        uv = z["aperture_xy"][i]
        local = z["local_surface_point"][mask].astype("d")
    if (ids <= 0).any() or np.any(depth <= 0) or not np.isfinite(depth).all():
        raise ValueError("Invalid ray hit")
    pixel = np.column_stack([x, y])
    shift = uv * K[0, 0] * (1 / focus - 1 / depth[:, None])
    centre = pixel - shift
    # Dataset keeps local hit coordinates at half precision, so cross-check
    # the reprojection with those coordinates but use the sensor and Z to
    # reconstruct the ray in our actual correspondence test.
    check = np.empty(len(ids), "d")
    for k in np.unique(ids):
        match = ids == k
        A = matrices[k - 1]
        hit = local[match] @ A[:3, :3].T + A[:3, 3]
        p = (hit - pose[:3, 3]) @ pose[:3, :3] @ K.T
        back = p[:, :2] / p[:, 2:] - 0.5 + uv[match] * K[0, 0] * (1 / focus - 1 / p[:, 2:])
        check[match] = np.linalg.norm(back - pixel[match], axis=1)
    xyz = (np.column_stack([centre + 0.5, np.ones(len(y))]) @ np.linalg.inv(K).T) * depth[:, None]
    world = xyz @ pose[:3, :3].T + pose[:3, 3]
    return (i, y, x), centre, ids, world, check


def measure(name, index, x, packet, uv, pred, locations, points, scale):
    choices, centre, oid, world, check = locations
    i, y, p = choices
    out = np.zeros((16, 512, 512), "uint8")
    n = len(i)
    result = {
        "n": n,
        "local_p99": float(np.quantile(check, 0.99)) if n else None,
        "two": 0,
        "position": 0,
        "seen": 0,
        "selected": 0,
        "position_selected": 0,
        "conditional_mass": 0.0,
        "joint_blend": 0.0,
    }
    for j in range(0, n, 75000):
        take = slice(j, j + 75000)
        pt = centre[take]
        address = np.floor(pt + 0.5).astype(int)
        inside = ((address >= 0) & (address < 512)).all(1)
        ax, ay = address.clip(0, 511).T
        cell = (ay, ax)
        available = packet[cell]
        active = (available[:, :, 5] > 0) & (available[:, :, :3] != x[cell][:, None, :3]).any(-1)
        proposed = uv[cell]
        observed = np.zeros_like(active)
        hit = np.zeros_like(active)
        for slot, k in enumerate(SUBSET):
            src = DATA / "units/training" / name / "labels" / f"f{SOURCES[k]:03}-pinhole.npz"
            slots = slice(slot * 2, slot * 2 + 2)
            seen, actual, err = geometric(src, world[take], oid[take], proposed[:, slots])
            observed[:, slots] = seen
            hit[:, slots] = seen & actual & (err <= 2)
        hit &= active & inside[:, None]
        observed &= inside[:, None]
        prob, alpha, pick, d, offset = pred
        point = points[i[take]]
        shifted = address + offset[cell] + point * (scale * ((1 - index) - d[cell])[:, None])
        residual = np.linalg.norm(shifted - np.column_stack([p[take], y[take]]), axis=1)
        near = residual <= 2
        m = prob[cell]
        chosen = pick[cell]
        correct = (chosen < 8) & hit[np.arange(len(chosen)), np.minimum(7, chosen)]
        weights = np.sum(m * hit, axis=1) / np.maximum(m.sum(1), 1e-7)
        found = hit.any(1)
        visible = observed.any(1)
        group = np.select([~inside, ~visible, ~found, ~near, ~correct], [1, 2, 3, 4, 5], default=6)
        out[i[take], y[take], p[take]] = group
        result["seen"] += int(visible.sum())
        result["two"] += int(found.sum())
        result["position"] += int((near & found).sum())
        result["selected"] += int(correct.sum())
        result["position_selected"] += int((near & correct).sum())
        result["conditional_mass"] += float(weights.sum(dtype="d"))
        result["joint_blend"] += float((weights * near * alpha[cell]).sum(dtype="d"))
    if (out > 0).sum() != n or result["position_selected"] != (out == 6).sum():
        raise ValueError(name)
    result["groups"] = dict(zip(STATES, np.bincount(out.ravel(), minlength=7)[1:].tolist(), strict=True))
    return result, out


@torch.inference_mode()
def capture(limit, plane=False):
    folder = HERE.with_name("ray-identity-plane") if plane else HERE
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    start = time.monotonic()
    model = next(networks())[1]
    for i, name in enumerate(split()[1][:limit], 1):
        path = folder / "cells" / (name + ".json")
        if path.is_file():
            continue
        x, packet, uv, _ = sensors(name, plane)
        pred = predict(x, packet, model)
        settings = read(OUT / "batch" / name / "settings.json")
        disk, fg, valid = rays(name, device="cpu")
        source = DATA / "units/training" / name / "labels"
        with np.load(source / "scene-geometry.npz") as geom:
            if geom["dynamic_object_ids"].size:
                raise ValueError(name)
            matrices = geom["object_world_matrices"][29]
            np.testing.assert_array_equal(geom["object_ids"], np.arange(1, len(matrices) + 1))
        codes = []
        info = []
        for j in range(2):
            loc = positions(
                source / f"f030-focus{j}-K16.npz",
                fg[j].bool().numpy(),
                valid[j].bool().numpy(),
                matrices,
                settings["focus"][j],
            )
            row, mask = measure(name, j, x, packet, uv, pred, loc, disk.numpy(), settings["strength"])
            codes.append(mask)
            info.append(row)
        path.parent.mkdir(exist_ok=True, parents=True)
        dest = path.with_suffix(".npz")
        if dest.exists():
            np.testing.assert_array_equal(np.load(dest)["codes"], np.stack(codes))
        else:
            with dest.open("xb") as out:
                np.savez_compressed(out, codes=np.stack(codes))
        dump(path, {"name": name, "category": settings["category"], "scores": info})
        print(
            i,
            name,
            [(r["n"], r["two"], r["position"], r["local_p99"]) for r in info],
            round(time.monotonic() - start, 1),
            flush=True,
        )


def trial_error(reference, color, premult, transmission, base, no_color):
    """Channel-mean squared errors after the same display transfer.

    The unconstrained background RGB may be different for every ray, so
    its remaining error cannot be interpreted as a prediction.
    """
    T = transmission[:, None]
    if (color < premult - 2e-5).any() or (color > premult + T + 2e-5).any():
        raise ValueError("Predicted target does not belong to the fixed-foreground interval")
    closest = torch.maximum(premult, torch.minimum(reference, premult + T))
    target = display(reference)

    def sse(image):
        return (display(image) - target).square().mean(1)

    result = {
        "sse": sse(color),
        "sse_free": sse(closest),
        "sse_base": sse(base),
        "sse_no_rgb": sse(no_color),
    }
    if (result["sse_free"] > result["sse"] + 1e-5).any():
        raise ValueError("The background bound made an error larger")
    return result


def images(scene, opts, base, without, root, command, disk):
    """Independent per-position colour and foreground, no pre-averaging."""
    _, maps = render(scene, command, disk, rays=True, chunk=8, **opts)
    color = render(scene, command, disk, per_ray=True, chunk=8, **opts)
    original = render(base, command, disk, per_ray=True, chunk=8, base_mode="adaptive")
    ablated = render(without, command, disk, per_ray=True, chunk=8, **opts)
    d = scene.base.d[0, 0]
    body = bounded_sheet(d, scene.base.gs[0, :6])
    premult = scene.base.fg[0]
    results = []
    for j, tag in enumerate(("near", "far")):
        p = command[j, 1] * disk
        f = command[j, 0].expand(len(p))
        # Render all four foreground channels together, as in render().
        texture = torch.cat([premult, scene.base.alpha[0]], 0)
        surface = project(body, texture, p, f, pull_views(texture, d, p, f))
        truth = (
            torch.as_tensor(np.load(root / (tag + ".npy"), mmap_mode="c"), device=disk.device)
            .permute(0, 3, 1, 2)
            .float()
        )
        torch.testing.assert_close(surface[:, 3], maps[j, :, 0], rtol=1e-5, atol=2e-6)
        result = trial_error(truth, color[j], surface[:, :3], 1 - surface[:, 3], original[j], ablated[j])
        results.append(result)
    return maps, results


@torch.inference_mode()
def exposure(plane=False):
    folder = HERE.with_name("ray-identity-plane") if plane else HERE
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    reader = Arms(["coherent:set_plane" if plane else "coherent"])
    start = time.monotonic()
    for i, name in enumerate(split()[1], 1):
        path = folder / "mass" / (name + ".json")
        if path.is_file():
            continue
        x, _, _, ctrl, _ = Data(name).crop()
        _, scene, opts = next(reader.predict(name, x[:, :5].contiguous()))
        disk, *_ = rays(name)
        signal = x[:, :5].contiguous()
        orig = reader.backbones[(1217, "adaptive")](signal)
        bank = load_bank(
            name, (0, 0, 512, 0), signal, "long", folder="identity-plane/bank" if plane else "source"
        )
        without = reader.models["coherent"][0](orig, signal, bank, stop="color")
        torch.testing.assert_close(scene.base.d, without.base.d, atol=1.0e-6, rtol=1.0e-5)
        torch.testing.assert_close(scene.base.alpha, without.base.alpha, atol=1.0e-6, rtol=1.0e-5)
        maps, errors = images(scene, opts, orig, without, FRAMES / name, ctrl[[0, 2]], disk)
        with np.load(folder / "cells" / (name + ".npz")) as f:
            group = torch.from_numpy(f["codes"]).cuda()
        info = read(folder / "cells" / (name + ".json"))
        table = []
        for j in range(2):
            res = {}
            for k, label in enumerate(STATES, 1):
                a = group[j] == k
                if int(a.sum()) != info["scores"][j]["groups"][label]:
                    raise ValueError(name)
                mass = maps[j, :, 1][a]
                transmission = 1 - maps[j, :, 0][a]
                res[label] = {
                    "n": int(a.sum()),
                    "sum_w": float(mass.double().sum()),
                    "sum_t": float(transmission.double().sum()),
                    "active": int((mass > 0.01).sum()),
                    "opaque": int((transmission < 0.1).sum()),
                    **{n: float(v[a].double().sum()) for n, v in errors[j].items()},
                }
            table.append(res)
        dump(path, table)
        if i % 5 == 0:
            print("exposure", i, round(time.monotonic() - start, 2))


def pool(rows):
    scores = [r["scores"] for r in rows]
    mass = [r["mass"] for r in rows]
    results = {}
    for j, lens in enumerate(("near", "far")):
        z = {
            k: sum(v[j][k] for v in scores)
            for k in (
                "n",
                "seen",
                "two",
                "position",
                "selected",
                "position_selected",
                "conditional_mass",
                "joint_blend",
            )
        }
        z["max_p99"] = max((v[j]["local_p99"] for v in scores if v[j]["n"]), default=None)
        groups = {}
        for label in STATES:
            batch = {k: sum(r[j][label][k] for r in mass) for k in mass[0][j][label]}
            groups[label] = batch
        assert sum(r["n"] for r in groups.values()) == z["n"]
        z["groups"] = groups
        z["aggregate"] = {k: sum(v[k] for v in groups.values()) for k in groups["outside"]}
        z["mean_weight"] = sum(v["sum_w"] for v in groups.values()) / z["n"] if z["n"] else None
        results[lens] = z
    return results


def total(plane=False):
    folder = HERE.with_name("ray-identity-plane") if plane else HERE
    rows = []
    csv = []
    for name in split()[1]:
        item = read(folder / "cells" / (name + ".json"))
        item["mass"] = read(folder / "mass" / (name + ".json"))
        for k, s in enumerate(item["scores"]):
            w = sum(x["sum_w"] for x in item["mass"][k].values())
            csv.append(
                [
                    name,
                    item["category"],
                    k,
                    s["n"],
                    s["seen"],
                    s["two"],
                    s["position"],
                    s["selected"],
                    s["position_selected"],
                    w,
                    s["joint_blend"],
                    s["local_p99"],
                    *[
                        sum(x[key] for x in item["mass"][k].values())
                        for key in ("sum_t", "sse", "sse_base", "sse_no_rgb", "sse_free")
                    ],
                ]
            )
        rows.append(item)
    result = {"all": pool(rows)}
    for group in sorted({v["category"] for v in rows}):
        result[group] = pool([r for r in rows if r["category"] == group])
    archive = read(DEST / "static/links/scores.json")["rows"]
    for j, lens in enumerate(("near", "far")):
        mask = [r["results"]["coherent"]["rays"][j]["background_recoverable"] for r in archive]
        assert sum(v["n"] for v in mask) == result["all"][lens]["n"]
        expected = sum(v["sum"] for v in mask) / sum(v["n"] for v in mask)
        if not plane:
            np.testing.assert_allclose(expected, result["all"][lens]["mean_weight"], atol=1e-6)
        print(lens, result["all"][lens])
    write_csv(
        "ray-location-plane.csv" if plane else "ray-location.csv",
        [
            "场景",
            "类别",
            "焦点",
            "被遮挡且可恢复的背景光线",
            "四来源可见",
            "有合格候选",
            "候选且位置匹配",
            "第一名来源正确",
            "第一名且位置匹配",
            "实际总混合权重",
            "中心单元中匹配颜色系数之和",
            "局部坐标复核p99",
            "透射率之和",
            "原预测SSE",
            "单帧SSE",
            "关取色SSE",
            "固定前景不可消除SSE",
        ],
        csv,
    )
    dump(DEST / "statistics" / (folder.name + ".json"), result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=["cells", "mass", "stats"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--plane", action="store_true")
    args = parser.parse_args()
    if args.job == "cells":
        capture(args.limit, args.plane)
    elif args.job == "mass":
        exposure(args.plane)
    else:
        total(args.plane)
