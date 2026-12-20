"""Match the projected trace at EACH pupil position, then change only its orientation.

The native mode projects a fixed scene in 3D. Each diagnostic control uses
angle-dependent image covariances and so is not a new 3D predictor.
Foreground colours, depth, density, camera shifts, support fallback and
the original learned X/Y factors are identical. The parallel control checks
the projection derivative, with its numerical error reported explicitly.
"""

import argparse
import time

import numpy as np
import torch
from route3_ff_optics.data import dump, split
from route3_ff_optics.evaluate import score
from route3_ff_optics.hidden import label as truth_label
from route3_ff_optics.hidden import subset
from route3_ff_optics.train import Data

from src.ff_optical_gs import display, project, pull_views
from src.ff_quadrature import pupil
from src.ff_query_surfaces import axial_variants, split_variance

from .inputs import DEST, save
from .static import Arms
from .stats import by_scene, compare_sse, read

HERE = DEST / "static/orientation"
MODES = ("original", "parallel", "perpendicular", "round")


def project_variants(state, settings, disk, *, separate=False):
    textures = [torch.cat((state.fg, state.alpha), 1)[0], state.bg[0]]
    depths = state.d[0]
    spec = state.gs[0].chunk(2)
    terms = [split_variance(d, params) for d, params in zip(depths, spec, strict=True)]
    half = len(disk) // 2
    torch.testing.assert_close(disk[:half], -disk[half:], rtol=0, atol=0)
    # Pinhole is tested separately, every other setting shares both +/- points.
    stacks = []
    for ix in (0, 1):
        radii = settings[ix::2, 1]
        torch.testing.assert_close(radii[0], radii[1], rtol=0, atol=0)
        f = settings[ix::2, 0].repeat_interleave(2)
        total = state.d.new_zeros(6 if separate else 4, 2, 3, *depths.shape[1:])
        for j in range(half):
            u = disk[j] * radii[0]
            pupils = torch.stack([u, -u, u, -u])
            additions = axial_variants(u)
            surfaces = []
            for layer, tex in enumerate(textures):
                holes = pull_views(tex, depths[layer], pupils, f)
                base, tangent, sigma = terms[layer]
                variations = [project(base, tex, pupils, f, holes)]
                for extra in additions:
                    cov = tangent.clone()
                    cov[:, :2, :2].add_(sigma[:, None, None] * extra[None])
                    rep = (*base[:4], cov)
                    variations.append(project(rep, tex, pupils, f, holes))
                surfaces.append(torch.stack(variations))
            front, back = surfaces
            image = front[:, :, :3] + (1 - front[:, :, 3:4]) * back
            if separate:
                # Recombine the same per-ray projections, never the integrated colours.
                front_only = front[3, :, :3] + (1 - front[3, :, 3:4]) * back[0]
                rear_only = front[0, :, :3] + (1 - front[0, :, 3:4]) * back[3]
                image = torch.cat([image, front_only[None], rear_only[None]], dim=0)
            total += image.unflatten(1, (2, 2)).sum(2)
        stacks.append(total / len(disk))
    return torch.stack(stacks, 2).flatten(1, 2)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    start = time.monotonic()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    cases = split()[1]
    kit = Arms(["coherent", "coherent17"])
    archived = {r["name"]: r for r in read(DEST / "static/covariance/scores.json")["rows"]}
    assert sorted(archived) == sorted(cases)
    cases = sorted(cases, key=lambda k: archived[k]["meta"]["category"] != "thin_structure")
    for i, name in enumerate(cases[: args.limit]):
        path = HERE / (name + ".json")
        if path.is_file():
            continue
        data = Data(name)
        x, y, t, settings, _ = data.crop()
        signal = x[:, :5].contiguous()
        values = {}
        view = []
        _, masks = truth_label(name)
        for model, scene, options in kit.predict(name, signal):
            if options != {"base_mode": "adaptive", "obs_mode": "merged"}:
                raise ValueError(options)
            frozen = scene.merged()
            result = display(project_variants(frozen, settings, disk))
            if not torch.isfinite(result).all():
                raise ValueError("Non-finite rays")
            check = display(project_variants(frozen, settings * 0, disk[:1].expand(2, -1) * 0))
            if not (check.mul(255).round() == signal[0, :3]).all():
                raise ValueError("Diagnostic changed a pinhole colour")
            v = abs(result[0] - result[1]) * 255
            for k, frame in zip(MODES, result, strict=True):
                r = score(frame, t, y)
                r["observed"] = subset(frame, t, masks)
                r["zero"] = 0
                if k == "original":
                    r["parallel_mae_byte"] = float(v.mean())
                    r["parallel_max_byte"] = float(v.max())
                    old = archived[name]["results"][model]["all"]
                    np.testing.assert_allclose(old["sse"], r["all"]["sse"], rtol=2.0e-5, atol=1.0e-5)
                values[model + "-" + k] = r
            if model == "coherent" and data.meta["category"] == "thin_structure":
                view.append((result * 255).round().byte().cpu().numpy())
        if view:
            file = path.with_suffix(".npy")
            if file.exists():
                np.testing.assert_array_equal(view[0], np.load(file))
            else:
                save(file, view[0])
        dump(path, {"name": name, "meta": data.meta, "results": values})
        print(
            i + 1,
            name,
            round(time.monotonic() - start, 1),
            round(torch.cuda.max_memory_reserved() / 2**30, 2),
            flush=True,
        )


def summarize():
    items = [read(HERE / (name + ".json")) for name in split()[1]]
    overall = {}
    for model in ("coherent", "coherent17"):
        rows = [r["results"][model + "-original"] for r in items]
        overall[model] = {
            "parallel_mae_byte": np.mean([r["parallel_mae_byte"] for r in rows]),
            "parallel_max_byte": max(r["parallel_max_byte"] for r in rows),
        }
        for label, subset_rows in (
            ("all", items),
            ("thin", [r for r in items if r["meta"]["category"] == "thin_structure"]),
        ):
            base = read(DEST / "static/covariance/scores.json")["rows"]
            aligned = [r for r in base if label == "all" or r["meta"]["category"] == "thin_structure"]
            targets = {}
            for k in ("perpendicular", "round", "parallel", "disk_mean"):
                values = {}
                for tag in ("n_edge", "f_edge", "edge", "far", "near", "all"):
                    x = by_scene(subset_rows, model + "-original", tag)
                    y = (
                        by_scene(aligned, model + ":base_isotropic", tag)
                        if k == "disk_mean"
                        else by_scene(subset_rows, model + "-" + k, tag)
                    )
                    if sorted(x) != sorted(y):
                        raise ValueError(tag)
                    values[tag] = compare_sse(np.array(list(x.values())), np.array([y[n] for n in x]))
                targets[k] = values
                print(
                    model,
                    label,
                    k,
                    [(key, round(val["pooled"], 4), val["greater"]) for key, val in values.items()],
                )
            overall[model][label] = targets
    dump(DEST / "statistics/orientation.json", overall)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        summarize()
    else:
        run(args)
