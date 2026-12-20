"""Check foreground-only and backing-only angular interventions across time.
Two independent seeds, no observation-window or label changes.
"""

import argparse
import time

import numpy as np
import torch
from route3_ff_optics.data import dump, split
from route3_ff_optics.evaluate import score
from route3_ff_optics.hidden import subset
from route3_ff_optics.train import Data

from src.ff_optical_gs import display
from src.ff_quadrature import pupil

from .cross import targets
from .data import load_bank, load_base, load_trained
from .inputs import DEST
from .orientation import MODES, project_variants
from .stats import by_scene, compare_sse, read

ROOT = DEST / "static/orientation-time"
METHODS = (*MODES, "front_only", "rear_only")


def inputs():
    mid = read(DEST / "static/covariance/scores.json")["rows"]
    ends = read(DEST / "static/endpoints/scores.json")["rows"]
    rows = {(r["name"], 30): r for r in mid}
    rows.update({(r["name"], r["frame"]): r for r in ends})
    if len(rows) != 90:
        raise ValueError("Check endpoint coverage")
    classes = {k: r["meta"]["category"] for k, r in rows.items()}
    # Centre frames have already been analysed. Reproject just the six thin
    # centre frames here to measure each layer separately on those examples.
    order = [
        (n, j) for n in split()[1] for j in (1, 60, 30) if j != 30 or classes[n, j] == "thin_structure"
    ]
    order.sort(key=lambda item: classes[item] != "thin_structure")
    if len(order) != 66:
        raise ValueError(order)
    return order, rows


@torch.inference_mode()
def render():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    order, ref = inputs()
    nets = {
        m: (load_base(seed), load_trained(m)[0]) for m, seed in (("coherent", 1217), ("coherent17", 17))
    }
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    start = time.monotonic()
    for i, (name, frame) in enumerate(order):
        key = name if frame == 30 else f"{name}_f{frame:03}"
        out = ROOT / (key + ".json")
        if out.exists():
            continue
        row = ref[name, frame]
        data = Data(key)
        x, y, t, lens, _ = data.crop()
        signal = x[:, :5].contiguous()
        bank = load_bank(key, (0, 0, 512, 0), signal, "long", folder="source" if frame == 30 else "other")
        _, masks = targets(name, frame)
        result = {}
        for m, (base, head) in nets.items():
            scene = head(base(signal), signal, bank).merged()
            frames = display(project_variants(scene, lens, disk, separate=True))
            x0 = display(project_variants(scene, lens * 0, disk[:2] * 0, separate=True))
            if not torch.isfinite(frames).all() or not (x0.mul(255).round() == signal[0, :3]).all():
                raise ValueError(key)
            for a, tensor in zip(METHODS, frames, strict=True):
                detail = score(tensor, t, y)
                detail.update(observed=subset(tensor, t, masks), zero=0)
                if a == "original":
                    saved = m if frame == 30 else m.replace("coherent", "query")
                    np.testing.assert_allclose(
                        detail["all"]["sse"], row["results"][saved]["all"]["sse"], rtol=2e-5, atol=1e-5
                    )
                result[m + "-" + a] = detail
        dump(out, {"name": name, "frame": frame, "category": row["meta"]["category"], "results": result})
        print(i + 1, key, round(time.monotonic() - start, 1), flush=True)


def summarize():
    order, _ = inputs()
    rows = [read(ROOT / ((name if f == 30 else f"{name}_f{f:03}") + ".json")) for name, f in order]
    info = {}
    for tag, group in (
        ("all-ends", [r for r in rows if r["frame"] != 30]),
        ("thin-ends", [r for r in rows if r["frame"] != 30 and r["category"] == "thin_structure"]),
        ("thin-middle", [r for r in rows if r["frame"] == 30]),
    ):
        info[tag] = {}
        for key in ("coherent", "coherent17"):
            info[tag][key] = {}
            for kind in METHODS[1:]:
                effects = {}
                for metric in ("n_edge", "f_edge", "edge", "near", "far", "all"):
                    x, y = [by_scene(group, key + "-" + k, metric) for k in ("original", kind)]
                    a, b = [np.array([u[i] for i in sorted(x)]) for u in (x, y)]
                    effects[metric] = compare_sse(a, b)
                info[tag][key][kind] = effects
                print(
                    tag,
                    key,
                    kind,
                    [(q, round(z["pooled"], 4), z["greater"], z["n"]) for q, z in effects.items()],
                )
    dump(DEST / "statistics/angle-time.json", info)


def no_reader_cases():
    ends, refs = inputs()
    cases = [(name, 30) for name in split()[1]]
    cases.extend((n, j) for n, j in ends if j != 30 and refs[n, j]["meta"]["category"] == "thin_structure")
    return cases, refs


@torch.inference_mode()
def without_query():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cases, ref = no_reader_cases()
    frozen = {k: load_base(seed) for k, seed in (("base", 1217), ("base17", 17))}
    anchors = {
        k: {r["name"]: r for r in read(DEST / "static" / g / "scores.json")["rows"]}
        for k, g in [("base", "links"), ("base17", "links17")]
    }
    pupil32 = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    start = time.monotonic()
    for i, (name, j) in enumerate(cases):
        key = name if j == 30 else f"{name}_f{j:03}"
        file = ROOT / "without" / (key + ".json")
        if file.exists():
            continue
        source = Data(key)
        x, y, t, s, _ = source.crop()
        rgb = x[:, :5].contiguous()
        _, masks = targets(name, j)
        result = {}
        for tag, model in frozen.items():
            sheet = model(rgb)
            rgb_outputs = display(project_variants(sheet, s, pupil32))
            zero = display(project_variants(sheet, s * 0, pupil32[:2] * 0))
            if not torch.isfinite(rgb_outputs).all() or not (zero.mul(255).round() == rgb[0, :3]).all():
                raise ValueError(key)
            for op, film in zip(MODES, rgb_outputs, strict=True):
                detail = score(film, t, y)
                detail.update(observed=subset(film, t, masks), zero=0)
                if op == "original":
                    benchmark = anchors[tag][name] if j == 30 else ref[name, j]
                    prev = benchmark["results"][tag]["all"]["sse"]
                    np.testing.assert_allclose(prev, detail["all"]["sse"], rtol=2.0e-5, atol=1.0e-5)
                result[tag + "-" + op] = detail
        dump(file, {"name": name, "frame": j, "category": source.meta["category"], "results": result})
        print(i + 1, key, round(time.monotonic() - start, 1), flush=True)


def crossing():
    cases, _ = no_reader_cases()
    all_rows = []
    for n, j in cases:
        k = n if j == 30 else f"{n}_f{j:03}"
        a = read(ROOT / "without" / (k + ".json"))
        b = read((ROOT if j != 30 else DEST / "static/orientation") / (k + ".json"))
        assert a["name"] == b["name"]
        a["results"].update(b["results"])
        all_rows.append(a)
    result = {}
    for group, rows in [
        ("all", [r for r in all_rows if r["frame"] == 30]),
        ("thin", [r for r in all_rows if r["frame"] == 30 and r["category"] == "thin_structure"]),
        ("ends", [r for r in all_rows if r["frame"] != 30]),
    ]:
        result[group] = {}
        for suffix in ("", "17"):
            out = {}
            for region in ("all", "n_edge", "f_edge", "far", "near"):
                data = {}
                counts = []
                for model in ("base", "coherent"):
                    for op in ("original", "round"):
                        v = by_scene(rows, model + suffix + "-" + op, region)
                        u = np.array([v[k] for k in sorted(v)])
                        counts.append(u[:, 0])
                        data[model + "_" + op] = u[:, 1]
                np.testing.assert_array_equal(np.stack(counts), np.tile(counts[0], (4, 1)))

                def gains(a, b, data=data):
                    return 10 * np.log10(data[a].sum() / data[b].sum())

                base = gains("base_round", "base_original")
                coherent = gains("coherent_round", "coherent_original")
                cells = {k: float(10 * np.log10(counts[0].sum() / v.sum())) for k, v in data.items()}
                out[region] = {
                    "cells": cells,
                    "shape_base": base,
                    "shape_query": coherent,
                    "query_round": gains("base_round", "coherent_round"),
                    "query_native": gains("base_original", "coherent_original"),
                    "interaction_dB": coherent - base,
                }
            result[group][suffix or "1217"] = out
            print(group, suffix or "1217", out["n_edge"])
    dump(DEST / "statistics/orientation-query.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--without-query", action="store_true")
    args = parser.parse_args()
    if args.without_query:
        if args.score:
            crossing()
        else:
            without_query()
    elif args.score:
        summarize()
    else:
        render()
