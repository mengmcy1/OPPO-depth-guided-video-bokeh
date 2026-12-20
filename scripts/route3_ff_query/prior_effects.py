"""Hold network weights fixed when replacing the depth and prompt generator.

Do not infer the value of a query or 3D projection from a change of prior.
Repeat the same paired ablations on the full Depth Pro 2 sensor packets.
"""

import time

import cv2
import numpy as np
import torch
from route3_ff_optics.data import dump, split
from route3_ff_optics.evaluate import score
from route3_ff_optics.hidden import label, subset
from route3_ff_optics.masks import load_model
from route3_ff_optics.train import Data

from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_query_surfaces import render

from .data import load_base, load_trained, local
from .inputs import DEST
from .only_dp import build
from .static import check, observation_diagnostics, overview
from .stats import by_scene, compare_sse, db, read
from .tables import numeric, write_csv

PAIR = {1217: ("coherent", "local_joint", "push_joint"), 17: ("coherent17", "local17", "push17")}


def candidates(encoders, readers, x, bank):
    for seed, arms in PAIR.items():
        regular = encoders[seed, "adaptive"](x)
        yield f"{seed}-base", regular, "adaptive"
        query, spatial, flat = arms
        yield f"{seed}-query", readers[query](regular, x, bank).merged(), "adaptive"
        yield f"{seed}-protected", readers[query](regular, x, bank, stop="protected").merged(), "adaptive"
        yield f"{seed}-local", readers[spatial](regular, x, local(x)).merged(), "adaptive"
        bilinear = encoders[seed, "push"](x)
        yield f"{seed}-push", readers[flat](bilinear, x, bank).merged(), "push"


def original():
    tests = {}
    for seed, arms in PAIR.items():
        tag = "links" if seed == 1217 else "links17"
        query, spatial, flat = arms
        for event, source, key in [
            ("query", tag, query),
            ("local", "reduction", spatial),
            ("push", tag, flat),
            ("base", tag, "base" if seed == 1217 else "base17"),
            ("protected", "protected", query + ":protected"),
        ]:
            results = read(DEST / "static" / source / "scores.json")["rows"]
            tests[f"{seed}-{event}"] = {r["name"]: r["results"][key] for r in results}
    return [
        {"name": case, "results": {arm: table[case] for arm, table in tests.items()}} for case in split()[1]
    ]


def summary(entries):
    metrics = overview(entries)
    assert all(value["zero"] == 0 for r in entries for value in r["results"].values())
    paired = {}
    for seed in PAIR:
        for a, b in [("query", "base"), ("query", "local"), ("query", "push"), ("protected", "query")]:
            d = {}
            for tag in ["all", "edge", "near", "far", "backing"]:
                x, y = [by_scene(entries, f"{seed}-{m}", tag) for m in (a, b)]
                if list(x) != list(y):
                    raise ValueError("Unmatched scenes")
                item = compare_sse(np.array(list(x.values())), np.array(list(y.values())))
                d[tag] = {k: item[k] for k in ["pooled", "median", "greater", "less", "ci95_pooled"]}
            paired[f"{seed}-{a}-{b}"] = d
    return {"metrics": metrics, "deltas": paired}


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    start = time.monotonic()
    sam = load_model()
    encoders = {(seed, k): load_base(seed, k) for seed in PAIR for k in ["adaptive", "push"]}
    readers = {k: load_trained(k)[0] for grp in PAIR.values() for k in grp}
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    output = {"vda": original()}
    for prior in ["dpL", "dp"]:
        rows = []
        old = read(DEST / "static" / ("only-" + prior) / "scores.json")
        for i, name in enumerate(split()[1], 1):
            path = DEST / "static/prior-effects" / prior / (name + ".json")
            if path.exists():
                rows.append(read(path))
                continue
            x, bank, _, _ = build(name, sam, prior)
            outputs = list(candidates(encoders, readers, x, bank))
            _, y, target, settings, _ = Data(name).crop()
            rear, masks = label(name)
            record = {"name": name, "results": {}}
            for mode, scene, method in outputs:
                opts = {"base_mode": method}
                images = display(render(scene, settings, disk, chunk=8, **opts))
                if not torch.isfinite(images).all():
                    raise ValueError((name, mode))
                r = score(images, target, y)
                r.update(
                    observed=subset(images, target, masks),
                    zero=check(scene, opts, settings, disk, x),
                    backing=observation_diagnostics(scene, y, rear),
                )
                record["results"][mode] = r
            dump(path, record)
            rows.append(record)
            if i == 1 or i % 5 == 0:
                print(prior, i, round(time.monotonic() - start, 1), flush=True)
        stats = overview(rows)
        for mode in ("query", "base"):
            for field, v in old["summary"][mode].items():
                np.testing.assert_allclose(v, stats[f"1217-{mode}"][field], atol=0.001, rtol=1e-7)
        output[prior] = rows
    results = {}
    report = []
    for prior, rows in output.items():
        results[prior] = summary(rows)
        for r in rows:
            for arm in r["results"]:
                vals = [
                    numeric(db(*by_scene([r], arm, k)[r["name"]]))
                    for k in ("all", "edge", "near", "far", "backing")
                ]
                report.append([prior, r["name"], arm, *vals])
        print(prior, results[prior]["metrics"], flush=True)
    write_csv(
        "prior-effects.csv",
        ["先验", "场景", "种子与方法", "全图", "轮廓", "近焦可恢复", "远焦可恢复", "后层"],
        report,
    )
    dump(DEST / "statistics/prior-effects.json", results)


if __name__ == "__main__":
    run()
