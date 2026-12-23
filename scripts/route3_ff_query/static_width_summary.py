"""Pooled image and independent per-ray metrics on the static B hold-out."""

import argparse
import json
from pathlib import Path

import numpy as np

from .stats import compare_sse, db, read
from .surface_summary import once, rounded

SEEDS = ("1217", "17")
FOCUS = ("near", "far")
REGIONS = ("full", "edge", "ob", "weighted", "blocked", "unobserved", "sharp", "blurred")
MASKS = ("observed_rear", "foreground_ob", "blocked")
METHODS = (
    "off",
    "on",
    "local",
    "mute",
    "shuffle",
    "push",
    "floor",
    "apart",
    "anchored",
    "skin",
    "rear",
    "tent",
    "tangent",
    "core",
    "smooth",
    "soft5",
    "soft17",
    "other",
    "rolled",
)
PLOTS = (("near", "edge"), ("near", "sharp"), ("far", "weighted"), ("far", "edge"))


def matched(root, artifacts, seed):
    tables = []
    for file in sorted((root / "scores").glob("training-*.json")):
        data = read(file)
        k = file.stem
        earlier = data["seeds"][seed]
        trial = read(artifacts / f"evaluation/frozen/{seed}/metrics/{k}.json")
        if k != trial["scene"] or data["category"] != trial["category"]:
            raise ValueError(k)
        row = dict(
            id=k,
            category=trial["category"],
            strength=trial["strength"],
            checks=earlier["checks"] + len(trial["pinhole"]),
            closed=max(earlier["max_closed"], max(trial["pinhole"].values())),
            axial=earlier["axial"],
            max_historical=max(earlier[f]["maximum_historical_db"] for f in FOCUS),
        )
        for lens in FOCUS:
            before = earlier[lens]
            scores = {m: {key: v[:2] for key, v in vals.items()} for m, vals in before["scores"].items()}
            rays = before["rays"]
            for k, values in trial["scores"][lens].items():
                if k == "original":
                    for zone in REGIONS:
                        np.testing.assert_allclose(
                            scores["on"][zone], values[zone], rtol=0.00005, atol=1.0e-6
                        )
                else:
                    scores[k] = values
            for k, values in trial["rays"][lens].items():
                if k == "original":
                    for name in MASKS:
                        np.testing.assert_allclose(
                            rays["on"][name], values[name][:3], rtol=0.00005, atol=1.0e-6
                        )
                else:
                    rays[k] = values
            if set(scores) != set(METHODS):
                raise ValueError("Mismatched comparison")
            row[lens] = dict(scores=scores, rays=rays)
        tables.append(row)
    if len(tables) != 30:
        raise ValueError("Missing internal examples")
    return tables


def point(rows, lens, method, zone, kind="scores"):
    return np.asarray([r[lens][kind][method][zone][:2] for r in rows], float)


def combine(mesh, lens):
    images = {}
    for m in METHODS:
        images[m] = {k: db(*point(mesh, lens, m, k).sum(0)) for k in REGIONS}
    ray = {}
    for method in mesh[0][lens]["rays"]:
        result = {}
        for zone in MASKS:
            n, err, wrong = np.sum([r[lens]["rays"][method][zone][:3] for r in mesh], 0)
            result[zone] = dict(n=int(n), db=db(n, err), wrong=wrong / n if n else None)
        ray[method] = result
    return dict(image=images, ray=ray)


def summarize(rows):
    table = {f: combine(rows, f) for f in FOCUS}
    relative = {}
    for f, zone in PLOTS:
        totals = point(rows, f, "on", zone)
        cond = {}
        for k in ("off", "local", "floor", "skin", "push", "rear", "core", "smooth"):
            current = point(rows, f, k, zone)
            cond[k] = compare_sse(current, totals)
        relative[f + "_" + zone] = cond
    groups = {}
    for tag in sorted({r["category"] for r in rows}):
        part = [r for r in rows if r["category"] == tag]
        groups[tag] = dict(n=len(part))
        for f, key in PLOTS:
            groups[tag][f + "_" + key] = {
                m: db(*point(part, f, m, key).sum(0))
                for m in ("on", "off", "local", "push", "core", "smooth", "floor")
            }
    return dict(
        results=table,
        paired=relative,
        categories=groups,
        closed_max=max(z["closed"] for z in rows),
        checks=sum(z["checks"] for z in rows),
        maximum_earlier_db=max(z["max_historical"] for z in rows),
        saturated_share=np.mean([z["axial"]["saturated"] for z in rows], 0).tolist(),
        intersecting_share=np.mean([z["axial"]["crossing"] for z in rows]),
        clips={
            r["id"]: {
                f + "_" + key: [db(*r[f]["scores"][t][key]) for t in ("off", "on", "push", "smooth")]
                for f, key in PLOTS
            }
            for r in rows
        },
    )


def collect(root, second):
    rows = {s: matched(root, second, s) for s in SEEDS}
    return dict(
        id="route3-static-width-2026-12-23",
        source_model="7db0757 and archived 2026-12-20 weights",
        protocol=dict(
            set="30 training-* records withheld from the original 265. Independent project test remains unopened.",
            seeds=SEEDS,
            control=[512, 512],
            fstop=1.4,
            frame=30,
            render_samples=32,
            reference_samples=64,
            angular_samples=16,
            metric="Pooled display RGB SSE. Equal-weight paired resampling of scenes, seed 1220, 10000 draws.",
            widths="frozen on vs near sheet only, rear only, min thickness, separation constraint, opacity-gated, RMS floor, complementary and shifted support.",
            columns=["off", "on", "push", "smooth"],
            paired="alternative minus frozen on",
            sharp="Absolute physical radius up to .5px, on the valid visible center surface.",
            observed_rear="Ray reveals a known static background surface observed in other frames. Wrong = predicted front coverage.",
            foreground_ob="Ray should be covered inside an occlusion boundary. Wrong = one minus predicted front coverage.",
            comparison="Static RGB + VDA and predicted object. Does not use motion-surface weights.",
        ),
        scenes=[{k: v[k] for k in ("id", "category", "strength")} for v in rows["1217"]],
        scores={s: summarize(rows[s]) for s in SEEDS},
        findings=[
            "The signed geometry Query reduces integrated far error while increasing foreground occlusion on some observed rear rays.",
            "Uniformly thinning the foreground improves the in-focus mask but costs near edges. The rear controls much of the recoverable far score.",
            "Protecting boundaries and limiting the interior bandwidth reduces the edge penalty, not the loss on defocused surface interiors.",
            "The independently trained 2D control remains close in the recoverable region. No generic superiority of the rasterizer follows.",
        ],
        locations=[
            "outputs/route3-static-width-2026-12-23",
            "outputs/route3-angular-rgb-2026-12-23/evaluation/frozen",
            "static-lens/index.html",
        ],
    )


def publish(result, path):
    txt = json.dumps(rounded(result), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    assert len(txt.encode()) <= 300000
    if path:
        once(path, txt)
    print("bytes", len(txt.encode()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "second"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--record", type=Path)
    opt = cli.parse_args()
    publish(collect(opt.root, opt.second), opt.record)
