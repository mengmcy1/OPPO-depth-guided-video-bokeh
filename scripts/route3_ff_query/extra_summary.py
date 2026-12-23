"""Paired DAVIS-2017 development comparison, with frozen historical controls."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .extra_error_budget import DIMS, M, scoring_pairs
from .extra_radius import REGIONS
from .extra_review import SCENES
from .motion_variants import PRIORS
from .stats import paired, read
from .surface_summary import once, rounded

FIELDS = (M, "VEPI_png", "boundary_change", "core_texture", "exterior_texture", "exterior_change")
FILE = "route3-davis-extra-2026-12-23"
RECORDS = Path(__file__).resolve().parents[2] / "03_实验记录/records"


def comparison(values, boot=True):
    a, b = np.asarray(values, dtype=float).T
    return dict(a=a.mean(), b=b.mean(), **paired(a, b, tol=1.0e-7, bootstrap=boot))


def radius(rows, p):
    result = {}
    for region in REGIONS:
        data = [r for r in rows[p] if r["zone"] == region]
        if not data:
            continue
        a = np.concatenate([r["prior"] for r in data])
        measured = [
            np.concatenate([r[m][v] for r in data])
            for v in ("radius", "correlation", "residual")
            for m in ("base", "atb")
        ]
        vals = np.stack([abs(a), *measured], axis=1)
        for key, z in ((region, vals), (region + "_over3", vals[abs(a) > 3])):
            if len(z):
                result[key] = [len(z), *np.median(z, axis=0)]
    return result


def measure(rows):
    summary = {}
    for k in sorted({n for row in rows for n in row["radius"]}):
        v = np.array([x["radius"][k] for x in rows if k in x["radius"]])
        result = dict(
            videos=len(v),
            tiles=int(v[:, 0].sum()),
            medians=np.median(v[:, 1:], axis=0).tolist(),
            pair=paired(v[:, 2], v[:, 3], tol=1.0e-7, bootstrap=True),
        )
        result["absolute_error_to_control_median"] = np.median(
            abs(v[:, 2:4] - v[:, 1, None]), axis=0
        ).tolist()
        summary[k] = result
    return summary


def account(rows):
    panel = np.stack([z["partition"] for z in rows])
    out = {}
    # The first dimension indicates the chosen annotated ID, the
    # second corresponds to the common tracker, the third to blur.
    for name, i in (("identity", 2), ("tracking", 1)):
        values = panel.sum(i)
        out[name] = dict(
            delta=values.mean(0).tolist(),
            full_negative=(values < -1.0e-7).sum(0).tolist(),
            by_band=values.sum(1).mean(0).tolist(),
        )
    out["max_error"] = max(v["roundoff"] for v in rows)
    return out


def bucket(rows, detail):
    measures = {m: comparison([[x["a"][m], x["b"][m]] for x in rows]) for m in FIELDS}
    result = dict(n=len(rows), metrics=measures)
    if not detail:
        return result
    result["account"] = account(rows)
    result["radius"] = measure(rows)
    result["png_bands"] = {}
    for k in ("tracked", "other", "within", "middle", "far"):
        bands = [r["bands"][k] for r in rows if k in r["bands"]]
        result["png_bands"][k] = dict(
            **comparison([[c["base"], c["atb"]] for c in bands]),
            frames=sum(c["frames"] for c in bands),
            pixels=sum(c["observations"] for c in bands),
        )
    result["multi_object"] = sum(r["ids"] > 1 for r in rows)
    result["tracked_iou"] = comparison([[x["linked"], x["previous"]] for x in rows])
    result["instance_iou"] = np.mean([r["match"] for r in rows])
    result["change_previous"] = comparison([[r["a"][M], r["old"][M]] for r in rows])
    result["change_local"] = comparison([[r["local"][M], r["a"][M]] for r in rows])
    return result


def extra_checks(root, p, codes):
    selection = [read(root / f"selection/{p}/{k}.json") for k in codes]
    levels = {
        k: np.mean([z["levels"][k] for z in selection], axis=0).tolist() for k in selection[0]["levels"]
    }
    instance = [read(root / f"instances/{p}/{k}.json")["scores"] for k in codes]
    roles = [read(root / f"roles/{k}.json") for k in codes]
    excluded = [r["clip"] for r in roles if r["rejected_for_diagnostic"]]
    region = {}
    for key in ("all", "object", "others"):
        vals = [r["mean"][p] for r in roles if key == "all" or not r["rejected_for_diagnostic"]]
        region[key] = comparison([[r["base"][key], r["atb"][key]] for r in vals if key in r["base"]])
    arms = [read(root / f"scores/render/{p}/{k}.json")["arms"] for k in codes]
    flags = [read(root / f"render/{p}/{k}/record.json") for k in codes]
    ablate = {}
    for a, b in (
        ("base", "conservative"),
        ("color", "base"),
        ("live", "color"),
        ("live", "base"),
        ("base", "tent"),
        ("base", "without_recovery"),
        ("exterior", "base"),
    ):
        comp = {
            m: comparison([[r[a][m], r[b][m]] for r in arms])
            for m in (M, "VEPI_png", "boundary_change", "core_texture", "exterior_texture")
        }
        ablate[a + "-" + b] = comp
    for r in flags:
        q = read(root / f"atb/{p}/{r['clip']}/record.json")
        assert len(r["focus"]) == 25 and r["focus"] == q["focus"] and r["screen"] == q["screen"] == 16
        assert r["samples"] == 32 and (q["window"], q["overlap"], q["decode"]) == (4, 2, 2)
    meta = dict(
        closed_max=max(max(z["closed"].values()) for z in flags),
        closed_base_frames=sum(z["frames"] for z in flags if "base" in z["closed"]),
        motion_frames=sum(z["motion"] for z in flags),
        local_frames=sum(z["inserted"] for z in flags),
        post_frames=sum(z["post"]["base"] for z in flags),
        affected={a: sum(z["changed"][a] > 0 for z in flags) for a in flags[0]["changed"]},
    )
    return dict(
        selection_iou_recall_precision=levels,
        native_iou=comparison([[v["levels"]["linked"][0], v["levels"]["previous"][0]] for v in selection]),
        native_best_id=comparison(
            [[r["linked"]["instance_iou"], r["previous"]["instance_iou"]] for r in instance]
        ),
        paired_png_identity=region,
        identity_exclusions=excluded,
        ablations=ablate,
        checks=meta,
    )


def rows(args, subjects, info, p):
    report = subjects["quality"][p]
    idx = {k: i for i, k in enumerate(report["codes"])}
    output = []
    for z in info:
        code, g = z["id"], z["set"]
        extra = g == "extra"

        def row(name):
            return read(args.root / f"{name}/{g}/{p}/{code}.json")

        v = scoring_pairs(args, g, code, p)
        a, b = v["base"], v["atb"]
        bands = row("defocus")["summary"]
        for k in ("base", "atb"):
            np.testing.assert_allclose(bands["all"][k], v[k]["VEPI_png"], atol=1.0e-10, rtol=0)
        r = row("account")
        d = np.subtract(r["means"]["atb"], r["means"]["base"]).reshape(DIMS)
        np.testing.assert_allclose(d.sum(), a[M] - b[M], atol=1.0e-10, rtol=0.0)
        if extra:
            raw = read(args.root / f"scores/render/{p}/{code}.json")["arms"]
            old, local = raw["conservative"], raw["live"]
        else:

            def historical(name):
                m = report["methods"][name]
                return {M: m["by_clip"][idx[code]], "boundary_change": m["boundary"][idx[code]]}

            old, local = historical("base"), historical("combined")
            for j, w in (("merged", a), ("atb", b)):
                for m, value in historical(j).items():
                    np.testing.assert_allclose(value, w[m], atol=1.0e-8, rtol=0)
        result = radius(read(args.root / f"radius/{g}/{code}.json")["rows"], p)
        output.append(
            dict(
                **z,
                a=a,
                b=b,
                old=old,
                local=local,
                bands=bands,
                partition=d,
                roundoff=max(abs(y) for y in r["error"].values()),
                radius=result,
            )
        )
    return output


def metadata(args, subjects):
    info = []
    old = {r["id"]: r for r in read(args.source / "source-manifest.json")["sequences"]}
    new = {r["clip"]: r for r in read(args.root / "source/labels.json")}
    split = {
        k: tag
        for tag in ("train", "val")
        for k in (args.davis / f"ImageSets/2017/{tag}.txt").read_text().splitlines()
    }
    assert len(old) == 50 and len(new) == 40 and len(split) == 90 and set(old) | set(new) == set(split)
    for k in sorted(split):
        if k in old:
            x = subjects["first"]["clips"][k]
            dims = old[k]["source_size"]
            prior, after = x["previous"], x["linked"]
            key, g = "first", "original"
        else:
            x = read(args.root / f"selection/vda/{k}.json")["levels"]
            dims = new[k]["wh"]
            prior, after = x["previous"][0], x["linked"][0]
            key, g = "vda", "extra"
        inst = read(args.root / f"instances/{key}/{k}.json")
        info.append(
            dict(
                id=k,
                set=g,
                split=split[k],
                wh=dims,
                ids=inst["identities"],
                previous=prior,
                linked=after,
                match=inst["scores"]["linked"]["instance_iou"],
                video=k in SCENES,
            )
        )
    return info


def packed_row(x):
    def radii(k):
        return x["radius"].get(k, [None] * 4)[1:4]

    return dict(
        base=[x["a"][m] for m in FIELDS],
        atb=[x["b"][m] for m in FIELDS],
        previous=x["old"][M],
        local=x["local"][M],
        parts=x["partition"].sum(0).tolist(),
        exterior=radii("exterior"),
        tracked=radii("tracked"),
    )


def prior_table(args, subjects, info, p):
    data = rows(args, subjects, info, p)
    groups = {
        "all": data,
        "extra": [r for r in data if r["set"] == "extra"],
        "original": [r for r in data if r["set"] == "original"],
    }
    result = {k: bucket(v, True) for k, v in groups.items()}
    result["extra16x9"] = bucket([v for v in groups["extra"] if v["wh"][0] * 9 == v["wh"][1] * 16], False)
    for key, rule in (
        ("single", lambda x: x["ids"] == 1),
        ("multiple", lambda x: x["ids"] > 1),
        ("train", lambda x: x["split"] == "train"),
        ("val", lambda x: x["split"] == "val"),
    ):
        result[key] = bucket([v for v in data if rule(v)], False)
    return dict(
        groups=result,
        clips=[packed_row(x) for x in data],
        extra=extra_checks(args.root, p, [r["id"] for r in groups["extra"]]),
    )


def reference_data():
    local = read(RECORDS / "route3-local-surfaces-2026-12-23.json")
    historic = {p: local["earlier"][p]["aggregate"]["all"] for p in PRIORS}
    calc = {
        p: {
            g: {
                k: local["dynamic"][p][g]["aggregate"]["all"][k]["clip_db"] for k in ("base", "color", "live")
            }
            for g in ("hold", "pull")
        }
        for p in PRIORS
    }
    e = local["efficiency"]
    return dict(
        synthetic48={p: {m: z[m] for m in ("base", "live", "atb")} for p, z in historic.items()},
        dynamic24=calc,
        backend=dict(
            boundary=e["boundary"], device=e["device"], cost=e["cost"], totals=e["params"]["totals"]
        ),
    )


def collect(args):
    subjects = read(RECORDS / "route3-subject-resolution-2026-12-23.json")
    info = metadata(args, subjects)
    first = read(args.extra / "manifest.json")
    check = read(args.root / "radius/check.json")
    cfg = read(RECORDS.parents[1] / "configs/davis-eval-v2.json")["vepi"]
    trials = read(args.root / "rescue/spatial.json")
    retry = {k: read(args.root / f"rescue/{k}/sensitivity.json") for k in sorted({x["clip"] for x in trials})}
    return dict(
        id=FILE,
        model_revision="ea8b09b",
        protocol=dict(
            source=first["source"],
            source_version=first["version"],
            extracted_bytes=first["extracted"],
            subset="DAVIS 2017 TrainVal, 50 existing plus 40 additional. Earliest 25 frames per sequence. Development only.",
            independent_test=False,
            clips=90,
            frames=2250,
            sensor_sizes=dict(Counter("%dx%d" % tuple(v["wh"]) for v in info)),
            controls=[1280, 720],
            screen=[1024, 576],
            strength=16,
            aperture_samples=32,
            ATB="W4 O2 D2",
            conditions="VDA initialized linked track for both priors and both backends. Per-prior focus. DP2 L native prompts reported separately.",
            versions={
                p: read(args.root / f"controls/{p}/{first['clips'][0]['clip']}/depth.json")["metadata"]
                for p in PRIORS
            },
            scoring=dict(
                vepi_commit=cfg["author_commit"],
                codec=cfg["codec"],
                fields=FIELDS,
                pairing="Paired per video. Ties 1e-7. Percentile bootstrap 10000 clips resamples, seed 1220.",
                mask="Nonzero annotated pixels, resized and dilated 5x5. Historical tennis counts void in union. Best ID excludes label 255.",
                diagnostics="PNG bands use >=64 pixels. Additional per-ID analysis fixes best ID using shared track and requires temporal IoU >=0.1. Never filters the main comparison.",
                budget="Method difference equals sum of half squared residuals of union-normalized gradient magnitudes (ATB minus base errors). Rows inside / outside track, columns <=1, 1..3, >3 predicted px. Descriptive allocation.",
                radius="Frames 3,13,23. 24x24 textured interior patches, std gray >=6. 8px padding. Signed prior range <=2px. Per-patch least squares against mean-centered circular luminance filters. Medians within clips, then across clips.",
                radius_fields=[
                    "guide",
                    "base",
                    "atb",
                    "base_correlation_fit",
                    "atb_correlation_fit",
                    "base_relative_rms",
                    "atb_relative_rms",
                ],
                calibration=[[r["truth"], r["disk"]["radius"][1], r["gain"]["radius"][1]] for r in check],
            ),
        ),
        videos=info,
        priors={p: prior_table(args, subjects, info, p) for p in PRIORS},
        retrospective=dict(
            trigger="Dominant component on both opposite borders. Two selected cases. Not used in the main results.",
            spatial=trials,
            renders=retry,
        ),
        previous_studies=reference_data(),
        findings=[
            "ATB leads whole-union VEPI in the expanded evaluation. The Gaussian method has lower aligned edge change.",
            "Most negative differences occur outside the selected subject. Estimated blur differs under common nominal controls. Real clips have no optical ground truth.",
            "On the extra 40 fixed-weight inference comparison, replacing the main projector by a bilinear splat slightly lowers VEPI. This is not a retrained comparison.",
            "The ablation without_recovery removes direct near occluder color retrieval only. It is not the entire query module.",
            "No default changes. Inspect erroneous assignment of near depth for objects in physical contact.",
        ],
        artifacts=dict(
            local="outputs/" + FILE,
            viewer="review90/index.html",
            paired="paired90/index.html",
            prior_records=["route3-subject-resolution-2026-12-23", "route3-local-surfaces-2026-12-23"],
            sources=[
                "davis_subset",
                "extra_inputs",
                "extra_data",
                "extra_render",
                "extra_metrics",
                "subject_instance_score",
                "extra_role_score",
                "extra_defocus",
                "extra_error_budget",
                "extra_radius",
                "extra_rescue",
                "extra_rescue_render",
                "extra_review",
                "extra_summary",
            ],
        ),
    )


def publish(obj, record, site):
    blob = json.dumps(rounded(obj), separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    size = len(blob.encode()) + 1
    if size > 300000 or "</script" in blob.lower():
        raise ValueError(size)
    if record:
        once(record, blob + "\n")
    if site:
        template = Path(__file__).with_suffix(".html").read_text()
        once(site / "index.html", template.replace("__RESULTS__", blob))
    print("bytes", size)
    for p, table in obj["priors"].items():
        print(p, {k: [r["n"], round(r["metrics"][M]["mean"], 6)] for k, r in table["groups"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "davis", "extra", "earlier", "baseline", "source"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--site", type=Path)
    cli.add_argument("--record", type=Path)
    opt = cli.parse_args()
    publish(collect(opt), opt.record, opt.site)
