"""Keep the first invalidity test and the post-hoc three-quantity guard distinct."""

import argparse
from pathlib import Path

import numpy as np

from src.ff_relative_lens import dominates

from .static_width_summary import publish
from .stats import db, paired, read

COST = ("clip_fraction", "max_fraction", "focus_cost", "largest_step", "step_mean")
FIELDS = ("PSNR", "SSIM", "LPIPS", "RM", "FD")
ARMS = ("original", "clip", "relative", "guard")


def condition(rows, arm):
    if arm == "guard":
        return "relative" if rows["strict"] else "original"
    return arm if rows.get("active") else "original"


def measured(d, chosen):
    return d["clip"]["before"] if chosen == "original" else d[chosen]["after"]


def synth(root, rows, p):
    files = {
        r["code"]: {arm: x[p] for arm, x in read(root / f"lens-scores/synth/{r['code']}.json").items()}
        for r in rows
    }
    for code, item in files.items():
        if item["clip"]["before"] != item["relative"]["before"]:
            raise ValueError(code)
    out = {}
    details = {}
    tracks = {}
    for method in ARMS:
        terms = [measured(files[r["code"]], condition(r, method)) for r in rows]
        values = {m: np.array([v["mean"][m] for v in terms]) for m in FIELDS}
        trace = {m: x.mean() for m, x in values.items()}
        trace["without_19"] = {m: x[[r["code"] != "take-19" for r in rows]].mean() for m, x in values.items()}
        for area in ("full", "boundary", "core"):
            trace["pooled_" + area] = db(*np.sum([v["sse"][area] for v in terms], axis=0))
        sums = np.zeros(4)
        for r, item in zip(rows, terms, strict=True):
            k = r["code"]
            tag = condition(r, method)
            branch = files[k]["clip" if tag == "original" else tag]
            count = np.sum([f["before" if tag == "original" else "after"] for f in branch["weights"]], axis=0)
            sums += count
            if r["active"]:
                notes = dict(
                    item["mean"],
                    near_boundary=db(*item["sse"]["boundary"]),
                    weighted=db(*count[:2]),
                    fd13_14=item["pair_fd"][12],
                    peak=float(max(item["pair_fd"])),
                    peak_pair=1 + int(np.argmax(item["pair_fd"])),
                )
                details.setdefault(k, {})[method] = notes
        trace["visible"] = db(*sums[:2])
        trace["visible_rm"] = sums[3] / sums[2]
        if method != "original":
            trace["paired"] = {
                field: paired(t, tracks[field], tol=1e-7, bootstrap=True) for field, t in values.items()
            }
        else:
            tracks = values
        out[method] = trace
    frozen = read(root / "lens-scores/synth/summary.json")
    for m in ("clip", "relative"):
        for k in FIELDS + ("visible", "visible_rm", "pooled_full", "pooled_boundary", "pooled_core"):
            np.testing.assert_allclose(out[m][k], frozen[m][p]["all"]["after"][k], rtol=1.0e-6)
    return dict(clips=len(rows), summary=out, triggered=details)


def moving(root, rows, p):
    data = read(root / "native/lens/scores/summary.json")[p]["clips"]
    changes = {}
    selected = {}
    for lens in ("hold", "pull"):
        changes[lens] = {}
        for m in ARMS:
            per = []
            for r in rows:
                name = r["code"]
                active = condition(r, m)
                tag = "base" if active == "original" else active
                d = data[name][lens][tag]
                per.append(d["clip_db"])
                if r["active"]:
                    selected.setdefault(name, {}).setdefault(lens, {})[m] = {
                        k: d[k] for k in ("clip_db", "band", "body", "exchange")
                    }
            changes[lens][m] = dict(average=np.mean(per))
            if m == "original":
                base = per
            else:
                changes[lens][m]["delta"] = paired(per, base, tol=1.0e-7, bootstrap=True)
    return dict(clips=len(rows), summary=changes, triggered=selected)


def live(root, rows, p):
    stats = {}
    for r in rows:
        if not r["active"]:
            continue
        code = r["code"]
        a = read(root / f"real-scores/{r['group']}/{code}/{p}.json")
        results = {"iou": np.mean(a["iou"])}
        for lens in ("hold", "pull"):
            results[lens] = {}
            for method in ARMS:
                k = condition(r, method)
                key = ("base" if k == "original" else k) + "_" + lens
                results[lens][method] = {
                    region + "_" + v: a["areas"][region][key][v]
                    for region in ("boundary", "exterior", "core")
                    for v in ("texture", "change")
                }
        stats[code] = results
    return dict(clips=len(rows), triggered=stats)


def summary(root):
    rows = [read(f) for f in sorted((root / "camera").glob("*/*/*.json"))]
    if len(rows) != 324 or len({(q["code"], q["prior"]) for q in rows}) != 324:
        raise ValueError("Missing pair")
    markers = list((root / "lens").glob("*/*/ready.json")) + list((root / "native/lens").glob("*/done.json"))
    flags = [read(x) for x in markers]
    done = {(r["clip"], p): item["mode"] for r in flags for p, item in r["info"].items()}
    if {k for k in done} != {(r["code"], r["prior"]) for r in rows if r["active"]}:
        raise ValueError("Incomplete replay")
    for r in rows:
        r["strict"] = r["active"] and dominates(r["original"], r["relative"])
        if r["active"]:
            assert (done[r["code"], r["prior"]] == "relative") == r["strict"]
    total = sum(f["checks"] for f in flags)
    assert total == len(done) * 75 and not any(f["pin_max"] for f in flags)
    marks = []
    for r in rows:
        if not r["active"]:
            continue
        base = {k: r[k] for k in ("code", "prior", "group", "invalid", "gap", "strict")}
        for k in ("original", "clip", "relative"):
            base[k] = {field: r[k][field] for field in COST}
        marks.append(base)
    out = {}
    for p in ("vda", "dpL"):
        sub = [r for r in rows if r["prior"] == p]
        out[p] = dict(
            synthetic=synth(root, [r for r in sub if r["group"] == "synth"], p),
            dynamic=moving(root, [r for r in sub if r["group"] == "dynamic"], p),
            real=live(root, [r for r in sub if r["group"] in ("real", "extra")], p),
        )
    return dict(
        id="route3-relative-gap-2026-12-23",
        protocol=dict(
            objective="Optical fallback when tracked disparity minus global far disparity falls below one quantization step.",
            scope="48 A focus pulls and 24 dynamic clips with optical GT. 90 DAVIS hypothetically reframed to 8 px focus pulls, outside the official fixed strength benchmark.",
            camera="1280x720 controls, 1024x576 RGB8, 25 frames, 32 pupil samples. Original Query. Different profile may affect near decisions.",
            clip="constant median of original per-frame intervals with tracked recentring, inside the trigger set",
            relative="constant median of positive disparity differences from untracked points to the subject in the SAME frame, pooled across time, inside the trigger set",
            guard="Post-hoc after checking input metrics, before scored replays. From relative retain only triggers where focus_cost, clip_fraction and largest_step do not worsen, and at least one strictly improves.",
            cost="clip_fraction counts 0 or 255. largest_step is max over adjacent mean absolute differences of sensor control, expressed in output px. focus_cost on eroded track in 720p pixels.",
            statistics="Paired by clip, seed 1220, 10,000 draws, repeated input videos do not count as extra samples.",
            independent=False,
        ),
        controls=len(rows),
        changed=len(done),
        guarded=sum(r["strict"] for r in rows),
        checks=total,
        pin_max=0,
        baseline_max=max(f["reference_max"] or 0 for f in flags),
        camera=marks,
        results=out,
        findings=[
            "A common gain resolves the DP2 L temporal outlier on take-19 but does not reliably improve spatial accuracy.",
            "Fixed positive gaps fail on changing-order cases. The stricter rule protects these examples but still loses on take-14.",
            "Retain as diagnostics. No automatic change to the video inference default.",
        ],
        paths=[
            "outputs/route3-relative-gap-2026-12-23/",
            "relative/index.html",
            "scripts/route3_ff_query/relative_replay.py",
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--record", type=Path)
    args = p.parse_args()
    publish(summary(args.root), args.record)
