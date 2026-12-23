"""Separate conditional static, sparse movie and full-sequence tests of video Query training."""

import argparse
from pathlib import Path

import numpy as np

from .angular_summary import cohort
from .motion_variants import PRIORS, TIMES
from .static_width_summary import publish
from .stats import compare_sse, db, paired, read

MOVES = ("proxy", "mixed", "rgb", "paired")
TAGS = ("video", "no_reader", "fixed_axes", "aligned_tent", *MOVES)
METRICS = (
    "VEPI_public_mp4",
    "VEPI_png",
    "boundary_change",
    "core_texture",
    "exterior_texture",
    "exterior_change",
)


def analyze_probe(root):
    raw = read(root / "video-probe/all/scores.json")
    markers = [read(root / f"video-probe/all/take-{j:02}/ready.json") for j in range(48)]
    outcome = dict(
        zero_max=max(z["zero_max"] for z in markers),
        zero_tests=sum(z["checks"] for z in markers),
        archive_max=max(z["maximum_vs_archive"] for z in markers),
    )
    for p, table in raw.items():
        assert len(table) == 48
        metrics = {}
        for k in ("full", "ob", "weighted", "unobserved"):
            study = {}
            data = {m: np.stack([row[m][k] for row in table]) for m in ("base", *MOVES)}
            for key, v in data.items():
                n, sse = v.sum(0)
                entry = dict(pooled=db(n, sse), scenes=[db(*pt) for pt in v])
                if key != "base":
                    entry["vs_base"] = compare_sse(v, data["base"])
                if key in ("paired", "rgb"):
                    entry["vs_mixed"] = compare_sse(v, data["mixed"])
                study[key] = entry
            metrics[k] = study
        outcome[p] = metrics
    return outcome


def internal(root, split):
    names = read(split)["validation"]
    pairs = [(k, "video") for k in TAGS if k != "video"] + [
        ("mixed", "proxy"),
        ("rgb", "mixed"),
        ("paired", "mixed"),
    ]
    return cohort(root, names, 1217, TAGS, pairs)


def training(root):
    info = {}
    seed = None
    plan = None
    for m in MOVES:
        home = root / "motion" / m
        cfg = read(home / "config.json")
        if not seed:
            seed = cfg["seed"]
        assert cfg["seed"] == seed and cfg["params"] == 79191 and cfg["steps"] == 2640
        if m != "proxy":
            current = np.load(home / "plan.npy")
            assert current.shape == (1320, 10)
            assert len(set(current[:, 0])) == 264 and np.max(np.bincount(current[:, 0])) == 5
            if plan is not None:
                np.testing.assert_array_equal(plan, current)
            plan = current
        info[m] = dict(
            **read(home / "complete.json"),
            **{
                n: cfg[n]
                for n in ("params", "steps", "seed", "lr", "training_scenes", "ignored", "rgb", "coverage")
            },
        )
    return info


def detail(root, group):
    markers = list(
        (root / ("native/reader" if group == "dynamic" else "reader/" + group)).glob(
            "*/done.json" if group == "dynamic" else "*/ready.json"
        )
    )
    metadata = [read(z) for z in markers]
    if not metadata:
        raise ValueError(group)
    methods = metadata[0]["arms"]
    if any(x["arms"] != methods or x["frames"] != 25 for x in metadata):
        raise ValueError("Unexpected replay")
    return dict(
        clips=len(markers),
        pin_max=max(x["pin_max"] for x in metadata),
        centers=sum(x["checks"] for x in metadata),
        baseline_max=max(x["reference_max"] for x in metadata),
        arms=methods,
        baseline_nonidentical=sorted(x["clip"] for x in metadata if x["reference_max"]),
    )


def synthetic(root, overall):
    stats = detail(root, "synth")
    anchors = read(overall / "synthetic-clips.json")
    refs = read(overall / "synthetic.json")
    folder = root / "reader-scores/synth"
    data = read(folder / "summary.json")
    assert stats["clips"] == 48
    rows = [read(folder / f"take-{j:02}.json") for j in range(48)]
    for p in PRIORS:
        stats[p] = {}
        media = anchors[p]
        for j, (old, q) in enumerate(zip(media, rows, strict=True)):
            if old["code"] != q["paired"]["code"] or old["code"] != f"take-{j:02}":
                raise ValueError("Unmatched synth order")
            np.testing.assert_allclose(
                old["scores"]["step"]["PSNR"], q["paired"][p]["before"]["mean"]["PSNR"], rtol=0, atol=1.0e-6
            )
        stats[p]["atb"] = refs[p]["scores"]["ATB"]
        for m in stats["arms"]:
            d = data[m][p]
            seq = [r[m][p] for r in rows]
            val = {k: {z: d[k][z] for z in ("before", "after")} for k in ("all", "front", "other")}
            per_clip = {}
            for field in ("PSNR", "SSIM", "LPIPS", "FD", "RM"):
                diffs = np.array([v["after"]["mean"][field] - v["before"]["mean"][field] for v in seq])
                c = paired(diffs, 0.0, tol=1.0e-7, bootstrap=True)
                np.testing.assert_allclose(
                    c["mean"], d["all"]["after"][field] - d["all"]["before"][field], atol=1.0e-6
                )
                per_clip[field] = dict(changes=diffs.tolist(), **c)
            paired_zones = {
                key: d["all"]["after_minus_before"][key]
                for key in ("pooled_boundary", "visible", "visible_other22")
            }
            against = {}
            without = {}
            for key in ("PSNR", "SSIM", "LPIPS", "RM", "FD"):
                current = np.array([q["after"]["mean"][key] for q in seq])
                prior = np.array([q["before"]["mean"][key] for q in seq])
                ref = np.array([v["scores"]["ATB"][key] for v in media])
                np.testing.assert_allclose(ref.mean(), stats[p]["atb"][key], rtol=1.0e-6)
                against[key] = paired(current, ref, tol=1.0e-7, bootstrap=True)
                without[key] = {
                    k: dict(previous=prior[ix].mean(), candidate=current[ix].mean(), atb=ref[ix].mean())
                    for k, ix in (
                        ("no19", np.arange(len(seq)) != 19),
                        ("exact", np.array([v["code"] not in stats["baseline_nonidentical"] for v in media])),
                    )
                }
            for key in ("full", "boundary", "visible"):
                current = np.array(
                    [
                        q["after"]["sse"][key]
                        if key != "visible"
                        else np.sum([f["after"][:2] for f in q["weights"]], 0)
                        for q in seq
                    ]
                )
                ref = np.array([v["scores"]["ATB"]["support"][key] for v in media])
                against["pooled_" + key] = compare_sse(current, ref)
            stats[p][m] = dict(
                groups=val,
                per_clip=per_clip,
                paired_zones=paired_zones,
                against_atb=against,
                sensitivity=without,
            )

        def pooled(tag, indices):
            return np.stack(
                [np.sum([r[tag][p]["weights"][j]["after"][:2] for j in indices], 0) for r in rows]
            )

        stats[p]["extra"] = dict()
        for tag, ix in (
            ("visible", range(25)),
            ("visible_other22", [j for j in range(25) if j not in TIMES]),
        ):
            stats[p]["extra"][tag] = compare_sse(pooled("paired", ix), pooled("mixed", ix))
        for metric in ("PSNR", "SSIM", "RM", "FD", "LPIPS"):
            delta = [
                r["paired"][p]["after"]["mean"][metric] - r["mixed"][p]["after"]["mean"][metric] for r in rows
            ]
            stats[p]["extra"][metric] = paired(delta, 0.0, tol=1.0e-7, bootstrap=True)
    return stats


def dynamic(root):
    stats = detail(root, "dynamic")
    if stats["clips"] != 24:
        raise ValueError("Missing pairs")
    data = read(root / "native/reader/scores/summary.json")
    for p in PRIORS:
        stats[p] = {}
        for m in stats["arms"]:
            stats[p][m] = {}
            for lens in ("hold", "pull"):
                cases = data[p]["clips"]
                delta = [cases[k][lens][m]["difference"] for k in sorted(cases)]
                entry = {"delta": delta, "paired": paired(delta, 0.0, tol=1.0e-7, bootstrap=True)}
                for key in ("all", "swap", "behind", "stagger", "tracked"):
                    subset = data[p][key][lens]
                    entry[key] = dict(before=subset["base"], after=subset[m])
                stats[p][m][lens] = entry
        stats[p]["extra"] = {
            lens: paired(
                stats[p]["paired"][lens]["delta"],
                stats[p]["mixed"][lens]["delta"],
                tol=1.0e-7,
                bootstrap=True,
            )
            for lens in ("hold", "pull")
        }
    return stats


def real(root, source):
    counts = {name: detail(root, name) for name in ("extra", "real")}
    if counts["extra"]["clips"] != 40 or counts["real"]["clips"] != 50:
        raise ValueError("Incomplete real-video transfer")
    benchmark = read(source)
    names = benchmark["videos"]
    if list(METRICS) != benchmark["protocol"]["scoring"]["fields"]:
        raise ValueError("Unmatched ATB columns")
    out = {"order": [q["id"] for q in names], "checks": counts}
    for p in PRIORS:
        cases = []
        for k in names:
            group = "extra" if k["set"] == "extra" else "real"
            cases.append(read(root / f"reader-scores/{group}/{p}" / (k["id"] + ".json"))["arms"])
        row = {}
        catalog = benchmark["priors"][p]["clips"]
        for m in counts["extra"]["arms"]:
            details = {}
            for field in METRICS:
                pair = np.array([[z["base"][field], z[m][field]] for z in cases])
                index = METRICS.index(field)
                np.testing.assert_allclose(
                    pair[:, 0], [t["base"][index] for t in catalog], atol=1.0e-7, rtol=1.0e-7
                )
                atb = np.array([t["atb"][index] for t in catalog])
                val = {}
                for group, condition in (
                    ("all", lambda t: True),
                    ("old", lambda t: t["set"] == "original"),
                    ("new", lambda t: t["set"] == "extra"),
                    ("single", lambda t: t["ids"] == 1),
                    ("multiple", lambda t: t["ids"] > 1),
                ):
                    sel = [condition(j) for j in names]
                    a, b = pair[sel].T
                    val[group] = dict(
                        base=a.mean(), candidate=b.mean(), paired=paired(b, a, tol=1.0e-7, bootstrap=True)
                    )
                    val[group]["atb"] = atb[sel].mean()
                    if group == "all" or field in (METRICS[0], METRICS[2]):
                        val[group]["against_atb"] = paired(b, atb[sel], tol=1.0e-7, bootstrap=True)
                if field in (METRICS[0], METRICS[2]):
                    val["delta"] = (pair[:, 1] - pair[:, 0]).tolist()
                details[field] = val
            row[m] = details
        row["extra"] = {
            field: paired(
                [k["paired"][field] for k in cases],
                [k["mixed"][field] for k in cases],
                tol=1.0e-7,
                bootstrap=True,
            )
            for field in METRICS
        }
        out[p] = row
    return out


def performance(root, overall):
    reference = read(overall / "route3-overall-2026-12-22.json")
    device = reference["speed"]["device"]
    sample = ("goat", "dog", "blackswan", "libby")
    output = dict(
        device=device,
        source="route3-overall-2026-12-22",
        arms={},
        clips=sample,
        protocol="Given controls. Load 25 JPEG frames and prepare, return RGB8 host results at 1024x576 including post scan. Exclude model loads, depth, masks, encoding. One warmup, two measured passes, reverse order, one GPU.",
        baseline_ATB="Archived W4/O2/D2 on same card and four clips, same timing boundary. Not retimed.",
        parameters=reference["parameters"]["by_network"],
        native=reference["parameters"]["native"],
        with_flow=reference["parameters"]["with_flow"],
        rgb_multiple=reference["parameters"]["rgb_multiple"],
    )
    times = {}
    for method in ("base", "mixed", "paired"):
        cases = [
            read(root / "timing" / f"{method}-{k}-{p}-{j}.json")
            for k in sample
            for p in PRIORS
            for j in (0, 1)
        ]
        if any(
            f["frames"] != 25 or f["arm"] != method or [f["gpu"], f["device"]] != device or f["posts"] != 0
            for f in cases
        ):
            raise ValueError("Timing conditions differ")
        for f in cases:
            for module, n in f["parameters"].items():
                assert output["parameters"][module] == n
        rates = {}
        for k in ("both", *PRIORS):
            seq = [row for row in cases if k == "both" or row["prior"] == k]
            timing = {
                name: np.mean([r[name] for r in seq]) for name in ("load_s", "core_s", "post_s", "total_s")
            }
            timing.update(
                {name: max(r[name] for r in seq) for name in ("allocated_gib", "reserved_gib", "sampled_gib")}
            )
            timing.update(
                n=len(seq),
                fps=25.0 / timing["total_s"],
                stdev=np.std([r["total_s"] for r in seq]),
                median=np.median([r["total_s"] for r in seq]),
                replay_max=max(r["replay"]["maximum"] for r in seq),
            )
            rates[k] = timing
        times[method] = np.stack([r["total_s"] for r in cases]).reshape(4, 4).mean(1)
        rates["seconds_by_video"] = times[method].tolist()
        rates["paired_seconds_vs_base"] = paired(times[method], times["base"], tol=1e-6)
        output["arms"][method] = rates
    output["archived_atb"] = {p: reference["speed"]["cost"][p]["ATB"] for p in PRIORS}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "split", "benchmark", "overall"):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    data = dict(
        id="route3-video-rays-2026-12-23",
        protocol=dict(
            original="models/ours/query/portable/motion.pt",
            directions="ExposureQuery only, identical input plate, evidence bank, control, existing edge repair and trigger. No static encoder swap.",
            proxy="A only. Other arms alternate A and B for 2640 steps. Equal A crop sequence on odd steps. Same B sequence on even steps.",
            mixed="Additional B integrated color and central geometry labels.",
            rgb="Mixed + paired per-aperture color.",
            paired="RGB + relative foreground error per aperture location.",
            hold="30 B training-split held-out cameras, one static target, controls calibrated to the tracked span, no extra motion occluder.",
            probe="Frames 3/13/23 from 48 synthetic development clips before separate depth steps. Not used for the official scores.",
            testing="48 synthetic focus pulls, changing order and real user clips use complete 25-frame camera and depth-step replay.",
            independent=False,
            statistics="Video-level difference. 10000 bootstrap samples, seed 1220.",
        ),
        fit=training(args.root),
        static=internal(args.root, args.split),
        probe=analyze_probe(args.root),
        synthetic=synthetic(args.root, args.overall),
        dynamic=dynamic(args.root),
        real=real(args.root, args.benchmark),
        artifacts=[
            "outputs/route3-angular-rgb-2026-12-23/",
            "reader/index.html",
            "scripts/route3_ff_query/angular_video_fit.py",
            "scripts/route3_ff_query/angular_video_replay.py",
            "scripts/route3_ff_query/angular_video_real_score.py",
        ],
    )
    data["notes"] = [
        "Every official result uses the entire 25 frames. Raw and relative-gain experiments are separate.",
        "All first-window DAVIS tracks are paired. A first-window or a new prior does not define an additional independent scene.",
        "Two clips, take-03 and lab-coat, differed by at most 1 RGB8 unit in the reproduced baseline. The reference table retained archived scores.",
        "Mixed is the better default candidate for inspecting temporal edges. Both candidates are opt-in.",
        "The additional per-ray losses contribute less than 0.002 dB of weighted gain on 48 focus pulls vs mixed. They slightly improve real VEPI while increasing average temporal residual vs mixed.",
    ]
    data["artifacts"] += [
        "reader/cases.html",
        "models/ours/query/rays-20261224/{mixed,paired}",
        "scripts/route3_ff_query/angular_bundle.py",
    ]
    if args.timing:
        data["speed"] = performance(args.root, args.overall)
    publish(data, args.record)


if __name__ == "__main__":
    main()
