"""Paired local-surface analysis. Only per-clip and coarser data leave outputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from .motion_variants import PRIORS
from .signed_report import pair
from .stats import read

DATE = "2026-12-23"
TABLE = "route3-local-surfaces-" + DATE
CANDIDATES = ("base", "color", "geom", "live", "front")
ABLATIONS = {
    "base": ("ordered", "base"),
    "full": ("joint", "adaptive"),
    "temporal": ("order_temporal_role", "adaptive"),
    "first": ("insert", "adaptive"),
    "depth": ("paired", "adaptive"),
    "vacant": ("vacant", "adaptive"),
    "guarded": ("vacant", "clear"),
    "research": ("ordered", "clear"),
    **{k: ("deploy", k) for k in CANDIDATES[1:]},
}
OLD = {
    "base": ("ordered", "base"),
    "full": ("transfer", "native"),
    "external": ("transfer", "measured"),
    "first": ("insert", "insert"),
    "depth": ("paired", "insert"),
    "vacant": ("vacant", "insert"),
    "guarded": ("vacant", "clear"),
    "research": ("ordered", "clear"),
    **{k: ("deploy", k) for k in CANDIDATES[1:]},
}


def pairing(data):
    comparisons = {}
    for a, b in (
        ("color", "base"),
        ("geom", "base"),
        ("live", "base"),
        ("live", "color"),
        ("live", "geom"),
        ("front", "base"),
        ("front", "color"),
        ("front", "live"),
        ("live", "research"),
    ):
        comparisons[a + "-" + b] = pair(data[a], data[b])
    interaction = np.subtract(data["live"], data["color"]) - np.subtract(data["geom"], data["base"])
    comparisons["interaction"] = pair(interaction, np.zeros_like(interaction))
    return comparisons


def dynamic(root, dev):
    keys = [v["code"] for v in read(dev / "plan.json")]
    assert len(keys) == len(set(keys)) == 24
    cfg = {k: read(root / f"native/{k}/scores/summary.json") for k in set(a for a, b in ABLATIONS.values())}
    result = {"clips": keys}
    for p in PRIORS:
        result[p] = {}
        for mode in ("hold", "pull"):
            grouped = {}
            by_clip = {}
            for name, (source, k) in ABLATIONS.items():
                data = cfg[source][p]
                assert set(keys) == set(data["clips"])
                for g in ("all", "swap", "behind", "stagger"):
                    chosen = data[g][mode][k]
                    grouped.setdefault(g, {})[name] = {
                        m: chosen[m]
                        for m in (
                            "clip_db",
                            "full",
                            "intersection",
                            "exchange",
                            "body",
                            "pole",
                            "front",
                            "rear",
                        )
                    }
                by_clip[name] = [data["clips"][q][mode][k]["clip_db"] for q in keys]
                np.testing.assert_allclose(grouped["all"][name]["clip_db"], np.mean(by_clip[name]))
                np.testing.assert_allclose(
                    [data["clips"][q][mode]["base"]["clip_db"] for q in keys], by_clip["base"], atol=1e-6
                )
            result[p][mode] = dict(aggregate=grouped, by_clip=by_clip, paired=pairing(by_clip))
    return result


def transfer(root, historical):
    scores = {s: read(root / f"{s}-scores/synth/summary.json") for s, a in OLD.values()}
    clips = sorted(f.stem for f in (root / "deploy-scores/real").glob("*.json"))
    ids = [f"take-{j:02}" for j in range(48)]
    assert len(clips) == len(set(clips)) == 50
    real_rows = {s: [read(root / f"{s}-scores/real/{k}.json") for k in clips] for s in scores}
    static_rows = {s: [read(root / f"{s}-scores/synth/{k}.json") for k in ids] for s in scores}
    static = dict(clips=ids)
    real = dict(clips=clips)
    for p in PRIORS:
        groups = {}
        by_clip = {}
        video = {}
        vals = {}
        temporal = {}
        for name, (s, k) in OLD.items():
            base = name == "base"
            method = "clear" if base else k
            side = "before" if base else "after"
            for tag in ("all", "front", "other"):
                groups.setdefault(tag, {})[name] = scores[s][method][p][tag][side]
            by_clip[name] = [c[method][p][side]["mean"]["PSNR"] for c in static_rows[s]]
            np.testing.assert_allclose(np.mean(by_clip[name]), groups["all"][name]["PSNR"], atol=1.0e-6)
            np.testing.assert_allclose(
                [r[method][p]["before"]["mean"]["PSNR"] for r in static_rows[s]], by_clip["base"], atol=1.0e-6
            )
            v = real_rows[s]
            for code, r in zip(clips, v, strict=True):
                if "base" in vals:
                    baseline = real_rows["ordered"][clips.index(code)][p]["base"]["VEPI_public_mp4"]
                    np.testing.assert_allclose(r[p]["base"]["VEPI_public_mp4"], baseline, atol=1.0e-7)
            video[name] = {m: np.mean([r[p][k][m] for r in v]).item() for m in v[0][p][k]}
            vals[name] = [r[p][k]["VEPI_public_mp4"] for r in v]
            if name in CANDIDATES:
                temporal[name] = [r[p][k]["boundary_change"] for r in v]
        np.testing.assert_allclose(
            groups["all"]["base"]["PSNR"], historical["synthetic"][p]["scores"]["step"]["PSNR"]
        )
        np.testing.assert_allclose(
            video["base"]["VEPI_public_mp4"],
            historical["real"][p]["all"]["scores"]["latest"]["VEPI_public_mp4"],
            atol=1e-7,
        )
        old = historical["synthetic"][p]["scores"]["ATB"]
        groups["all"]["atb"] = {
            k: old[k.removeprefix("pooled_").replace("visible_rm", "visible_RM")]
            for k in groups["all"]["base"]
        }
        video["atb"] = historical["real"][p]["all"]["scores"]["ATB"]
        static[p] = dict(aggregate=groups, by_clip=by_clip, paired=pairing(by_clip))
        real[p] = dict(
            aggregate=video,
            by_clip=vals,
            paired=pairing(vals),
            boundary_time={k: pair(v, temporal["base"]) for k, v in temporal.items() if k != "base"},
        )
    return static, real


def validation(root):
    result = {}
    for domain, count in (("real", 50), ("synth", 48), ("dynamic", 24)):
        dyn = domain == "dynamic"
        path = root / ("native/deploy" if dyn else "deploy/" + domain)
        suffix = "done" if dyn else "ready"
        markers = [read(f) for f in sorted(path.glob("*/" + suffix + ".json"))]
        assert len(markers) == count and len(set(v["clip"] for v in markers)) == count
        assert all(v["n"] == 25 and v["pupil"] == 32 and v["mode"] == "deployed" for v in markers)
        assert all(v["pin_max"] <= 1 and set(v["arms"]) == set(CANDIDATES[1:]) for v in markers)
        checks = [m["comparison"] for m in markers]
        total = count * 2 * 25 * 1024 * 576 * 3 * (2 if dyn else 1)
        result[domain] = dict(
            clips=count,
            closed_checks=sum(c["pins"] for c in checks),
            closed_max=max(c["pin_max"] for c in checks),
            deploy_vs_research=dict(
                channels=total,
                max_checked=max(c["worst"] for c in checks),
                sum_checked=sum(c["sum"] for c in checks),
                over_one_checked=sum(c["above_one"] for c in checks),
            ),
            by_prior={
                p: dict(
                    active={k: sum(v["active"][p][k] for v in markers) for k in ("color", "full", "front")},
                    changed={k: sum(v["changes"][p][k] for v in markers) for k in CANDIDATES[1:]},
                    clips_changed={k: sum(v["changes"][p][k] > 0 for v in markers) for k in CANDIDATES[1:]},
                )
                for p in PRIORS
            },
        )
    return result


def timing(root, old):
    folder = root / "cost/ordered"
    rows = [read(f) for f in (folder / "timing").glob("*.json")]
    ops = [read(f) for f in (folder / "operators").glob("*.json")]
    assert len(rows) == 40 and len(ops) == 6
    assert {(r["gpu"], r["device"]) for r in rows + ops} == {tuple(old["speed"]["device"])}
    assert all(
        r["frames"] == 25
        and r["same_support"]
        and r["control_hw"] == [720, 1280]
        and r["produced_hw"] == [576, 1024]
        for r in rows
    )
    samples = {s["arm"]: s["registered"] for s in ops}
    added = sum(samples["compact"][k] for k in ("order", "surface"))
    params = dict(
        added=added,
        networks=samples["compact"],
        totals={
            arm: dict(
                ours=sum(d.values()) - d["raft"],
                with_flow=sum(d.values()),
                rgb={
                    p: n + (added if arm == "compact" else 0)
                    for p, n in old["parameters"]["rgb_multiple"].items()
                },
            )
            for arm, d in samples.items()
        },
    )
    assert added == 720457 and params["totals"]["base"]["ours"] == old["parameters"]["native"]
    cost = dict()
    for case in ("ordinary", "slalom"):
        index = {}
        by_arm = {}
        for arm in ("base", "compact"):
            batch = sorted(
                (r for r in rows if r["arm"] == arm and (r["clip"] == "dog-agility") == (case == "slalom")),
                key=lambda r: (r["clip"], r["prior"], r["repeat"]),
            )
            ids = [(r["clip"], r["prior"], r["repeat"]) for r in batch]
            assert len(ids) == len(set(ids)) == (4 if case == "slalom" else 16)
            if index:
                assert index["base"] == ids
            index[arm] = ids

            def series(k):
                return np.array([r[k] for r in batch])

            seconds = series("total_s")
            by_arm[arm] = dict(
                n=len(batch),
                seconds=seconds.mean().item(),
                sd=seconds.std(ddof=1).item(),
                fps=25 / seconds.mean(),
                core25=series("core_s").mean().item(),
                base25=series("base_s").mean().item(),
                per_frame_ms=series("base_s").mean() * 40,
                scan_s=series("scan_s").mean().item(),
                input_s=series("input_s").mean().item(),
                peaks={k: float(max(series(k))) for k in ("allocated", "reserved", "sampled")},
                active_frames=int(sum(series("active_frames"))),
                max_vs_research=max(r["vs_archive"]["maximum"] for r in batch),
                mean_vs_research=np.mean([r["vs_archive"]["mean"] for r in batch]).item(),
            )
        cost[case] = by_arm
    cost["atb_archived"] = old["speed"]["cost"]["both"]["ATB"]
    op = {
        f"{u['arm']}-{u['clip']}": {
            k: u[k]
            for k in ("prior", "covered_gflops_per_frame", "full_gflops", "active_unique", "active_frames")
        }
        for u in ops
    }
    compact = read(root / "culling/summary.json")
    assert len(compact["rows"]) == 11 and max(v["max_delta"] for v in compact["rows"]) == 0
    verified = [read(f) for f in sorted((folder / "verified").glob("*.json"))]
    assert len(verified) == 10 and all(r["matched_support"] for r in verified)
    return dict(
        device=old["speed"]["device"],
        input_hw=sorted(set(tuple(v["raw_hw"]) for v in rows)),
        verified_against_scores=dict(
            frames=sum(r["frames"] for r in verified),
            max=max(r["maximum"] for r in verified),
            changed=sum(r["changed"] for r in verified),
        ),
        boundary="Warm. JPEG to CPU RGB8. Includes motion, optical rendering, depth-step correction, post scan. Excludes depth, tracking, weight loading, verification and output encoding.",
        params=params,
        cost=cost,
        partial_operations=op,
        sparse=dict(
            device=compact["device"],
            samples=len(compact["rows"]) * compact["samples_per_clip"],
            max_delta=0,
            representative=compact["rows"][:3],
        ),
        predicate={
            f.stem: {k: v[k] for k in ("hw_worst", "hw_mae", "context_max")}
            | dict(dense_worst=v["live"]["dense_worst"])
            for f in sorted((folder / "matched").glob("*.json"))
            for v in [read(f)]
        },
    )


def additional(root):
    gauge = read(root / "strength/summary.json")
    pairs = {r["clip"]: r["conditions"] for r in gauge["by_clip"]}
    check = read(root / "order_check/summary.json")
    f = read(root / "order_check/27.json")
    return dict(
        optics=dict(
            unit=gauge["screen_strength"],
            parameters=gauge["protocols"],
            dp_larger=sum(
                x["fixed"]["median_radius"][1] > x["fixed"]["median_radius"][0] for x in pairs.values()
            ),
            clips={
                k: {mode: {t: cells[t] for t in ("mae", "median_radius")} for mode, cells in pairs[k].items()}
                for k in ("goat", "libby", "dog", "dog-agility", "blackswan")
            },
        ),
        conflict=dict(
            clip="libby",
            samples=8,
            definition="Both attenuated weights > .01 and disparity inversion > .01. Off-axis values are moments of the projected layers. They are not measured scene depths.",
            by_arm={
                k: dict(
                    count27_center=f[k]["center"]["count"],
                    count27_hold=f[k]["hold"]["count"],
                    **{m: v["count"] / v["samples"] for m, v in row.items()},
                )
                for k, row in check.items()
            },
        ),
    )


def collect(args):
    old = read(args.previous)
    d = dynamic(args.root, args.dev)
    s, r = transfer(args.root, old)
    return dict(
        id=TABLE,
        source_revision="d069414",
        date=DATE,
        protocol=dict(
            inputs=[1280, 720],
            render=[1024, 576],
            real_source="DAVIS, first 25, precomputed inputs, matched automatic tracking",
            note="Same priors per clip, 32 aperture rays. Real cases have no optical reference. Subject edge fidelity is not bokeh accuracy.",
            priors=list(PRIORS),
            sequences=dict(changing=24, earlier=48, real=50),
            frames_per_sequence=25,
            independent_test_used=False,
            statistic="Video mean, one data point per clip. Dynamic: frame SSE pooled inside each clip. Earlier synthetic: existing clip mean. Pooled mask scores use SSE and support.",
            pairing="8,000 paired clip bootstrap draws, seed 1223. Fixed checkpoint. Tie tolerance 1e-7.",
            calibration="Synthetic pulls use their archived per-frame camera. DAVIS uses nominal K=16, controls 1280x720. The end-user long video instead uses a calibrated focal range and a different window.",
            arms=dict(
                base="Frozen motion GS, Query, guard and step correction. Real repeated-post scan active on dog-agility.",
                color="Base plus a two-material boundary decomposition away from the subject. Shared central RGB, geometry proposal and eligibility unchanged. Coverage can change.",
                geom="New ordered layers alone, original color decomposition retained before the insert.",
                live="Color decomposition, then add surfaces. Same exported-geometry path as local with guard ordered, culling on.",
                front="As live, accept a connected region only if >50% of its auxiliary visible mass is jointly supported in front by the model and the prior (>0.5 px nominal gap).",
                research="Earlier training-oriented renderer with measured support and frozen fallback. Kept for provenance.",
                full="Unconditional learned four-layer model with single background plane. No temporal order module.",
                temporal="Four-layer network with clip-level order correction on the dynamic suite only.",
                first="First conditional insertion. Replaced even already modeled occluders.",
                depth="Additional support from depth transects on both sides.",
                vacant="Also reject already explained regions.",
                guarded="Vacant plus color repair, before the final signed depth guard.",
                external="Whole-frame model retaining variable exterior depth.",
                atb="Earlier matched ATB baseline. Not on changing order clips.",
            ),
        ),
        dynamic=d,
        earlier=s,
        real=r,
        validation=validation(args.root),
        efficiency=timing(args.root, old),
        diagnostics=additional(args.root),
        analysis=read(args.conclusions),
        artifacts=dict(
            output="outputs/" + args.root.name,
            source="scripts/route3_ff_query/surface_replay.py",
            summary="局部增层复核.md",
            website="/dec23/index.html",
            scope="/surfaces/index.html",
            first="/protect/index.html",
            lens="/surface/index.html",
            reel="/surface-run/index.html",
            earlier_record=args.previous.name,
            weights="models/ours/query/surfaces-20261223",
            model_export="scripts/route3_ff_query/signed_export.py",
        ),
    )


def rounded(v):
    if isinstance(v, dict):
        return {k: rounded(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [rounded(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return round(float(v), 10)
    if isinstance(v, np.integer):
        return int(v)
    return v


def once(path, text):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.is_file() and path.read_text() == text:
        return
    with path.open("x", encoding="utf-8") as f:
        f.write(text)


def publish(data, record, site):
    packed = json.dumps(rounded(data), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    assert len(packed.encode("utf8")) + 1 <= 300000 and "</script" not in packed.lower()
    if record is not None:
        once(record, packed + "\n")
    if site is not None:
        template = Path(__file__).with_suffix(".html").read_text()
        once(site / "index.html", template.replace("__RESULTS__", packed))
    print("Bytes", len(packed.encode("utf8")) + 1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dev", "conclusions", "previous", "record", "site"):
        cli.add_argument("--" + k, type=Path)
    args = cli.parse_args()
    if not args.root and args.record:
        data = read(args.record)
    else:
        data = collect(args)
    publish(data, args.record, args.site)
