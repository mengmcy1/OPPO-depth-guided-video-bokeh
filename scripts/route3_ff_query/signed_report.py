"""Compact, reproducible synthesis of the matched geometry and readout experiments."""

import argparse
import json
from pathlib import Path

import numpy as np

from .motion_variants import PRIORS
from .stats import read

METHODS = {
    "joint": "adaptive",
    "geometry": "adaptive",
    "tent": "push_gated",
    "withoutq": "adaptive",
    "flat": "flat",
    "order_temporal": "adaptive",
    "order_temporal_role": "adaptive",
}


def pair(x, y):
    v = np.asarray(x, dtype="d") - np.asarray(y, dtype="d")
    if v.ndim != 1 or not np.isfinite(v).all():
        raise ValueError("Matched clips required")
    rng = np.random.default_rng(1223)
    means = np.mean(rng.choice(v, (8000, len(v))), axis=1)
    return dict(
        n=len(v),
        mean=float(v.mean()),
        median=float(np.median(v)),
        mad0=float(np.median(abs(v))),
        interval=np.percentile(means, [2.5, 97.5]).tolist(),
        max=float(v.max()),
        min=float(v.min()),
        wins=int((v > 1.0e-7).sum()),
        ties=int((abs(v) <= 1.0e-7).sum()),
        losses=int((v < -1.0e-7).sum()),
    )


def check_inputs(args):
    rows = read(args.root / "plan.json")
    d = read(args.dev / "plan.json")
    assert len(rows) == 144 and len(d) == 24
    for k in ("fg", "bg"):
        u = {r[k] for r in rows}
        assert len(u) == len(rows) and not u & {r[k] for r in d}
    for i, row in enumerate(rows):
        assert row["split"] == ("train" if i < 128 else "probe")
        assert (args.root / "features" / f"{i:03}.npz").is_file()
        assert (args.root / "labels" / f"{i:03}.npz").is_file()
    return dict(
        source="A training assets",
        train_clips=128,
        held_clips=16,
        dynamic_dev=len(d),
        length=25,
        optical_frames_per_training_clip=12,
        patches_per_frame=5,
        patch=[144, 144],
        scored_core=[80, 80],
        training_reference=64,
        dev_reference=256,
        shutter=16,
        dev_shutter=24,
        units="relative subject/far disparity",
        sensor=[1280, 720],
        output=[1024, 576],
        disclosure="Development evaluation. Previously existing foreground and depth networks are frozen. Clip-level unit of replication. Priors, crops and lens settings do not add independent clips.",
    )


def dynamic(root, methods):
    data = {}
    counts = {}
    for name, method in methods.items():
        path = root / "native" / name
        d = read(path / "scores/summary.json")
        runs = [read(f) for f in sorted(path.glob("path-*/done.json"))]
        assert len(runs) == 24 and all(s["n"] == 25 and set(s["priors"]) == set(PRIORS) for s in runs)
        counts[name] = dict(clips=len(runs), pin_max=max(s["pin_max"] for s in runs))
        assert counts[name]["pin_max"] <= 1
        for p in PRIORS:
            clips = d[p]["clips"]
            assert len(clips) == 24
            for setting in ("hold", "pull"):
                table = data.setdefault(p, {}).setdefault(setting, {})
                series = table.setdefault("by_code", {})
                before = [clips[k][setting]["base"]["clip_db"] for k in sorted(clips)]
                if "base" in series:
                    np.testing.assert_array_equal(series["base"], before)
                series["base"] = before
                series[name] = [clips[k][setting][method]["clip_db"] for k in sorted(clips)]
                for k in ("all", "swap", "behind", "stagger", "tracked"):
                    row = table.setdefault(k, {})
                    row["base"] = d[p][k][setting]["base"]
                    row[name] = {
                        key: v
                        for key, v in d[p][k][setting][method].items()
                        if key in ("clip_db", "pole", "exchange", "body", "back", "intersection", "full")
                    }
    for p in PRIORS:
        for lens, row in data[p].items():
            values = row["by_code"]
            row["paired"] = {}
            for a, b in (
                ("joint", "flat"),
                ("joint", "base"),
                ("joint", "geometry"),
                ("joint", "tent"),
                ("joint", "withoutq"),
                ("order_temporal", "joint"),
                ("order_temporal_role", "joint"),
                ("order_temporal_role", "order_temporal"),
                ("insert", "base"),
                ("insert", "order_temporal_role"),
            ):
                if a in values and b in values:
                    row["paired"][a + "_vs_" + b] = pair(values[a], values[b])
    return {"evaluation": data, "checks": counts, "clip_order": [f"path-{k:02}" for k in range(24)]}


def readouts(root):
    experiments = {
        k: read(root / "probe" / k / "summary.json") for k in ("joint", "geometry", "tent", "withoutq")
    }
    result = {}
    for p in PRIORS:
        result[p] = {}
        ref = experiments["joint"][p]["adaptive"]["clip_psnr"]
        for name, item in experiments.items():
            values = {}
            for key, info in item[p].items():
                values[key] = dict(
                    clip_db=info["clip_db"],
                    full=info["full"]["db"],
                    post=info["post"]["db"],
                    edge=info["edge"]["db"],
                    crossing=info["crossing"]["db"],
                    body=info["actor"]["db"],
                    wrong_mass=info["post"]["wrong_mass"],
                    joint_minus_this=pair(ref, info["clip_psnr"]),
                )
            result[p][name] = values
    return result


def paired_transfer(root, render="transfer", arms=("native", "measured")):
    directory = root / (render + "-scores")
    previous = read(directory / "synth/summary.json")
    result = {}
    for p in PRIORS:
        real = [read(f)[p] for f in sorted((directory / "real").glob("*.json"))]
        assert len(real) == 50
        keys = real[0]["base"].keys()
        da = result[p] = {}
        for tag in ("base", *arms):
            d = previous[arms[0] if tag == "base" else tag][p]
            rec = {}
            for g in ("all", "front", "other"):
                rec[g] = d[g]["before" if tag == "base" else "after"]
                if tag != "base":
                    rec[g]["psnr_vs_base"] = d[g]["after_minus_before"]["PSNR"]
            rec["real"] = {k: float(np.mean([r[tag][k] for r in real])) for k in keys}
            if tag != "base":
                rec["real"]["vepi_vs_base"] = pair(
                    [r[tag]["VEPI_public_mp4"] for r in real], [r["base"]["VEPI_public_mp4"] for r in real]
                )
            da[tag] = rec
    for typ, n in (("real", 50), ("synth", 48)):
        info = [read(f) for f in (root / render / typ).glob("*/ready.json")]
        assert len(info) == n and all(v["frames"] == 25 for v in info)
        result[typ + "_checks"] = dict(
            clips=n,
            pin_max=max(v["pin_max"] for v in info),
            changed={p: {k: sum(v["changes"][p][k] for v in info) for k in arms} for p in PRIORS},
        )
    return result


def run(args):
    cfg = check_inputs(args)
    experiments = {}
    for name in ("joint", "geometry", "tent", "withoutq", "temporal", "single"):
        where = (args.context if name in ("single", "temporal") else args.root) / "weights" / name
        conf = read(where / "config.json")
        final = json.loads((where / "metrics.jsonl").read_text().splitlines()[-1])
        assert final["step"] == conf["steps"] and (where / "ema.pt").is_file()
        experiments[name] = dict(config=conf, final_probe=final["probe"])
    role = {
        key: read(args.root / f"order/{key}/summary.json")
        for key in ("joint", "cue_temporal", "cue_single", "order_temporal", "order_temporal_role")
    }
    results = dict(
        evaluation=cfg,
        training=experiments,
        roles=role,
        probes=readouts(args.root),
        dynamic=dynamic(args.root, METHODS),
        transfer=paired_transfer(args.root),
        conventions=dict(
            reference="12dbf73 default, equivalent to c2e158d before the optional matte flag",
            goal="Global learned order test. Optional local insertion is evaluated separately.",
            intervals="Percentile resampling of entire clips, conditional on one training seed",
            controls="Both synthetic settings use a nominal 6.4 pixel radius. The real reference is K16. Native uses a single far plane. Measured adapts it to the predicted disparity.",
            smoothing="Same K32 positions. Learned renderer estimates the radius for its prefilter from the pupil RMS (0.9856 of nominal). Original uses nominal. Within learned-model ablations the prefilter is identical.",
            role="Post core samples with detected auxiliary coverage >=0.5. Cue-only scores fix the original support. Skip central crossover frame, not scored for order.",
            noquery="Omit explicit retrieved RGB and confidence channels only. Flow, motion measurements and the old foreground estimates are still used.",
        ),
        artifacts=dict(
            root=args.root.name,
            context=args.context.name,
            reference=args.dev.name,
            models="weights/*/ema.pt",
            primary="native/*/scores/summary.json",
            real="transfer-scores/real/",
            sequence="transfer-scores/synth/",
            web="http://127.0.0.1:8765/layers/index.html",
            motion="http://127.0.0.1:8765/order-context/index.html",
            transfer="http://127.0.0.1:8765/layers-real/index.html",
            report="汇总.md",
        ),
    )
    buf = json.dumps(results, ensure_ascii=False, allow_nan=False, indent=1) + "\n"
    if len(buf.encode()) > 300000:
        raise ValueError(len(buf.encode()))
    if args.dest.exists():
        assert args.dest.read_text() == buf
    else:
        with args.dest.open("x") as f:
            f.write(buf)
    print("bytes", len(buf.encode()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "context", "dev", "dest"):
        cli.add_argument("--" + name, type=Path, required=True)
    run(cli.parse_args())
