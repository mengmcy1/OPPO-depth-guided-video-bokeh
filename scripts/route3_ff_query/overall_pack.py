"""Aggregate one version with consistent video and frame denominators."""

import argparse
import json
from pathlib import Path

import numpy as np

from .davis import EXAMPLES
from .motion_variants import PRIORS
from .stats import paired, read

ARMS = ("ATB", "previous", "step", "latest")
EXTRA = "dog-agility"


def mean_fields(rows):
    keys = rows[0].keys()
    assert all(r.keys() == keys for r in rows)
    return {k: float(np.mean([t[k] for t in rows])) for k in keys}


def real_table(root, prior):
    rows = []
    for sub in sorted((root / "real-metrics" / prior).iterdir()):
        base, atb = [read(sub / (k + ".json")) for k in ("step", "ATB")]
        for k in ("clip", "prior", "track", "n", "k", "mean_iou"):
            if base[k] != atb[k]:
                raise ValueError((sub, k))
        assert base["prior"] == prior and base["n"] == 25 and base["k"] == 16
        parts = {**base["scores"], **atb["scores"]}
        assert set(parts) == set(ARMS)
        if sub.name != EXTRA:
            assert parts["step"] == parts["latest"]
        rows.append(dict(code=sub.name, iou=base["mean_iou"], scores=parts))
    assert len(rows) == 50 and len({r["code"] for r in rows}) == 50
    out = {}
    for group in ("all", "original_four", "extra46", "slalom"):
        kept = [
            r
            for r in rows
            if group == "all"
            or (group == "original_four" and r["code"] in EXAMPLES)
            or (group == "extra46" and r["code"] not in EXAMPLES)
            or (group == "slalom" and r["code"] == EXTRA)
        ]
        scores = {k: mean_fields([r["scores"][k] for r in kept]) for k in ARMS}
        info = dict(n=len(kept), mean_iou=np.mean([r["iou"] for r in kept]), scores=scores)
        for arm in ARMS[:-1]:
            info["vs_" + arm] = {
                name: paired(
                    [t["scores"]["latest"][name] for t in kept],
                    [t["scores"][arm][name] for t in kept],
                    bootstrap=True,
                    tol=1.0e-7,
                )
                for name in (
                    "VEPI_public_mp4",
                    "VEPI_png",
                    "boundary_change",
                    "core_texture",
                    "exterior_texture",
                )
            }
        out[group] = info
    return out, rows


def costs(args):
    rows = [read(p) for p in sorted((args.out / "timing").glob("*.json"))]
    ref = read(args.previous / "final-metrics/timing.json")
    assert len(rows) == 20 and len(set((r["prior"], r["clip"], r["repeat"]) for r in rows)) == 20
    assert all([r["gpu"], r["device"]] == ref["device"] and r["frames"] == 25 for r in rows)
    maximum = max(max(vals[0] for vals in r["compared"].values()) for r in rows)

    def stats(entries, complete=False):
        prefix = "all_" if complete else ""
        total = "all_s" if complete else "e2e_s"
        secs = np.array([v[total] for v in entries])
        core = np.array([v["core_s"] + (v["post_s"] if complete else 0.0) for v in entries])
        return dict(
            n=len(entries),
            seconds=secs.mean(),
            std=secs.std(),
            fps=25 / secs.mean(),
            core_s=core.mean(),
            core_ms=core.mean() * 40.0,
            post_s=np.mean([r["post_s"] for r in entries]),
            **{
                key: max(t[prefix + key] for t in entries)
                for key in ("allocated_gib", "reserved_gib", "sample_gib")
            },
        )

    table = {}
    for p in [*PRIORS, "both"]:
        subset = [r for r in rows if p == "both" or r["prior"] == p]
        orig = [r for r in subset if r["clip"] in EXAMPLES]
        pole = [r for r in subset if r["clip"] == EXTRA]
        measured = dict(
            step=stats(orig),
            latest=stats(orig, True),
            slalom_without=stats(pole),
            slalom_with=stats(pole, True),
        )
        for name, key in (("previous", "after"), ("ATB", "ATB")):
            old = [read(path) for path in sorted((args.real / "time" / key).glob("*.json"))]
            old = [v for v in old if p == "both" or v["prior"] == p]
            if len(old) != len(orig) or not all(
                [r["device"]["index"], r["device"]["name"]] == ref["device"]
                and r["frames"] == 25
                and r["max_delta"] <= 1
                for r in old
            ):
                raise ValueError("Timing sample mismatch")
            elapsed = [v["seconds"] for v in old]
            measured[name] = dict(
                n=len(old),
                seconds=np.mean(elapsed),
                std=np.std(elapsed),
                fps=25.0 / np.mean(elapsed),
                allocated_gib=max(v["allocated"] for v in old),
                reserved_gib=max(v["reserved"] for v in old),
                sample_gib=max(v["device_sample"] for v in old),
            )
        table[p] = measured
    return dict(device=ref["device"], max_delta=maximum, cost=table)


def complexity(root):
    models = {k.stem: read(k)["parameters"] for k in sorted((root / "params").glob("*.json"))}
    native = sum(models[k] for k in ("plate", "near", "query", "cover", "step", "verifier"))
    output = dict(
        native=native,
        previous=native - models["step"] - models["verifier"],
        rules=0,
        with_flow=native + models["raft"],
        by_network=models,
    )
    output["rgb_multiple"] = {
        p: output["with_flow"] + models[p] + models["dino"] + models["sam"] for p in PRIORS
    }
    probes = [read(k) for k in sorted((root / "operators").glob("*.json"))]
    # Probes contain counts only. All the speed / VRAM comparisons use
    # the single device checked in costs(), independently of these probes.
    assert all(v["frames"] == 25 for v in probes)
    current = [v for v in probes if v["method"] == "ours"]
    assert all(sum(v["registered"].values()) == output["with_flow"] for v in current)
    assert any(v["active_unique"] == output["with_flow"] for v in current)
    assert len(current) == 3 and all(v["gpu"] == "0" for v in current)
    assert len([v for v in probes if v["method"] == "ATB"]) == 1
    output.update(operators=probes, reported_full_gflops=None)
    return output


def cast(value):
    if isinstance(value, dict):
        return {k: cast(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [cast(x) for x in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 10)
    if isinstance(value, np.integer):
        return int(value)
    return value


def emit(file, data, limit=None):
    text = json.dumps(cast(data), indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    if limit and len(text.encode()) > limit:
        raise ValueError(file)
    with file.open("x") as f:
        f.write(text)


def pack(args):
    syn = read(args.out / "synthetic.json")
    reals = {}
    samples = {}
    for p in PRIORS:
        reals[p], samples[p] = real_table(args.out, p)
    assert [r["code"] for r in samples["vda"]] == [r["code"] for r in samples["dpL"]]
    data = {
        "id": args.out.name,
        "code_base": "8890bcc",
        "date": "2026-12-22",
        "scope": "Frozen validation only. No changes to the delivered model. No independent 30-scene tests.",
        "protocol": {
            "synthetic": "48 development clips x 25 frames per prior, 1280x720 controls, 1024x576 renders. 256-sample targets, 32-sample model. Mean of clip PSNR, pooled channel-averaged SSE for spatial regions. 10,000 paired bootstrap replicates with clips as the unit. The slalom add-on does not trigger.",
            "real": "50 DAVIS clips, first 25 frames at automatic focus K16. Same RGB-derived track, control and per-prior focus for all arms. VEPI uses author MP4 scoring, matched PNG companion. No real optical target. Temporal residual uses input DIS warps in a 4px contour band. High-frequency ratios measure texture retention.",
            "cost": "Physical RTX 4090 D index 0. Two measured passes after warm-up, 25 frames each, given controls. Core starts with RGB and guides in memory, includes flow and CPU RGB8 return. End-to-end includes JPEG loading and conversion, excludes depth, tracker, model loading and output encoding. Previous/ATB timing reused from same device and protocol, ATB W4/O2/D2.",
            "parameters": "Unique tensors, not optimizer or buffers. with_flow includes conditional branches. RGB counts include full DINOv2-S/14 + SAM2.1 Large + one prior. Not simultaneous VRAM. Dispatcher counts exclude custom kernels.",
            "definitions": "previous=edge repair; step=previous + optional step head, verifier, motion gate, active-only rendering; latest=step plus optional posts when confirmed. The latter is an experimental offline route, not automatic in the normal CLI.",
        },
        "synthetic": syn,
        "real": reals,
        "speed": costs(args),
        "parameters": complexity(args.out),
        "gate": read(args.out / "filter-probe/rod-audit.json"),
        "evidence": {
            "outputs": "outputs/" + args.out.name,
            "results_table": "overall.xlsx",
            "paired_rows": ["synthetic-clips.json", "real-clips.json"],
            "html": "overall/index.html",
            "commands": "scripts/route3_ff_query/overall_*.py",
        },
    }
    data["cold"] = read(args.out / "cold.json")
    data["protocol"]["cold"] = (
        "Separate one-shot example on physical GPU 3, goat, 25 RGB input frames, one scale. Includes model load, depth estimation, automatic prompt, SAM2, flow, rendering and file encoding. Do not compare with the GPU 0 table."
    )
    data["protocol"]["gate"] = (
        "Post hoc stage attribution on 12 synthetic front clips, 25 frames and 2 rods per clip. Low support = mean opacity below 0.25 on the central 58% of a rod. The negative set uses three fixed frames of 36 no-front-layer controls per prior. Distance relaxation affects selection only and is not used to generate quality scores."
    )
    data["conclusions"] = [
        "The additional foreground and middle-depth surfaces account for a disproportionate share of residual exposure-weighted errors.",
        "Prioritize preserving confirmed occluders when they move away from a subject. Unconditional removal of the proximity check increases false positives.",
        "The measured six custom networks support a staged implementation. The included nominal parameter counts are not device memory or an estimate of runtime.",
    ]
    emit(args.out / "real-clips.json", samples)
    emit(args.out / (args.out.name + ".json"), data, 300000)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("real", "previous", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    pack(cli.parse_args())
