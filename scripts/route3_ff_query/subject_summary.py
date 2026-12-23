"""Paired diagnostics for the initial 50 clips and the temporal restart study."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.ff_subject_vote import spans_frame

from .motion_variants import PRIORS
from .stats import paired, read
from .subject_windows import masks
from .surface_summary import once, rounded

PRIMARY = (
    "VEPI_public_mp4",
    "VEPI_png",
    "core_texture",
    "boundary_change",
    "exterior_texture",
    "exterior_change",
)


def align(old, new):
    return paired(new, old, tol=1.0e-7, bootstrap=True)


def quality(root, baseline, local, prior):
    ids = sorted(read(root / "subject/choice.json"))
    gates = read(root / "veto-subject/choice.json")
    links = read(root / "links/first.json")
    scores = {}
    controls = {}
    for code in ids:
        orig = baseline / f"real-metrics/{prior}/{code}"
        base = read(orig / "step.json")["scores"]["latest"]
        atb = read(orig / "ATB.json")["scores"]["ATB"]
        live = read(local / f"deploy-scores/real/{code}.json")[prior]["live"]
        row = dict(
            base=base,
            live=live,
            atb_previous=atb,
            atb=atb,
            vision=base,
            selected=base,
            merged=base,
            combined=live,
        )
        path = root / f"tracking-scores/real/{code}.json"
        if path.is_file():
            raw = read(path)[prior]
            assert np.isclose(base["VEPI_public_mp4"], raw["base"]["VEPI_public_mp4"])
            row["vision"] = raw["both"]
            controls[code] = {"direct": raw}
            if gates[code]["use_expanded"]:
                corrected = read(root / f"atb-control-scores/real/{code}.json")[prior]
                for key in PRIMARY:
                    np.testing.assert_allclose(corrected["original"][key], atb[key], rtol=0.0, atol=1.0e-9)
                row["atb"] = corrected["matched"]
                controls[code]["atb"] = corrected
                row["selected"] = raw["both"]
                if links[code]["co_motion"]:
                    raw = read(root / f"linked-scores/real/{code}.json")[prior]
                    controls[code]["linked"] = raw
                row["merged"], row["combined"] = raw["both"], raw["live"]
        scores[code] = row
    all_data = {}
    for k in row:
        values = {t: [v[k][t] for v in scores.values()] for t in PRIMARY}
        all_data[k] = dict(
            mean={t: float(np.mean(z)) for t, z in values.items()},
            by_clip=values["VEPI_public_mp4"],
            boundary=values["boundary_change"],
        )
    stats = {}
    for a, b in [
        ("merged", "base"),
        ("merged", "atb"),
        ("combined", "merged"),
        ("atb", "atb_previous"),
        ("vision", "base"),
    ]:
        stats[a + "-" + b] = {t: align(all_data[b][t], all_data[a][t]) for t in ("by_clip", "boundary")}
    return dict(codes=ids, methods=all_data, comparisons=stats, disagreements=controls)


def initial(root):
    records = {
        k: read(root / f"{v}/iou.json")
        for k, v in [("appearance", "subject"), ("strict", "motion-subject"), ("veto", "veto-subject")]
    }
    linkage = read(root / "links/first-score.json")
    rows = {}
    for k, r in records["veto"]["by_clip"].items():
        item = {name: r[name][0] for name in ("single", "multiple", "previous")}
        for label, data in records.items():
            item[label] = data["by_clip"][k]["vote"][0]
        item["linked"] = linkage["by_video"][k]["co_motion"]
        rows[k] = item
    return dict(
        mean={k: float(np.mean([v[k] for v in rows.values()])) for k in next(iter(rows.values()))},
        comparison=linkage["paired"]["co_motion"],
        clips=rows,
    )


def restarts(root, p):
    scores = read(root / f"windows/{p}/scores.json")
    links = read(root / f"links/{p}-score.json")
    fixed = {}
    for x in scores["by_window"]:
        code = x["window"]
        state = read(root / f"windows/{p}/{code}/track.json")["decision"]
        v = links["by_window"][code]["co_motion"]
        after = v
        if not state["previous"] and state["use_expanded"]:
            a, b = masks(root / f"windows/{p}/{code}")
            if spans_frame(b) and not spans_frame(a) and a.any():
                after = x["previous"]
        fixed[code] = dict(
            clip=x["clip"],
            previous=x["previous"],
            appearance=x["appearance"],
            linked=v,
            border_posthoc=after,
            missing=x["missing"],
        )
    group = {}
    for name in sorted(set(q["clip"] for q in fixed.values())):
        group[name] = {
            k: np.mean([f[k] for f in fixed.values() if f["clip"] == name])
            for k in ("previous", "linked", "border_posthoc")
        }
    assert len(group) == 42 and len(fixed) == 69
    return dict(
        windows=len(fixed),
        videos=len(group),
        means={
            **scores["means"],
            "linked": float(np.mean([r["linked"] for r in group.values()])),
            "border_posthoc": float(np.mean([r["border_posthoc"] for r in group.values()])),
        },
        comparison=links["paired"]["co_motion"],
        by_window=fixed,
    )


def main(args):
    x = args.root
    all_scores = {p: quality(x, args.baseline, args.local, p) for p in PRIORS}
    contact = read(x / "links/first.json")
    crops = {f.stem: read(f)["summary"] for f in (x / "objects").glob("*.json")}
    assert len(crops) == 4
    raw = {}
    for p in PRIORS:
        r = read(x / f"public/swing-{p}/run.json")
        raw[p] = {
            k: r[k]
            for k in (
                "frames",
                "closed_max",
                "scales",
                "prior",
                "auto_strategy",
                "elapsed",
                "peak_allocated_gib",
            )
        }
    data = dict(
        id="route3-subject-resolution-2026-12-23",
        question="Which foreground should the query and depth layers protect when two automatic prompts describe different things?",
        protocol=dict(
            original=50,
            window=25,
            priors=list(PRIORS),
            grid=[1280, 720],
            render=[1024, 576],
            strength=16,
            rays=32,
            canonical="First 25 frames each. Same VDA-initialized tracks shared across priors. Paired K=16 cases. ATB W4/O2D2 rerendered where focus changed. No independent test scenes.",
            restart="69 additional nonoverlapping windows from 42 of those videos. Re-initialized prompts and depth separately per prior. Each video counts once. No extra rendered score is claimed.",
            posthoc="Fused decision designed with the first DAVIS set. The opposite-border check was added after seeing the second kite-surf window. Preserve pre-change values separately.",
            ground_truth="Original union convention uses nonzero palette values. Author VEPI applies a 5x5 dilation to labels. Only the separate per-ID analysis ignores DAVIS 255.",
            rules=[
                "Use the old overlap and missing-frame choice first.",
                "Upon a conflict prefer the multi-point mask only when two of three sampled saliency overlaps favor it.",
                "Veto when a majority of the six 4-frame intervals yields reliable near-background motion.",
                "For the optional post-hoc variant also veto a new mask that spans two opposite image borders for a majority of frames, with the old mask contained.",
                "Retain a smaller alternative only with persistent contact and consistent local motion on a majority of adjacent pairs.",
            ],
            score_keys=dict(
                base="Original motion GS, depth step and post control",
                live="Earlier combined surface alternative, old track",
                merged="Updated mask and camera, same original backend",
                combined="Updated mask, local layers and color",
                atb="ATB identical updated disparity and focus",
                atb_previous="ATB old controls",
                vision="Appearance vote with no veto",
                selected="After motion veto and before complementary association",
            ),
        ),
        first=initial(x),
        association=contact,
        restarts={p: restarts(x, p) for p in PRIORS},
        quality=all_scores,
        object_diagnostics_png=crops,
        cli=raw,
        conclusions=[
            "自动前景选错会改变对焦和受保护的位置。首先把主体选对，再诊断光学层。关联运动可以保住附属物。",
            "首批 50 段只更改 3 段，其余 47 段未变。改变主体时同步重算 ATB 的对焦输入。",
            "后续窗口也有换错目标的情况，不能宣称自动门控普遍可靠。原始点击和默认路径保留。",
        ],
        artifacts=dict(
            root="outputs/" + x.name,
            network="src/ff_subject_vote.py",
            review="/subject-films/index.html",
            prompt="/subject-vote/index.html",
            records="主体选择复核.md",
        ),
    )
    text = json.dumps(rounded(data), allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n"
    if len(text.encode()) > 300000:
        raise ValueError("Separate dense data")
    once(args.record, text)
    print(len(text.encode()), data["first"]["mean"])
    for p, t in all_scores.items():
        print(p, [(k, round(v["mean"]["VEPI_public_mp4"], 6)) for k, v in t["methods"].items()])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "baseline", "local", "record"):
        cli.add_argument("--" + k, type=Path, required=True)
    main(cli.parse_args())
