"""Small aggregate record for the additional background-transfer study."""

import argparse
import json
from pathlib import Path

import numpy as np

from route3_ff_motion.report import tidy
from route3_ff_motion.reveal import HOME
from route3_ff_motion.reveal_cli import CHOICES

DEST = HOME.parents[1] / "03_实验记录" / "records" / (HOME.name + ".json")


def read(key):
    return json.loads((HOME / key).read_text())


def synthetic():
    result = {}
    for tag in ("direct", "learned", "final"):
        folder = f"scores-{tag}"
        result[tag] = {
            k: {"n": v["n"], "means": v["means"], "regions": v["regions"]}
            for k, v in read(folder + "/summary.json").items()
        }
    rows = [json.loads(f.read_text()) for f in sorted((HOME / "scores-final").glob("*-??.json"))]
    assert len(rows) == 27
    result["per_scene"] = {}
    names = list(rows[0]["mean"])
    reference = []
    for r in rows:
        values = r["edge"]["boundary"]
        edge = 10 * np.log10(3 * values[0] / np.asarray(values[1:]))
        result["per_scene"][r["code"]] = {
            k: {"full": r["mean"][k]["PSNR"], "boundary": float(edge[i])} for i, k in enumerate(names)
        }
        reference.append((r["replay"]["mae"], r["replay"]["max"]))
    result["agreement_with_unquantized_R3"] = {
        "mae": float(np.mean([r[0] for r in reference])),
        "maximum": max(r[1] for r in reference),
    }
    result["paired"] = {}
    for name in names[1:]:
        result["paired"][name] = {}
        for zone in ("full", "boundary"):
            v = np.asarray([r[name][zone] - r["copy"][zone] for r in result["per_scene"].values()])
            bootstrap = np.random.default_rng(171226).choice(v, (10000, len(v)), replace=True)
            result["paired"][name][zone] = {
                "mean": float(v.mean()),
                "median": float(np.median(v)),
                "wins": int((v > 1.0e-7).sum()),
                "losses": int((v < -1.0e-7).sum()),
                "descriptive_p025_p975": np.percentile(bootstrap.mean(1), [2.5, 97.5]).tolist(),
            }
    return result


def real():
    out = {}
    cols = ("jump", "temporal", "vepi", "echo", "reintroduced_per_10k", "inner_mae", "far")
    for g in ("old", "new"):
        paired = {}
        data = {}
        for tag in ("learned", "protected"):
            rec = read(f"real-{tag}-{g}/summary.json")
            for c, r in rec["clips"].items():
                items = data.setdefault(c, {"iou": r["iou"], "n": r["n"], "scores": {}})["scores"]
                for k, s in r["metrics"].items():
                    chosen = {a: s[a] for a in cols}
                    if k in items:
                        assert items[k] == chosen
                    items[k] = chosen
        for name in next(iter(data.values()))["scores"]:
            metrics = {k: float(np.mean([r["scores"][name][k] for r in data.values()])) for k in cols}
            x = np.asarray(
                [r["scores"][name]["temporal"] - r["scores"]["copy"]["temporal"] for r in data.values()]
            )
            metrics.update(n_better=int((x < 0).sum()), temporal_median_delta=float(np.median(x)))
            paired[name] = metrics
        out[g] = {"n": sum(r["n"] for r in data.values()), "average": paired, "per_clip": data}
    out["window_means"] = {
        k: {
            name: {x: r[x] for x in ["jump", "temporal", "interior_hp_error"]}
            for name, r in t["mean"].items()
            if name in ["hq", "atb", "copy", "wide", "paired", "motion_gate", "temporal", "recurrence"]
        }
        for k, t in read("panels-real-protected/windows.json")["areas"].items()
    }
    return out


def main(dest):
    stats = read("fit/fit.json")
    stats.pop("history")
    x = np.sum(list(read("registration.json").values()), 0)
    diag = {
        str(k): {
            "eligible": int(a),
            "selected": int(b),
            "mae": c / b,
            "fraction_lt_5": d / b,
            "fraction_gt_25": e / b,
            "fraction_gt_50": f / b,
        }
        for k, (a, b, c, d, e, f) in zip([1, 128, 230], x, strict=True)
    }
    rec = {
        "base": "5f050db",
        "date": "2026-12-17",
        "name": HOME.name,
        "problem": "Can measured background reduce restored texture at moving edges without degrading sharp features or temporal stability?",
        "inputs": "Same training split, cached RGB, predictions, 96-sample lens & outputs as route3-ff-motion-2026-12-17. No independent test scenes. Synthetic native 576p, 27 x 11 frames. DAVIS 720p 12 clips scored, horse observation only. Image-space colour verification at predicted geometry, no per-video network fitting.",
        "scope": "Registration using Lucas-Kanade + affine RANSAC on visible exterior and local photometric support. One candidate per temporal gap. Only training synthesizes displaced exposures, lighting changes and incorrect observations. 5736 original training crops from 717 identities. Original networks kept frozen. RTX 5090. Environment as in prior record.",
        "arms": {
            "copy": "R3 replay from a common 8-bit fallback. All new arms compared to this. Not the unquantized table.",
            "observed": "One-frame gap either side. Use measured background, no change to opacity.",
            "match": "Observed plus a same-colour opacity heuristic.",
            "prior_only": "Keep observer and confidence map, replace measured colour by original plate.",
            "temporal": "Learned change of opacity and colour with a single gap.",
            "wide": "Best support across +/-1, +/-2 and +/-3.",
            "paired": "Two different gaps must agree in colour.",
            "motion_gate": "Wide with motion & foreground detail protection. Only this extension exposed to CLI via --version R3 --neighbor-background.",
            "recurrence": "Additional test of texture matching both current RGB and two other frames. Not deployed.",
        },
        "fit": stats,
        "diagnostics": {
            "single_gap_colour": read("color-summary.json"),
            "real_exterior_by_score_byte": diag,
            "failure_patch": read("trace.json"),
        },
        "diagnostic_scope": "Single-gap colours: under predicted absolute signed distance <= 12, excluding a 15-pixel pole neighbourhood. Confidence byte >=128. Real registration error measured only on annotated background at 3..12px, at least 2px outside predicted mask. Trace selected after seeing failures at sequence-05 frame 6, no generalization claim.",
        "synthetic": synthetic(),
        "real": real(),
        "cli": {k: read(f"cli/{k}/replay.json") for k in CHOICES},
        "closed_aperture_swan": read("closed/run.json"),
        "timing": "Single runs including R3 renderer loading, cached data access, overlap of registration with GPU rendering, H264 encoding and lossless PNGs. No SAM/VDA/DA3 prediction. 720p, 96 samples. Not comparable with complete 576p RGB timings.",
        "decision": "R3 remains the main candidate. Keep motion-supported neighbouring background opt-in. It improves synthetic edges but cannot guarantee better temporal scores on each real clip. Neither unprotected transfer nor recurrence is selected.",
        "artifacts": {
            "root": "outputs/" + HOME.name,
            "review": "review/offline.html",
            "report": "汇总.md",
            "head": "fit/net.pt",
            "entry": "scripts/route3_ff_motion_video.py",
            "reference": "panels-synth-protected/reference.png",
            "details": [
                "scores-final/",
                "real-protected-old/",
                "real-protected-new/",
                "cli/",
                "inputs/",
                "inputs2/",
                "inputs3/",
            ],
        },
    }
    payload = json.dumps(tidy(rec), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if len(payload.encode("utf-8")) > 300000:
        raise ValueError("Aggregate size")
    with dest.open("x", encoding="utf-8") as f:
        f.write(payload)
    print(dest, len(payload.encode("utf-8")), rec["synthetic"]["paired"]["motion_gate"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=DEST)
    main(p.parse_args().output)
