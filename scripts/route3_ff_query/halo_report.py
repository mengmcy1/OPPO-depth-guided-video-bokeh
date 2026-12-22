"""Aggregate the untracked-edge diagnostic and publish small synchronized crops."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.ff_video_io import dump

from .edge_review import save_webp
from .halo_trace import REF_Y
from .motion_variants import PRIORS
from .stats import read

ARMS = ("one", "local8", "jump8", "scaled")
OUTER = "outer"


def contrast(one, ref, slot="normal"):
    """Difference of exterior steps, in display luminance. ATB is not ground truth."""
    return (one[OUTER][slot] - one["away"][slot]) - (ref[OUTER]["atb"] - ref["away"]["atb"])


def collect(root, p):
    rows = []
    for i in range(1, 26):
        f = f"{i:02}/{p}.json"
        a, b = [read(root / k / f) for k in ("rays", "matched")]
        for key in ("top", "left", "statistics", "frame"):
            if a[key] != b[key]:
                raise ValueError((f, key))
        assert a["frame"] == i
        rows.append({**a, "scaled": b["scaled"], "fit": b["fit"]})
    return rows


def summarize(rows, mode):
    block = [r[mode] for r in rows]
    tested = [r["statistics"] for r in block]
    ref = [r["statistics"] for r in rows]
    if len(set(r["n"] for r in block)) != 1 or sum(r["n"] for r in block) == 0:
        raise ValueError("Inconsistent scoring strip")
    out = {k: float(np.mean([r[k] for r in block])) for k in ("near", "far", "jump", "gain")}
    out["outer"] = {k: float(np.mean([b[OUTER][k] for b in tested])) for k in tested[0][OUTER]}
    out["reference"] = {k: float(np.mean([b[OUTER][k] for b in ref])) for k in ("raw", "atb")}
    out["band_relief"] = {k: float(np.mean([v[k]["normal"] - v[k]["redirect"] for v in tested]))
                          for k in ("outer_shift_minus1", "outer", "outer_shift_plus1", "away", "inner")}
    excess = [contrast(a, b) for a, b in zip(tested, ref, strict=True)]
    out["excess_relative_to_atb"] = float(np.mean(excess))
    out["positive_frames"] = int(np.count_nonzero(np.asarray(excess) > 0))
    out["cross_only_relative_to_atb"] = float(np.mean([contrast(a, b, "redirect")
                                                       for a, b in zip(tested, ref, strict=True)]))
    out["redirect_darker"] = sum(v[OUTER]["normal"] > v[OUTER]["redirect"] for v in tested)
    out["no_hit_peak"] = max(v[OUTER]["no_hit"] for v in tested)
    return out


def save_pictures(folder, i, p, web):
    stem = f"{i:02}/{p}"
    with np.load(folder / "rays" / (stem+"-inputs.npz")) as f:
        raw, atb = f["raw"], f["atb"]
        offset = f["offset"]
    tag = f"{i:02}-{p}-"
    for name, value in (("raw", raw), ("atb", atb)):
        save_webp(web / (tag + name + ".webp"), value[:, :, ::-1])
    outline = raw.copy()
    y = np.arange(len(raw))[:, None]+REF_Y
    keep = (y >= 434) & (y < 520)
    for pos, color in [(-1, (240, 93, 120)), (3, (255, 226, 86)), (6, (255, 226, 86)),
                       (17, (115, 230, 255)), (23, (115, 230, 255))]:
        outline[(offset == pos) & keep] = color
    save_webp(web / (tag+"strip.webp"), outline[:, :, ::-1])
    for name in (*ARMS, *(("large",) if p == "vda" else ())):
        path = folder / ("matched" if name == "scaled" else "rays") / (stem+"-"+name+".npz")
        with np.load(path) as f:
            save_webp(web / (tag+name+".webp"), f["normal"][:, :, ::-1])
            if name == "one":
                save_webp(web / (tag+"redirect.webp"), f["redirect"][:, :, ::-1])
                a = (f["miss_rock"] / .5).clip(0, 1)
                # Only the moving sloped side has a traced label.
                v = np.where(keep, a, 0.)
                rgb = np.stack([255*v, 190*v, 58*v], axis=2)
                tinted = (.22 * f["normal"] + .85 * rgb).clip(0, 255).astype("uint8")
                save_webp(web / (tag+"mass.webp"), tinted[:, :, ::-1])


def assemble(root, web):
    web.mkdir(exist_ok=True, parents=True)
    strength = read(root / "strength/summary.json")
    clips, frames, summaries = {}, {}, {}
    for p in PRIORS:
        rows = collect(root, p)
        clips[p] = rows
        modes = list(ARMS) + (["large"] if p == "vda" else [])
        summaries[p] = {key: summarize(rows, key) for key in modes}
        summaries[p]["rescaled_fit"] = np.median([r["fit"] for r in rows], axis=0).tolist()
        summaries[p]["frame13"] = {}
        for k in ("one", "half", "large", "local8", "local12", "jump8", "jump12", "plain", "dense", "dense32"):
            v = rows[12][k]
            summaries[p]["frame13"][k] = {"outer": v["statistics"][OUTER], "near": v["near"],
                                          "far": v["far"], "jump": v["jump"]}
        frames[p] = []
        for i, r in enumerate(rows, 1):
            save_pictures(root, i, p, web)
            f = {"atb": r["statistics"]["outer"]["atb"], "raw": r["statistics"]["outer"]["raw"]}
            for k in modes:
                v = r[k]["statistics"]["outer"]
                f[k] = {"Y": v["normal"], "redirect": v["redirect"], "miss": v["miss"],
                        "rock": v["miss_rock"], "jump": r[k]["jump"], "far": r[k]["far"]}
            frames[p].append(f)
        with np.load(root / "rays" / f"13/{p}-inputs.npz") as img:
            dx = np.flatnonzero(img["offset"][456-REF_Y] == 3).item()
        probe = rows[12]
        summaries[p]["point13"] = dict(x=dx+probe["left"], y=456, reference=probe["statistics"]["probe"],
                                        one=probe["one"]["statistics"]["probe"])
    comparisons = {}
    for key in ARMS:
        values = np.array([[z[key]["statistics"]["outer"]["normal"] for z in clips[p]] for p in PRIORS])
        delta = values[1] - values[0]
        comparisons[key] = dict(dpL_minus_vda=float(delta.mean()), median_absolute=float(np.median(abs(delta))),
                                min=float(delta.min()), max=float(delta.max()), dpL_brighter=int((delta > 0).sum()))
    for gap in (8, 12):
        for count, arm, name in ((32, "normal", "normal"), (256, "normal", "dense"), (32, "separate", "separate")):
            with np.load(root / f"rays/card/{gap}-{count}.npz") as f:
                save_webp(web / f"card-{gap}-{name}.webp", f[arm][24:88, 62:162, ::-1])
    card = read(root / "rays/card/summary.json")
    record = dict(strength=strength, rock=summaries, priors=comparisons, card=card)
    payload = json.dumps(dict(**record, frames=frames), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_suffix(".html").read_text()
    if template.count("__ROCK__") != 1:
        raise ValueError("Missing template data")
    with (web/"index.html").open("x") as f:
        f.write(template.replace("__ROCK__", payload))
    dump(root / "summary.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--web", type=Path, required=True)
    cfg = parser.parse_args()
    cv2.setNumThreads(1)
    assemble(cfg.root, cfg.web)
