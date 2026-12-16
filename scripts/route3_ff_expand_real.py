"""Check transfer from supplied disparities to the same VDA rim windows in linear light."""

import argparse
from dataclasses import replace

import cv2
import numpy as np
import torch
from route3_ff_edge_review import EDGE, WINDOWS
from route3_ff_expand import RUN, write
from route3_ff_pupil import encode, inputs, render_frame

from src.ff_coverage_splat import assign, split
from src.ff_pupil import step_backing
from src.ff_small_splat import SmallSplat


@torch.inference_mode()
def run(narrow=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    fast = SmallSplat(RUN / "kernel")
    folder = RUN / ("edges/narrow" if narrow else "edges/real")
    if narrow:
        from route3_ff_alpha_score import RUN as PREV
        from route3_ff_alpha_score import model
        from route3_ff_atb import OUT

        from src.ff_alpha import distance, predict

        net = model()
    folder.mkdir(parents=True)
    rows = []
    for code, windows in WINDOWS.items():
        ids = {j for a, b, _ in windows for j in range(a, b + 1)}
        for i, rgb, f, focus, mask, matte in inputs(code, ids):
            j = i + 1
            ref = np.load(EDGE / code / f"{j:02d}.npz")
            y, x, h, w = ref["box"]
            crop = (y - 32, x - 32, h + 64, w + 64)
            inside = np.s_[32:-32, 32:-32]
            sl = np.s_[y : y + h, x : x + w]
            lens = float(f["K"][0, 0]) * 0.025 / 1.4
            r = (1 / f["z"] - 1 / focus) * lens
            color, layer, _ = step_backing(rgb, f, mask, focus, lens, resolve=True)
            surface = split(rgb, r)

            def image(c, scene, op, focus=focus, mask=mask, matte=matte, crop=crop, inside=inside):
                frame, _ = render_frame(
                    c, scene, focus, mask, matte, backing="none", crop=crop, front_raster=fast, child_opacity=op
                )
                return encode(frame[inside])

            if narrow:
                raw = cv2.imread(str(OUT / code / f"input/{j:05d}.png"))[:, :, ::-1]
                a = predict(net, raw, mask)
                np.testing.assert_allclose(
                    a[sl], np.load(PREV / "crops" / code / f"{j:02d}.npz")["alpha"], atol=0.00001
                )
                valid = (
                    surface.use
                    & (abs(distance(mask)) <= 4)
                    & (abs(surface.nearer) <= 0.501)
                    & (surface.farther < -1)
                )
                variants = {}
                for arm, coverage in [("colour", surface.coverage), ("network", a)]:
                    proposal = replace(surface, use=valid, coverage=coverage)
                    fg, fields, alpha, edit = assign(proposal, rgb, color, layer, focus, lens)
                    variants[arm] = image(fg, fields, alpha)
                    variants[arm + "_edit"] = edit[sl]
                np.savez(folder / f"{code}-{j:02d}.npz", **variants)
                rows.append({"name": code, "frame": j, "valid": int(valid[sl].sum())})
                print(code, j, rows[-1]["valid"], flush=True)
                continue
            fg, fields, alpha, edit = assign(surface, rgb, color, layer, focus, lens)
            current = image(color, layer, None)
            trial = image(fg, fields, alpha)
            # Same prefiltered image and tracked silhouette as in the archived experiment.
            base = abs(current.astype("f") - ref["hq"])
            assert base.mean() < 0.001
            diff = abs(trial.astype("f") - current)
            band = np.abs(ref["distance"]) <= 4
            signed = (trial.astype("f") - current).mean(-1)
            vals = {
                "name": code,
                "frame": j,
                "pixels": int(band.size),
                "edited": int(edit[sl].sum()),
                "rim": int(band.sum()),
                "rim_edit": int((band & edit[sl]).sum()),
                "rim_changed": int((band & (diff.max(-1) > 3)).sum()),
                "rim_mae": float(diff[band].mean()) if band.any() else None,
                "rim_bright": int((band & (signed > 8)).sum()),
                "rim_dark": int((band & (signed < -8)).sum()),
                "max": float(diff.max()),
                "base_mae": float(base.mean()),
                "base_max": int(base.max()),
            }
            np.savez(folder / f"{code}-{j:02d}.npz", trial=trial, current=current, edit=edit[sl], band=band)
            rows.append(vals)
            print(code, j, vals["rim_edit"], vals["rim_changed"], vals["max"], flush=True)
    write(folder / "scores.json", {"rows": rows, "fallbacks": fast.fallbacks, "calls": fast.calls})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--narrow", action="store_true")
    run(parser.parse_args().narrow)
