"""Exercise optional camera control in the public CLI and retain only small checks."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from route3_ff_atb import ROOT, put
from route3_ff_visuals import writer

from route3_ff_motion.input_aperture_equal import DEST, OUT, row
from route3_ff_motion.near_entry import equal
from route3_ff_motion.post_entry import reserve
from route3_ff_motion.post_factors import COORDS, crop, luma, scores
from route3_ff_motion.post_factors import DEST as PRIOR
from route3_ff_motion.rack_atb import source
from route3_ff_motion.stability import read

ENTRY = DEST / "entry"
KEY = "input85-07"


def run(key, *args, plots=False, reference=None, save=False):
    path = ENTRY / f"{key}.json"
    if path.exists():
        return read(path)
    with tempfile.TemporaryDirectory(dir=ENTRY, prefix="run-") as tmp:
        tmp = Path(tmp)
        folder = tmp / "out"
        script = ROOT / "scripts/route3_ff_motion_video.py"
        command = [sys.executable, str(script), str(folder), "--preset", "local32", *map(str, args)]
        if plots:
            command.append("--png")
        with (tmp / "log").open("x") as log:
            attempt = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        if attempt.returncode:
            print((tmp / "log").read_text()[-2400:], flush=True)
            attempt.check_returncode()
        info = read(folder / "run.json")
        fields = (
            "count",
            "shape",
            "total_s",
            "cached",
            "reopened_video",
            "render_and_encode_s",
            "peak_render_reserved_gib",
            "input_aperture",
            "background_radius",
        )
        report = {k: info[k] for k in fields}
        report["input_aperture"].pop("weights", None)
        report["near"] = info.get("near_response", {}).get("active")
        video = cv2.VideoCapture(str(folder / "bokeh.mp4"))
        n = 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            assert frame.shape == (720, 1280, 3)
            n += 1
        video.release()
        assert n == info["count"]
        if reference:
            report["equal_reference"] = equal(folder, reference)
            assert report["equal_reference"]
        if plots:
            panels = []
            prefix = "fixed" if key == "libby" else key
            for j, x, y, _ in COORDS:
                pic = cv2.imread(str(folder / f"frames/{j:05}.png"))[:, :, ::-1]
                panel = pic[y - 50 : y + 135, x - 94 : x + 95]
                with np.load(PRIOR / f"local-{j:02}.npz") as z:
                    fields = {k: z[k][50:135, 74:115] for k in ["raw", "S32", "ATB", "supervised_angular"]}
                fields["real"] = crop(pic, (j, x, y, 0))
                panels.append(fields)
                with (ENTRY / f"{prefix}-{j:02}.npy").open("xb") as f:
                    np.save(f, panel)
            report["post"] = scores(panels)
            report["pulse"] = {}
            for name in panels[0]:
                values = [luma(p[name])[:25, 13:18].mean() for p in panels[3:6]]
                report["pulse"][name] = float(values[1] - 0.5 * (values[0] + values[2]))
        if save:
            reserve(folder / "bokeh.mp4", ENTRY / f"{key}.mp4")
        reserve(tmp / "log", ENTRY / f"{key}.log")
        put(path, report)
        print(
            key,
            n,
            report["input_aperture"].get("ratio"),
            round(info["total_s"], 2),
            report.get("pulse"),
            flush=True,
        )
        return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    ENTRY.mkdir(exist_ok=True)
    option = "--input-aperture-ratio"
    folder = source("libby")
    for val, variant in ((0, "S32"), (1, "closed")):
        run("ratio-" + str(val), "--reuse", folder, option, val, reference=PRIOR / "entry" / variant)
    real = run("libby", "--reuse", folder, option, "auto", "--near-response", "angular", plots=True, save=True)
    assert real["near"] and real["input_aperture"]["estimated"]
    ref = read(DEST / "augmented/libby.json")["estimates"]["aug"]
    np.testing.assert_allclose(real["input_aperture"]["ratio"], ref["ratio"], atol=1.0e-6)
    for val, variant in ((0, "S32"), (1, "closed")):
        v = run(
            f"edge-{val}",
            "--reuse",
            folder,
            option,
            val,
            "--aperture-edges",
            reference=PRIOR / "entry" / variant,
        )
        assert v["input_aperture"]["passes"] == 1
    dual = run("both", "--reuse", folder, "--aperture-edges", "--near-response", "angular", plots=True)
    assert dual["input_aperture"]["passes"] == 2 and dual["near"]
    np.testing.assert_allclose(dual["input_aperture"]["ratio"], ref["ratio"], atol=1.0e-6)
    fast = run(
        "single", "--reuse", folder, "--aperture-edges", "single", "--near-response", "angular", plots=True
    )
    assert (
        fast["near"]
        and fast["input_aperture"]["passes"] == 1
        and fast["input_aperture"]["edge_blend"] == "single"
    )
    np.testing.assert_allclose(fast["input_aperture"]["ratio"], ref["ratio"], atol=1.0e-6)
    # The in-memory stage already contains the precise input, original tracks and measurements.
    with tempfile.TemporaryDirectory(dir=ENTRY, prefix="source-") as tmp:
        cache = Path(tmp)
        f = args.base / KEY
        (cache / "input").symlink_to((f / "input").resolve(), target_is_directory=True)
        (cache / "track.npz").symlink_to((f / "track.npz").resolve())
        put(cache / "clip.json", dict(count=11, geometry="local", roi=[0, 112, 512, 288], fps=24.0))
        flags = ["--background-radius", 8, option, "auto"]
        a = run("calibrated", "--reuse", cache, *flags)
        expected = read(OUT / f"{KEY}.json")["estimates"]["aug"]
        np.testing.assert_allclose(a["input_aperture"]["ratio"], expected["ratio"], atol=1.0e-6)
        point = row(KEY)["click"]
        point = ["--point", point[0] / 1279, point[1] / 719]
        movie = cache / "source.mp4"
        with writer(movie, 24) as stream:
            for k in sorted((cache / "input").glob("*.png")):
                stream.append_data(cv2.imread(str(k))[:, :, ::-1].copy())
        b = run("mp4", "--source", movie, *point, "--no-cache", *flags)
        assert b["reopened_video"] and not b["cached"]
        c = run(
            "edge-mp4",
            "--source",
            movie,
            *point,
            "--no-cache",
            "--aperture-edges",
            "--background-radius",
            8,
            "--samples",
            16,
        )
        assert c["reopened_video"] and c["input_aperture"]["passes"] == 2
        np.testing.assert_allclose(c["input_aperture"]["ratio"], b["input_aperture"]["ratio"], atol=1.0e-6)
        d = run(
            "single-mp4",
            "--source",
            movie,
            *point,
            "--no-cache",
            "--aperture-edges",
            "single",
            "--background-radius",
            8,
        )
        assert d["reopened_video"] and d["input_aperture"]["edge_blend"] == "single"
        np.testing.assert_allclose(d["input_aperture"]["ratio"], b["input_aperture"]["ratio"], atol=1.0e-6)


if __name__ == "__main__":
    main()
