"""Real video checks in the old presentation's MP4 metric and native image space.

Use route3 for render and temporal. Use the archived evaluation Python with
imageio_ffmpeg 0.4.7 for the 25-frame author VEPI entry.
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import OUT, ROOT, origin, put

from route3_ff_motion.camera_report import FOUR
from src.ff_alpha import distance

HOME = ROOT / "outputs/route3-ff-full-review-2026-12-17/real"
ARMS = ("single", "steps", "plate", "both", "ATB")


def location(base, code, arm, j):
    key = {"plate": "filter"}.get(arm, arm)
    if code == "goat" and key == "steps":
        key = "guarded-aa"
    if code == "goat" and key == "first":
        key = "supported-aa"
    return base / code / f"{j:03}-{key}.npy"


def frame(base, code, arm, j, *, small=False):
    if arm == "ATB":
        raw = cv2.imread(str(OUT / code / f"atb/{j:05}.png"))
        assert raw.shape == (576, 1024, 3)
        if not small:
            raw = cv2.resize(raw, (1280, 720), interpolation=cv2.INTER_CUBIC)
        return raw[:, :, ::-1]
    image = np.load(location(base, code, arm, j), mmap_mode="r")
    assert image.dtype == np.uint8 and image.shape == (720, 1280, 3)
    return cv2.resize(image, (1024, 576), interpolation=cv2.INTER_AREA) if small else image


@torch.inference_mode()
def render(base):
    from route3_ff_motion.edge_validate import ARMS as FLAGS
    from route3_ff_motion.full_review import control
    from route3_ff_motion.input_aperture_eval import read_input, source
    from route3_ff_motion.input_aperture_strength import SAVE, key, rect
    from route3_ff_motion.post_factors import DEST, simulator
    from route3_ff_motion.render import restore
    from src.ff_aperture_response import Response
    from src.ff_disparity import RADIUS
    from src.ff_input_aperture import single
    from src.ff_subject import distance_at, pair

    net = simulator(("adaptive",))
    response = restore(Response(True, normalize=True), DEST / "supervised/angular/net.pt")
    start = time.monotonic()
    for code in FOUR:
        folder, q, f, m = source(code)
        (base / code).mkdir(exist_ok=True)
        st = json.loads((SAVE / f"{code}-16.json").read_text())
        used = json.loads((SAVE / f"estimate-{code}-16.json").read_text())["estimates"]["aug"]["used"]
        dist = distance_at(m)
        assert st["angular"] == (code == "libby")
        checked = 0
        for i in range(len(m)):
            j = i + 1
            src = read_input(folder, i)
            g, d = control(q[i].astype("f") / 255, float(f[i]), m[i], RADIUS, st["radius"], used)
            for arm, flags in FLAGS.items():
                path = location(base, code, arm, j)
                if path.exists():
                    continue
                v = net(
                    src,
                    None,
                    None,
                    m[i],
                    d,
                    float(f[i]),
                    strength=RADIUS,
                    samples=32,
                    scheme="split",
                    adjacent=pair(m, i, dist),
                    response=response if st["angular"] else None,
                    **flags,
                )["adaptive"]
                result = single(src[:, :, ::-1], v, used, g)
                with path.open("xb") as fp:
                    np.save(fp, result)
            if key(code, 16, j).exists():
                x, y, w, h = rect(code, j)
                with np.load(key(code, 16, j)) as previous:
                    a = frame(base, code, "single", j)[y : y + h, x : x + w]
                    np.testing.assert_array_equal(a, previous["single"])
                checked += 1
            if j % 10 == 0:
                print(code, j, round(time.monotonic() - start, 2), flush=True)
        assert checked == st["frames"]
        print(code, "verified", checked, flush=True)


def temporal(base):
    from evaluate_davis_vepi import author_module
    from route3_ff_atb_review import SIZES

    from route3_ff_motion.scores import average, full_measure
    from route3_ff_motion.validation import check_annotation

    author = author_module(json.loads((ROOT / "configs/davis-eval-v2.json").read_text()))
    for code in FOUR:
        path = HOME / f"{code}-temporal.json"
        if path.exists():
            continue
        rows = []
        previous = None
        for j in range(1, SIZES[code] + 1):
            raw = cv2.imread(str(OUT / code / f"input/{j:05}.png"))[:, :, ::-1]
            images = {k: frame(base, code, k, j) for k in (ARMS + ("first",) if code == "goat" else ARMS)}
            gt, support = check_annotation(code, j)
            flow = None
            if j > 1:
                with np.load(origin(code).parent / f"flow-{code}/{j - 1:02}.npz") as data:
                    flow = data["p"], data["valid"]
            measures, previous = full_measure(raw, distance(gt), images, previous, flow)
            ref = author.edge_map(cv2.resize(raw[:, :, ::-1], (1024, 576), interpolation=cv2.INTER_AREA))
            for k, v in images.items():
                s = cv2.resize(v[:, :, ::-1], (1024, 576), interpolation=cv2.INTER_AREA)
                measures[k]["vepi"] = float(author.correlation(ref, author.edge_map(s), support))
            rows.append(measures)
        put(path, dict(frames=len(rows), summary=average(rows), per_frame=rows))
        print(code, [round(v["temporal"], 4) for v in average(rows).values()], flush=True)


def vepi(base):
    import imageio_ffmpeg
    from evaluate_davis_vepi import author_module, scores

    config = json.loads((ROOT / "configs/davis-eval-v2.json").read_text())
    assert imageio_ffmpeg.__version__ == config["vepi"]["codec"]["imageio_ffmpeg"]
    version = author_module(config)
    for code in FOUR:
        path = HOME / f"{code}-vepi.json"
        if path.exists():
            continue
        name = "blackswan" if code == "swan" else code
        for i in range(25):
            ref = cv2.imread(str(ROOT / config["derived"] / f"eval/{name}/rgb/{i:05}.jpg"))
            np.testing.assert_array_equal(
                cv2.resize(ref, (1280, 720), interpolation=cv2.INTER_AREA),
                cv2.imread(str(OUT / code / f"input/{i + 1:05}.png")),
            )
        result = {}
        for arm in ARMS + ("first",) if code == "goat" else ARMS:
            with tempfile.TemporaryDirectory(dir=base) as work:
                work = Path(work)
                for i in range(25):
                    x = frame(base, code, arm, i + 1, small=True)
                    assert cv2.imwrite(
                        str(work / f"{i:05}.png"), x[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
                    )
                item = scores(config, name, work, work / "test.mp4", version)
                assert item["unmodified_author_entrance_equal"]
                result[arm] = item
        old = ROOT / f"outputs/route3-ff-ppt-metrics-2026-12-16/davis/{name}/ATB_W4/diagnostics.json"
        np.testing.assert_allclose(
            result["ATB"]["VEPI_public_mp4"], json.loads(old.read_text())["VEPI_public_mp4"], rtol=0, atol=1e-7
        )
        put(path, result)
        print(code, [round(a["VEPI_public_mp4"], 6) for a in result.values()], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("temp", type=Path)
    parser.add_argument("operation", choices=("render", "temporal", "vepi"))
    args = parser.parse_args()
    HOME.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    {"render": render, "vepi": vepi, "temporal": temporal}[args.operation](args.temp)
