"""Same top RGB point, with up to two other points in its DINO component.
No scoring metadata is used for tracking. SAM 2.1 interprets all points as
positive prompts for one tracked object on the first frame.
"""

import argparse
import time
from collections import Counter

import cv2
import numpy as np
import torch
from route3_ff_optics.data import dump

from .davis import RUN, SOURCE, names, rgb_only, scaled
from .inputs import save
from .more_inputs import MORE, codes, prompt_stem, read_rgb, sammodel, track
from .stats import paired, read
from .subjects import image_encoder, inputs, semantic_point


@torch.inference_mode()
def cluster(keys, prior="vda"):
    net = image_encoder("cpu")
    sam = sammodel()
    t0 = time.monotonic()
    for i, k in enumerate(keys):
        motion = k.startswith("take-")
        path = MORE / k if motion else RUN / "controls" / k
        if not motion and prior != "vda":
            raise ValueError("DP2 L is enabled for the additional motion set")
        meta = path / (prompt_stem(prior) + ".json")
        if meta.is_file():
            continue
        x, z = inputs(k, prior)
        positive = semantic_point(x, z, net, multiple=True)
        stored = (
            read(RUN / "clicks" / "vda" / (k + ".json"))["subject"]["joint"]
            if prior == "vda"
            else semantic_point(x, z, net)
        )
        if positive[0] != stored:
            raise ValueError((k, positive[0], stored))
        if len(positive) == 1 and prior == "vda":
            src = path / ("semantic-vda.json" if motion else "semantic.json")
            mask = np.load(src.with_suffix(".npy"))
            missing = read(src)["lost"]
        else:
            rgb = read_rgb(path) if motion else scaled(rgb_only(k))
            mask, missing = track(sam, path, rgb, positive)
        output = meta.with_suffix(".npy")
        if output.exists():
            np.testing.assert_array_equal(np.load(output), mask)
        else:
            save(output, mask)
        dump(meta, {"points": positive, "lost": missing, "source": prior + " + DINOv2-S/14 + motion"})
        print(i + 1, k, len(positive), len(missing), round(time.monotonic() - t0, 1), flush=True)


def quality(k):
    motion = k.startswith("take-")
    p = MORE / k if motion else RUN / "controls" / k
    source = p / ("semantic-vda.json" if motion else "semantic.json")
    prompts = read(p / "cluster.json")
    info = {
        "n": len(prompts["points"]),
        "lost_single": len(read(source)["lost"]),
        "lost_multi": len(prompts["lost"]),
    }
    for mode, file in (("single", source.with_suffix(".npy")), ("multi", p / "cluster.npy")):
        est = np.load(file, mmap_mode="r")
        if motion:
            gt = np.unpackbits(np.load(p / "masks.npy"), axis=2).astype(bool)
            if gt.shape != est.shape:
                raise ValueError(k)
        else:
            where = SOURCE / "eval" / k / "mask"
            gt = np.stack(
                [
                    cv2.resize(
                        cv2.imread(str(where / f"{i:05}.png"), 0),
                        (1024, 576),
                        interpolation=cv2.INTER_NEAREST_EXACT,
                    )
                    > 127
                    for i in range(len(est))
                ]
            )
            est = np.stack(
                [
                    cv2.resize(x.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
                    for x in est
                ]
            )
        v = (est & gt).sum((1, 2)) / np.maximum(1, (est | gt).sum((1, 2)))
        info[mode] = float(v.mean())
    return info


def report(keys, group):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(4) as ex:
        results = dict(zip(keys, ex.map(quality, keys), strict=True))
    data = {"counts": dict(Counter(r["n"] for r in results.values()))}
    selected = []
    for arm in ("single", "multi"):
        a = np.array([r[arm] for r in results.values()])
        selected.append(a)
        data[arm] = {
            "mean_iou": a.mean(),
            "median_iou": np.median(a),
            "under_0.1": int((a < 0.1).sum()),
            "lost_frames": sum(r["lost_" + arm] for r in results.values()),
        }
    data["paired"] = paired(selected[1], selected[0], bootstrap=True)
    print(data)
    dump(RUN / "metrics" / ("cluster-" + group + ".json"), {"summary": data, "clips": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["track", "score"])
    p.add_argument("set", choices=["davis", "more"])
    p.add_argument("--clips", nargs="+")
    p.add_argument("--prior", choices=["vda", "dpL"], default="vda")
    opt = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    keys = names() if opt.set == "davis" else codes()
    if opt.mode == "track":
        cluster(opt.clips or keys, opt.prior)
    elif opt.prior != "vda":
        p.error("Use auto_matched to score joint automatic DP2 L comparisons")
    else:
        report(keys, opt.set)
