"""DAVIS verification. Only this scorer reads evaluation annotations."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from evaluate_davis_vepi import author_module, scores
from route3_ff_optics.data import ROOT, dump

from src.ff_alpha import distance

from .davis import RUN, SOURCE, names

BASE = ROOT / "outputs/davis-baselines-20260929/any2bokeh"


def load(p):
    return json.loads(p.read_text())


def frame(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    if bgr.shape[:2] != (576, 1024):
        bgr = cv2.resize(bgr, (1024, 576), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def temporal(a, b):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    f = dis.calc(a, b, None)
    inv = dis.calc(b, a, None)
    y, x = np.mgrid[: a.shape[0], : a.shape[1]].astype("f")
    uv = np.stack([x, y], -1) + f
    r = cv2.remap(inv, uv, None, cv2.INTER_LINEAR)
    ok = ((uv >= 0) & (uv < np.array([a.shape[1] - 1, a.shape[0] - 1], "f"))).all(2)
    return uv, ok & (np.linalg.norm(f + r, axis=2) < 1.5)


def texture(x):
    y = x.astype("f")
    return abs(y - cv2.blur(y, (3, 3)))


def regions(key, arms):
    path = RUN / "metrics" / "regional" / ("-".join(arms)) / f"{key}.json"
    if path.exists():
        return
    output = {"ATB": BASE / "predictions" / key, **{k: RUN / "renders" / k / key for k in arms}}
    lab = SOURCE / "eval" / key
    source_ids = {load(output[a] / "complete.json").get("track", "track") for a in arms}
    if len(source_ids) != 1:
        raise ValueError("Use a separate regional run for each track")
    source_id = source_ids.pop()
    initial = np.load(RUN / "controls" / key / (source_id + ".npy"), mmap_mode="r")

    def pictures(j):
        return {k: frame(d / f"{j:05}.png") for k, d in output.items()}

    metrics = region_metrics(lab, initial, pictures)
    dump(path, {"code": key, "track": source_id, **metrics})


def region_metrics(lab, initial, pictures):
    """The same scoring masks and temporal alignment for PNG and lossless array runs."""
    previous = None
    focus_iou = []
    areas = {"core": {}, "boundary": {}, "exterior": {}}
    for j in range(25):
        source = frame(lab / f"rgb/{j:05}.jpg")
        images = pictures(j)
        mask = cv2.imread(str(lab / f"mask/{j:05}.png"), 0)
        obj = cv2.resize(mask, (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 127
        proposed = (
            cv2.resize(initial[j].astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
        )
        focus_iou.append(float((proposed & obj).sum() / max(1, (proposed | obj).sum())))
        signed = distance(obj)
        masks = {"core": signed > 4, "boundary": abs(signed) <= 4, "exterior": signed < -20}
        hf = {k: texture(z) for k, z in dict(input=source, **images).items()}
        if previous:
            prev_src, prev_images, prev_masks = previous
            uv, valid = temporal(prev_src, source)
        for k, image in images.items():
            if previous:
                diff = image.astype("f") - source
                past = prev_images[k].astype("f") - prev_src
                err = abs(past - cv2.remap(diff, uv, None, cv2.INTER_LINEAR))
            for area, m in masks.items():
                value = areas[area].setdefault(k, np.zeros(5, "d"))
                value[:3] += [m.sum(), hf["input"][m].sum(dtype="d"), hf[k][m].sum(dtype="d")]
                if previous:
                    ok = valid & prev_masks[area]
                    value[3:] += [ok.sum(), err[ok].sum(dtype="d")]
        previous = source, images, masks
    report = {
        a: {
            k: {
                "texture": float(v[2] / max(1, v[1])),
                "change": float(v[4] / max(1, v[3])),
                "pixels": int(v[0]),
                "pairs": int(v[3]),
                "sums": v.tolist(),
            }
            for k, v in z.items()
        }
        for a, z in areas.items()
    }
    return {"iou": focus_iou, "areas": report}


def point_report(group, prior):
    from .more_inputs import MORE, codes

    selected = names() if group == "davis" else codes()
    entries = {}
    for code in selected:
        if group == "davis":
            m = cv2.imread(str(SOURCE / "eval" / code / "mask/00000.png"), 0) > 127
        else:
            m = np.unpackbits(np.load(MORE / code / "masks.npy", mmap_mode="r")[0], axis=1) > 0
        labels = cv2.resize(m.astype("uint8"), (1280, 720), interpolation=cv2.INTER_NEAREST_EXACT)
        depth = distance(labels > 0)
        proposed = load(RUN / "clicks" / prior / (code + ".json"))["subject"]
        if group == "davis":
            for tag, filename in (("given", "track"), ("given_motion", "motion-point")):
                proposed[tag] = load(RUN / "controls" / code / (filename + ".json"))["click"]
        else:
            proposed["given"] = load(MORE / code / "click.json")
        entries[code] = {k: float(depth[y, x]) for k, (x, y) in proposed.items()}
    scores = {}
    for mode in entries[selected[0]]:
        a = np.array([v[mode] for v in entries.values()])
        scores[mode] = {
            "n": len(a),
            "hit": int((a > 0).sum()),
            "inside4": int((a > 4).sum()),
            "median_inside_px": float(np.median(a)),
        }
    dest = RUN / "metrics" / "seeds" / f"{group}-{prior}.json"
    if not dest.exists():
        dump(dest, {"group": group, "prior": prior, "summary": scores, "margins": entries})
    else:
        assert load(dest)["summary"] == scores
    print(group, prior, scores)
    return scores


def main(args):
    cv2.setNumThreads(1)
    if args.task == "points":
        point_report(*args.arms)
        return
    cfg = load(ROOT / "configs/davis-eval-v2.json")
    if args.examples:
        from .davis import EXAMPLES

        seq = list(EXAMPLES)
    else:
        seq = names()
    root = RUN / "metrics"
    start = time.monotonic()
    if args.task == "regions":
        with ThreadPoolExecutor(args.workers) as pool:
            for i, _ in enumerate(pool.map(lambda key: regions(key, args.arms), seq)):
                if i % 5 == 4:
                    print(i + 1, time.monotonic() - start, flush=True)
    else:
        import imageio_ffmpeg

        if imageio_ffmpeg.__version__ != cfg["vepi"]["codec"]["imageio_ffmpeg"]:
            raise ValueError(imageio_ffmpeg.__version__)
        author = author_module(cfg)
        for arm in args.arms:

            def one(key, arm=arm):
                pred = RUN / "renders" / arm / key
                dest = root / "vepi" / arm / f"{key}.json"
                if dest.exists():
                    return
                if not (pred / "complete.json").is_file():
                    raise ValueError(pred)
                record = scores(cfg, key, pred, root / "mp4" / arm / f"{key}.mp4", author)
                dump(dest, record)

            with ThreadPoolExecutor(args.workers) as pool:
                for i, _ in enumerate(pool.map(one, seq)):
                    if i % 5 == 4:
                        print(i + 1, arm, round(time.monotonic() - start, 2), flush=True)
            a = [load(root / "vepi" / arm / f"{k}.json") for k in seq]
            print(arm, {x: np.mean([r[x] for r in a]) for x in ("VEPI_public_mp4", "VEPI_png")})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["regions", "vepi", "points"])
    p.add_argument("arms", nargs="+")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--examples", action="store_true", help="Only the four user-reviewed examples")
    main(p.parse_args())
