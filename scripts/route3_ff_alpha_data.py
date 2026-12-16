"""Local mask-guided matting data. Li et al., Bridging Composite and Real, IJCV 2021 (AM-2k)."""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

RUN = ROOT / "outputs/route3-ff-alpha-2026-12-16"
MANIFEST = ROOT / "data/processed/route3-v2data-2026-11-20/A/manifest.json"
SEED = 161226


def records():
    data = json.loads(MANIFEST.read_text())["foreground"]
    a = {name: [x for x in data if x["source"] == "AM-2k" and x["split"] == name] for name in ["train", "dev"]}
    assert [len(a[k]) for k in a] == [717, 91]
    for field in ["key", "identity_group", "original_photo"]:
        assert len({r[field] for rows in a.values() for r in rows}) == 808
    return a


def load(r):
    rgb = cv2.imread(str(ROOT / r["original_photo"]))
    a = cv2.imread(str(ROOT / r["alpha_original"]), cv2.IMREAD_UNCHANGED)
    if a.ndim == 3:
        a = a[:, :, 0]
    assert a.shape == rgb.shape[:2] and a.dtype == np.uint8
    dims = tuple(round(n * 1024 / max(a.shape)) for n in a.shape[::-1])
    rgb = cv2.resize(rgb, dims, interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
    a = cv2.resize(a, dims, interpolation=cv2.INTER_AREA)
    # One reproducible positive point specifies the intended object. No contour prompt.
    dist = cv2.distanceTransform((a >= 128).astype("uint8"), cv2.DIST_L2, 5)
    assert dist.max() > 0
    pt = np.array([np.unravel_index(dist.argmax(), dist.shape)[::-1]], np.float32)
    return rgb, a, pt


@torch.inference_mode()
def prepare(bundle):
    sys.path.extend([str(bundle / "sam2"), str(bundle / "deps")])
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    data = records()
    net = build_sam2(
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        str(bundle / "sam2.1_hiera_large.pt"),
        device="cuda",
        apply_postprocessing=False,
    )
    p = SAM2ImagePredictor(net)
    out = RUN / "guides"
    out.mkdir(parents=True)
    report = {}
    t = time.monotonic()
    for split, rows in data.items():
        folder = out / split
        folder.mkdir()
        meta = []
        with ThreadPoolExecutor(6) as pool:
            for i in range(0, len(rows), 4):
                items = rows[i : i + 4]
                batch = list(pool.map(load, items))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p.set_image_batch([x[0] for x in batch])
                    masks, scores, _ = p.predict_batch(
                        point_coords_batch=[x[2] for x in batch],
                        point_labels_batch=[np.ones(1, np.int32) for x in batch],
                        multimask_output=True,
                    )
                for r, (rgb, a, pt), m, s in zip(items, batch, masks, scores, strict=True):
                    best = int(s.argmax())
                    coarse = m[best] > 0.5
                    assert coarse.shape == a.shape
                    name = r["asset_id"] + ".npy"
                    np.save(folder / name, np.dstack((rgb, coarse.astype("uint8") * 255, a)))
                    overlap = float((coarse & (a >= 128)).sum() / (coarse | (a >= 128)).sum())
                    meta.append(
                        {
                            "name": name,
                            "key": r["key"],
                            "click": pt[0].tolist(),
                            "score": float(s[best]),
                            "iou": overlap,
                        }
                    )
                if i % 80 == 0:
                    print(
                        split,
                        len(meta),
                        round(time.monotonic() - t, 2),
                        round(np.median([v["iou"] for v in meta]), 3),
                        flush=True,
                    )
        put(folder / "index.json", meta)
        report[split] = {"n": len(meta), "median_iou": float(np.median([v["iou"] for v in meta]))}
    report["wall"] = time.monotonic() - t
    report["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    put(out / "summary.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam-bundle", type=Path, required=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    prepare(parser.parse_args().sam_bundle)
