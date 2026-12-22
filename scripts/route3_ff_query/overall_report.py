"""Offline overview, clip drill-down and matched visual evidence."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.ff_edge_repair import SELECTED

from .motion_sequence import unpack
from .motion_variants import PRIORS, frame_path
from .stats import read


def evidence(args):
    code = "take-18"
    source = args.data / "more" / code
    gt = np.load(source / "target.npy", mmap_mode="r")
    for p in PRIORS:
        for j in (17, 18, 19):
            current, opacity = unpack(frame_path(args.archive / "sequence", code, p, j - 1))
            with np.load(frame_path(args.previous / "sequence", code, p, j - 1)) as v:
                frame = current["motion_gs"] + v[SELECTED]
            with np.load(frame_path(args.visibility / "step-final", code, p, j - 1)) as v:
                if v["active"]:
                    frame += v["fixed"]
            raw = cv2.imread(str(source / f"input/{j:05}.png"))
            raw = cv2.resize(raw, (1024, 576), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            a = np.repeat(opacity["motion_gs"][:, :, None], 3, -1)
            panel = np.hstack([x[112:392, 424:744] for x in [raw, gt[j - 1], frame, a]])
            path = args.out / f"take18-{p}-{j}.png"
            if path.exists():
                np.testing.assert_array_equal(cv2.imread(str(path))[:, :, ::-1], panel)
            else:
                assert cv2.imwrite(str(path), panel[:, :, ::-1])


def page(args):
    data = read(args.out / (args.out.name + ".json"))
    data.update(
        clips=read(args.out / "synthetic-clips.json"),
        footage=read(args.out / "real-clips.json"),
        seam=read(args.poles / "seams.json"),
    )
    for values in data["clips"].values():
        for row in values:
            row["scores"] = {
                k: {m: f for m, f in result.items() if m not in ("support", "temporal")}
                for k, result in row["scores"].items()
                if k in ("ATB", "previous", "step")
            }
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    html = Path(__file__).with_suffix(".html").read_text().replace("__PAYLOAD__", payload)
    with (args.out / "index.html").open("x") as f:
        f.write(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for root in ("archive", "previous", "data", "out", "poles", "visibility"):
        parser.add_argument("--" + root, type=Path, required=True)
    parser.add_argument("--evidence-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    evidence(args)
    if not args.evidence_only:
        page(args)
