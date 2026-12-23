"""Prepare the DAVIS scoring layout without copying full RGB frames.

The RGB links are available to the renderers. Indexed labels are converted
to the union required by the old VEPI protocol only in the scoring step.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from src.ff_video_io import dump

from .stats import read


def prepare(args):
    cases = read(args.root / "controls/plan.json")
    assert len(cases) == 40
    ready = []
    if args.labels:
        for row in cases:
            for p in ("vda", "dpL"):
                assert (args.root / "controls" / p / row["code"] / "accepted.json").is_file()
    for row in cases:
        k = row["code"]
        origin = args.raw / "JPEGImages/Full-Resolution" / k
        if len(list(origin.glob("*.jpg"))) != 25:
            if args.available:
                continue
            raise FileNotFoundError(origin)
        folder = args.root / "source/eval" / k
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / "rgb"
        if not dest.exists():
            dest.symlink_to(origin.resolve(), target_is_directory=True)
        assert dest.resolve() == origin.resolve() and len(list(dest.iterdir())) == 25
        stats = dict(clip=k)
        with Image.open(origin / "00000.jpg") as im:
            stats["wh"] = list(im.size)
        if args.labels:
            frames = []
            derived = folder / "mask"
            derived.mkdir(exist_ok=True)
            for i in range(25):
                label = args.raw / f"Annotations/Full-Resolution/{k}/{i:05}.png"
                with Image.open(label) as seg:
                    vals = np.array(seg)
                if vals.ndim != 2 or (vals == 255).any():
                    raise ValueError(("Review annotation IDs", k, i))
                if list(vals.shape[::-1]) != stats["wh"]:
                    raise ValueError((k, i, "size mismatch"))
                union = (vals > 0).astype("uint8") * 255
                dst = derived / label.name
                if dst.is_file():
                    with Image.open(dst) as im:
                        np.testing.assert_array_equal(np.asarray(im), union)
                else:
                    with dst.open("xb") as f:
                        Image.fromarray(union).save(f, format="PNG")
                frames.append(int((union > 0).sum()))
            stats.update(empty=sum(v == 0 for v in frames), min_area=min(frames))
        ready.append(stats)
    if args.labels:
        path = args.root / "source/labels.json"
        if path.is_file():
            assert ready == read(path)
        else:
            dump(path, ready)
    print("verified", len(ready), "labels", args.labels, "empty", sum(r.get("empty", 0) for r in ready))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--raw", type=Path, required=True)
    cli.add_argument("--labels", action="store_true")
    cli.add_argument("--available", action="store_true")
    prepare(cli.parse_args())
