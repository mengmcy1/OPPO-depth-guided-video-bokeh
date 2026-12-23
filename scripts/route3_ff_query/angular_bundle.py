"""Make an optional inference directory without rewriting the existing preset."""

import argparse
from pathlib import Path

import torch

from .assets import PORTABLE
from .stats import read

FILES = ("plate", "motion", "light", "ordered", "near")


def check(path, ref):
    x = torch.load(path, map_location="cpu", weights_only=True)
    if x.keys() != ref.keys():
        raise ValueError(f"State dict keys differ for {path.name}")
    for k, v in x.items():
        if ref[k].shape != v.shape or ref[k].dtype != v.dtype or not torch.isfinite(v).all():
            raise ValueError(f"Invalid {path.name} tensor {k}")
    return sum(t.numel() for t in x.values()), sum(not torch.equal(ref[k], w) for k, w in x.items())


def export(root, base, dst):
    cfg = read(root / "config.json")
    done = read(root / "complete.json")
    if (
        root.parent.name != "motion"
        or cfg["steps"] != 2640
        or cfg["params"] != 79191
        or not done["seconds"] > 0
    ):
        raise ValueError("Incomplete candidate")
    if bool(cfg.get("update_plate")) != (root / "plate.pt").is_file():
        raise ValueError("Shutter state mismatch")
    sources = {k: base / (k + ".pt") for k in FILES}
    sources["motion"] = root / "ema.pt"
    if cfg.get("update_plate"):
        sources["plate"] = root / "plate.pt"
    if dst.resolve() == base.resolve():
        raise ValueError("Never overwrite the reference")
    weights = {}
    for k, f in sources.items():
        ref = torch.load(base / (k + ".pt"), map_location="cpu", weights_only=True)
        n, changes = check(f, ref)
        if k == "motion" and (n != 79191 or changes == 0):
            raise ValueError("No trained video head")
        if k == "plate" and cfg.get("update_plate") and not changes:
            raise ValueError("No shutter update")
        target = dst / (k + ".pt")
        if target.exists() and f.read_bytes() != target.read_bytes():
            raise FileExistsError(target)
        weights[k] = (ref, n, changes)
    dst.mkdir(parents=True, exist_ok=True)
    for k, f in sources.items():
        ref, n, changes = weights[k]
        path = dst / (k + ".pt")
        if not path.exists():
            with path.open("xb") as out:
                out.write(f.read_bytes())
        if (n, changes) != check(path, ref):
            raise ValueError(k)
        print(root.name, k, n, changes, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=PORTABLE)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--runs", nargs="+", required=True)
    args = cli.parse_args()
    for name in args.runs:
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(name)
        export(args.root / "motion" / name, args.base, args.out / name)
