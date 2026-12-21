"""Local assets for Query inference. Only resolve files used by the selected route."""

import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
PORTABLE = MODELS / "ours/query/portable"


def add_paths(parser):
    paths = parser.add_argument_group("local inference assets")
    paths.add_argument("--weights", type=Path, default=PORTABLE,
                       help="Learned .pt directory (default: models/ours/query/portable)")
    paths.add_argument("--third-party", type=Path,
                       default=os.environ.get("QUERY_THIRD_PARTY", ROOT.parent / "third_party"),
                       help="External source bundles (default: QUERY_THIRD_PARTY or ../third_party)")
    paths.add_argument("--dp2-root", type=Path, help="Depth Pro 2 bundle containing repo/src and weights")
    paths.add_argument("--dp2-weights", type=Path, help="Directory of original DP2 preset files")
    paths.add_argument("--sam2-root", type=Path, help="SAM 2.1 bundle containing the sam2 repository")
    paths.add_argument("--sam2-checkpoint", type=Path, help="SAM 2.1 Hiera Large checkpoint")
    paths.add_argument("--dinov2-repo", type=Path)
    paths.add_argument("--dinov2-checkpoint", type=Path, help="DINOv2 ViT-S/14 checkpoint")
    paths.add_argument("--raft-checkpoint", type=Path, help="RAFT Large C_T_SKHT_V2 checkpoint")
    paths.add_argument("--vda-repo", type=Path)
    paths.add_argument("--vda-checkpoint", type=Path, help="Frozen VDA ViT-L checkpoint")
    paths.add_argument("--vda-python", type=Path,
                       default=os.environ.get("VDA_PYTHON", ROOT.parent / "envs/conda-magicbokeh/bin/python"))
    paths.add_argument("--atb-python", type=Path,
                       default=os.environ.get("ATB_PYTHON", ROOT.parent / "envs/conda-any2bokeh/bin/python"))


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing inference asset: {path}")
    return path


def add_source(repo, package, deps=None):
    """Prefer the selected checkout over site-packages, including in a reused interpreter."""
    repo = repo.resolve()
    package_dir = repo / package
    if not (package_dir / "__init__.py").is_file():
        raise FileNotFoundError(f"Missing source directory: {package_dir}")
    loaded = sys.modules.get(package)
    if loaded is not None and Path(loaded.__file__).resolve().parent != package_dir.resolve():
        raise ImportError(f"{package} already loaded from another checkout: {loaded.__file__}")
    sys.path.insert(0, str(repo))
    if deps is not None and deps.is_dir():
        sys.path.insert(1, str(deps))


def load_raft(checkpoint=None):
    import torch
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    weights = Raft_Large_Weights.C_T_SKHT_V2
    if checkpoint is None:
        home = Path(os.environ.get("TORCH_HOME", MODELS / "metrics"))
        checkpoint = home / "hub/checkpoints" / Path(weights.url).name
    # Pin explicit files to the same SHA-256 prefix used by torchvision's weight URL.
    expected = Path(weights.url).stem.rsplit("-", 1)[-1]
    with require_file(checkpoint).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if not digest.hexdigest().startswith(expected):
            raise ValueError(f"Expected RAFT Large C_T_SKHT_V2 weights: {checkpoint}")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    net = raft_large(weights=None)
    net.load_state_dict(state, strict=True)
    return net.cuda().eval(), weights.transforms()
