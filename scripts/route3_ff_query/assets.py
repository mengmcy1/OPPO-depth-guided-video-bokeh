"""Local assets for Query inference. Only resolve files used by the selected route."""

import os
from pathlib import Path

# Keep the original loader imports available to callers of this module.
from src.ff_video_models import MODELS, ROOT, add_source, load_raft, require_file

# The frozen first export. Training starts from it and archived comparisons use it.
PORTABLE = MODELS / "ours/query/portable"
# What the official command loads. Only the cross-frame query differs from PORTABLE.
DEFAULT = MODELS / "ours/query/misalign-20261224"


def add_paths(parser):
    paths = parser.add_argument_group("local inference assets")
    paths.add_argument("--weights", type=Path, default=DEFAULT,
                       help="Learned .pt directory (default: models/ours/query/misalign-20261224)")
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
