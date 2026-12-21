"""Compatibility imports for the original frozen VDA evaluations."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ff_video_models import configure_gpu, load_video_depth_model
