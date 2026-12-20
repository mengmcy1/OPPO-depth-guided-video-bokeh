"""First-mask backward consistency on the raw video. No ground-truth access."""

import cv2
import numpy as np
import torch
from route3_ff_motion.camera_report import CODES
from route3_ff_motion.rack_atb import REAL, source
from route3_ff_optics.flow_cases import load_raft
from route3_ff_optics.motion import read_rgb

from src.ff_video_priors import revisit

from .inputs import DEST, raw_flow, save


@torch.inference_mode()
def run():
    net, transform = load_raft()
    for code in CODES + REAL:
        root = source(code)
        x = np.stack([read_rgb(root, j) for j in range(3)])
        with np.load(root / "track.npz") as z:
            m = z["masks"]
        flow = raw_flow(net, transform, x[0], x[1:]).cpu().numpy()
        a = revisit(m, flow)
        b = revisit(m, flow, strict=True)
        save(DEST / "revisit" / (code + ".npy"), np.stack([a[0], b[0]]))
        print(code, m[0].sum(), (a[0] ^ m[0]).sum(), (b[0] ^ m[0]).sum(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    run()
