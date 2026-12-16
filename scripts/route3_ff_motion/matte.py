"""Research-only external comparison to SAM2Matting (Shen et al., 2026).

Use the authors' separate FudanCVL/SAM2Matting checkout and a Base+
checkpoint on PYTHONPATH, not the sam2 package used by the primary tracker.
No part of the main renderer imports this file. No ground-truth prompt.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from route3_ff_atb import OUT, ROOT, origin, put

RUN = ROOT / "outputs/route3-ff-motion-2026-12-17"


@torch.inference_mode()
def one(model, code, base):
    target = base / code
    target.mkdir()
    with np.load(origin(code) / "track.npz") as data:
        guide = data["masks"]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.monotonic()
    rows = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = model.init_state(video_path=str(OUT / code / "input"))
        model.reset_state(state)
        assert state["num_frames"] == len(guide)
        hint = torch.from_numpy(guide[0]).to(torch.float16).mul(20).sub(10)
        prompt = F.interpolate(hint[None, None], size=(256, 256), mode="bilinear", align_corners=False)
        model.add_new_mask(state, frame_idx=0, obj_id=1, mask=prompt.cuda())
        for i, _, _, coverage, _ in model.propagate_in_video(state):
            a = coverage.squeeze().float().cpu().numpy().clip(0, 1)
            assert a.shape == guide[i].shape and np.isfinite(a).all() and i == len(rows)
            np.save(target / f"{i + 1:03}.npy", a.astype("float16"))
            rows.append(
                {
                    "frame": i + 1,
                    "joint": int(((a >= 0.5) & guide[i]).sum()),
                    "either": int(((a >= 0.5) | guide[i]).sum()),
                    "possible": int(((a > 0.02) & (a < 0.98)).sum()),
                }
            )
    assert len(rows) == len(guide)
    torch.cuda.synchronize()
    rec = {
        "seconds": time.monotonic() - start,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "count": len(guide),
    }
    put(target / "run.json", {"summary": rec, "rows": rows})
    print(code, rec, flush=True)
    return rec


if __name__ == "__main__":
    from sam2.build_sam import build_sam2matting_video_predictor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--with-filling", action="store_true")
    args = parser.parse_args()
    if args.with_filling:
        import sam2
        from torch.utils.cpp_extension import load

        build = RUN / "component-build"
        build.mkdir(exist_ok=True)
        sam2._C = load(
            name="_C",
            sources=[str(Path(sam2.__file__).parent / "csrc/connected_components.cu")],
            build_directory=str(build),
        )
    torch.set_num_threads(2)
    net = build_sam2matting_video_predictor(
        "configs/sam2matting-sam2.1base+.yaml", str(args.weights), device="cuda"
    )
    dest = RUN / ("external-fill" if args.with_filling else "external")
    dest.mkdir(parents=True)
    put(dest / "summary.json", {c: one(net, c, dest) for c in ["dog", "goat", "swan", "libby"]})
