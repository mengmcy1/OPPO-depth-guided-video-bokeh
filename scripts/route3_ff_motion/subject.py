"""First-click proposal audit without new prompts, followed by separate GT scoring."""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, origin, put
from route3_ff_expand import read

from route3_ff_motion.cache import RUN
from route3_ff_motion.new import NEW, POINTS
from route3_ff_motion.validation import check_annotation
from src.ff_subject import SubjectSelection

DEST = RUN / "subject"
FIXED = {"dog": (0.43, 0.4), "swan": (0.4, 0.66), "goat": (0.537, 0.48), "libby": (0.447, 0.524)}


def sources():
    for code, point in FIXED.items():
        yield code, origin(code), "tracked-rgb", point
    for code in POINTS:
        root = NEW / code
        yield code, root, "sam-source", read(root / "areas.json")["point"]
    yield "horse", RUN / "horse", "sam-source", read(RUN / "horse/run.json")["point"]
    for t in ["movies", "tilt"]:
        for root in sorted((RUN / t).glob("*-??")):
            if (root / "clip.json").exists():
                yield root.name, root, "sam", read(root / "clip.json")["point"]


def attach(net, state, point, whole):
    sel = SubjectSelection(point, whole)
    hook = net.sam_mask_decoder.register_forward_hook(sel)
    try:
        xy = np.float32([point]) * [1279, 719]
        _, _, masks = net.add_new_points_or_box(
            state, frame_idx=0, obj_id=1, points=xy, labels=np.ones(1, np.int32)
        )
    finally:
        hook.remove()
    return sel.info, masks[0, 0].float().cpu().numpy() > 0


@torch.inference_mode()
def probe(bundle, whole):
    sys.path.extend([str(bundle / "sam2"), str(bundle / "deps")])
    from sam2.build_sam import build_sam2_video_predictor

    model = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        str(bundle / "sam2.1_hiera_large.pt"),
        device="cuda",
        apply_postprocessing=False,
    )
    start = time.monotonic()
    DEST.mkdir(exist_ok=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for code, root, src, point in sources():
            target = DEST / (code + ".json")
            if target.exists():
                continue
            state = model.init_state(str(root / src), offload_video_to_cpu=True)
            info, first = attach(model, state, point, whole)
            old = np.load(root / "track.npz")["masks"]
            info["first_changed"] = int(np.sum(first != old[0]))
            changed = info["initial"] != info["chosen"]
            if changed:
                masks = {}
                for i, _, logits in model.propagate_in_video(state):
                    masks[i] = logits[0, 0].cpu().float().numpy() > 0
                full = np.stack([masks[i] for i in range(len(old))])
                np.testing.assert_array_equal(first, full[0])
                path = DEST / (code + ".npz")
                if not path.exists():
                    np.savez_compressed(path, masks=full)
            else:
                np.testing.assert_array_equal(first, old[0])
            put(target, info)
            del state
            print(
                code,
                info["initial"],
                info["chosen"],
                np.round(info["area"], 4),
                np.round(info["score"], 3),
                round(time.monotonic() - start, 2),
                flush=True,
            )


def score():
    summary = {}
    for code, root, _, _ in sources():
        info = read(DEST / (code + ".json"))
        summary[code] = info
        if info["initial"] == info["chosen"]:
            continue
        old = np.load(root / "track.npz")["masks"]
        pred = np.load(DEST / (code + ".npz"))["masks"]
        if (root / "frames/000.npz").exists():
            ref = np.stack(
                [
                    np.load(root / "frames" / f"{i:03d}.npz")["subject"].astype("f") > 0.5
                    for i in range(len(old))
                ]
            )
        else:
            ref = np.stack(
                [
                    check_annotation("horsejump-low" if code == "horse" else code, i + 1)[0]
                    for i in range(len(old))
                ]
            )
        for name, m in [("old", old), ("new", pred)]:
            info[name] = float(np.mean((ref & m).sum((1, 2)) / (ref | m).sum((1, 2))))
        print(code, info["old"], info["new"])
    put(DEST / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=ROOT.parent / "ext-sam2-20261216")
    p.add_argument("--score", action="store_true")
    p.add_argument("--whole", action="store_true")
    args = p.parse_args()
    if args.whole:
        DEST = RUN / "whole"
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if args.score:
        score()
    else:
        probe(args.bundle, args.whole)
