"""Stage 1 prior ablation with the released mixture, labels and renderer."""
import argparse
from collections import defaultdict
import fcntl
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import route3_ovg_data as observations
from route3_ovg_1b_dl3dv import color_and_depth_mask, observed_input as r_observation
from route3_ovg_1c import aligned_input
from route3_ovg_subpixel import save_json
from route3_v2data_B_inputs import to_srgb8
from route3_v2data_G_priors import observation as g_observation
from route3_v2data_loader import ROOT, TrainingData, read
import route3_v2data_stage1 as stage1


OUT = ROOT / "outputs/route3-v2data-prior-ablation-da3-2026-11-30-01"
PHASE_STEPS = 5000
ACTIVE_SLOTS = {
    "R0": (0, 1, 2), "R1": (0, 1), "R2": (0, 2), "R3": (1, 2), "R4": (0,),
    "full": (0, 1, 2), "no-sharp": (1, 2), "no-depthsplat": (0, 2),
    "no-triangulation": (0, 1), "sharp-only": (0,),
}
DA3_MODES = {"R5": "provided", "R6": "estimated"}
DA3_SLOT = 1


def observation(tier, key, index, *, aligned=True):
    if tier == "B":
        load = aligned_input if aligned else observations.b_input
        return load(key, observations.TRAIN_FRAMES[index])
    if tier == "G":
        return g_observation(Path(key), index)
    if tier == "R":
        return r_observation(key, index)
    return observations.gc_input(key, index)


def view_ids(tier, key):
    if tier == "B":
        return list(range(len(observations.TRAIN_FRAMES)))
    meta = read(Path(key))
    if tier == "R":
        return meta["inputs"]
    return list(range(len(meta["rows"])))


def neighbor_ids(tier, key, index):
    if tier == "R":
        return sorted((i for i in view_ids(tier, key) if i != index), key=lambda i: (abs(i-index), i))[:2]
    return observations.neighbors(index, len(view_ids(tier, key)))


def cache_dir(root, tier, key):
    label = key if tier == "B" else Path(key).parent.name
    return root / "da3" / tier / label


@lru_cache(maxsize=12)
def load_da3(path):
    with np.load(path) as archive:
        return {k: archive[k] for k in archive.files}


def masked(row, slots):
    confidence = np.zeros_like(row["confidence"])
    confidence[list(slots)] = row["confidence"][list(slots)]
    return dict(row, confidence=confidence)


def da3_observation(row, data, index, mode):
    pos = int(np.flatnonzero(data["indices"] == index).item())
    depth = np.zeros_like(row["depth"])
    confidence = np.zeros_like(row["confidence"])
    depth[DA3_SLOT] = data["depth"][pos]
    confidence[DA3_SLOT] = data["confidence"][pos]
    # Keep sensor intrinsics and the original camera-axis label convention.
    pose = data["pose"][pos] if mode == "estimated" else row["pose"]
    return dict(row, depth=depth, confidence=confidence, pose=pose)


@lru_cache(maxsize=128)
def da3_r_static(key, index, mode, root):
    data = load_da3(cache_dir(root,"R",key)/f"{mode}.npz")
    rows = [da3_observation(r_observation(key,i),data,i,mode)
            for i in [index,*neighbor_ids("R",key,index)]]
    first = rows[0]
    source = to_srgb8(first["rgb"])
    za = first["depth"][DA3_SLOT]
    static = np.zeros_like(za,dtype=bool)
    for other in rows[1:]:
        static |= color_and_depth_mask(source,to_srgb8(other["rgb"]),za,other["depth"][DA3_SLOT],
                                      first["K"],other["K"],first["pose"],other["pose"])
    return static & (za>0)


def adapted(inputs, item, arm, root):
    if arm in ("R0", "full"):
        return inputs
    tier, key, index = item
    ids = [index, *neighbor_ids(tier, key, index)]
    # SHARP is calibrated against DepthSplat in the original B cache. The
    # frozen sensitivity runs retain it, while the reduced training frontends
    # that exclude DepthSplat must use the native SHARP input.
    rows = [observation(tier, key, i, aligned=arm not in {"R2","R4"}) for i in ids]
    if arm in DA3_MODES:
        mode = DA3_MODES[arm]
        da3 = load_da3(cache_dir(root, tier, key) / f"{mode}.npz")
        rows = [da3_observation(row, da3, i, mode) for row, i in zip(rows, ids, strict=True)]
    else:
        rows = [masked(row, ACTIVE_SLOTS[arm]) for row in rows]
    updated = observations.input_record(rows[0], rows[1:])
    keys = ["prior_depth", "prior_conf", "neighbor_depth", "neighbor_conf"]
    if arm == "R6":
        keys.extend(("pose", "neighbor_pose"))
    if tier == "R" and arm in DA3_MODES:
        updated["motion"] = ~da3_r_static(key,index,DA3_MODES[arm],root)
        keys.append("motion")
    elif tier == "R" and 1 not in ACTIVE_SLOTS[arm]:
        # R has zero native support after removing DepthSplat. Static
        # evidence in that case is unknown and cannot authorize local matching.
        updated["motion"] = np.ones_like(updated["motion"])
        keys.append("motion")
    return dict(inputs, **{k: torch.as_tensor(updated[k][None], device=inputs[k].device,
                                            dtype=inputs[k].dtype) for k in keys})


def all_windows(inventory):
    for tier in ("B", "C", "G", "R"):
        for key in sorted({row[1] for row in inventory.items[tier]}):
            yield tier, key


def choose_windows(inventory, fraction):
    """Take an identical seeded fraction of the independent windows in every tier."""
    grouped = defaultdict(list)
    for tier, key in all_windows(inventory):
        grouped[tier].append(key)
    for tier, keys in grouped.items():
        rank = sorted(keys, key=lambda x: sha256(f"{stage1.SEED}:{tier}:{Path(x).parent.name if tier != 'B' else x}".encode()).digest())
        for key in rank[:max(1, round(fraction*len(keys)))]:
            yield tier, key


class AblationData(TrainingData):
    def __init__(self, root, arm, selected):
        super().__init__()
        self.root = root
        self.arm = arm
        selected = set(selected)
        for tier in ("B", "C", "G", "R"):
            self.items[tier] = [row for row in self.items[tier] if (tier, row[1]) in selected]
        self.b = {key: value for key, value in self.b.items() if ("B", key) in selected}
        g_groups = [[r for r in group if ("G", r[1]) in selected] for group in self.g_groups]
        self.g_groups = [group for group in g_groups if group]
        if any(not self.items[tier] for tier in ("B", "C", "G", "R")):
            raise ValueError("The common DA3-ready inventory must contain every Stage 1 tier")

    def load(self, item, device):
        batch = super().load(item, device)
        return (adapted(batch[0], item, self.arm, self.root), *batch[1:])


def train(root, arm, memory, threads):
    plan = read(root / "training-windows.json")
    inventory = AblationData(root, arm, map(tuple, plan["usable"]))
    common = root / "training"
    local = common / arm
    destination = local / "1a" / "checkpoints" / f"step-{PHASE_STEPS:06d}.pt"
    local.mkdir(parents=True,exist_ok=True)
    with (local/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for phase, start in (("1a", None), ("1b", destination)):
            final = local / phase / "checkpoints" / f"step-{PHASE_STEPS:06d}.pt"
            if final.is_file():
                continue
            args = SimpleNamespace(run=common, output=local/phase, phase=phase, branch="same-surface",
                                   steps=PHASE_STEPS, start=start, memory_gib=memory, threads=threads)
            stage1.train(args, f2_version="v1", inventory=inventory, phase_steps=PHASE_STEPS)


def freeze(root, budget_hours):
    inventory = TrainingData()
    qualification = read(root / "da3-qualification.json")
    unit_seconds = qualification["combined_seconds_by_tier"]
    sizes = defaultdict(int)
    for tier, _ in all_windows(inventory):
        sizes[tier] += 1
    estimate = sum(sizes[tier]*unit_seconds[tier] for tier in sizes)
    fraction = min(1., budget_hours*3600/estimate)
    plan = dict(estimate_all_seconds=estimate, wall_budget_hours=budget_hours,
                fraction=fraction, tier_windows=dict(sizes), planned=list(choose_windows(inventory, fraction)))
    save_json(root / "da3-plan.json", plan)


def completed_inventory(root):
    plan = read(root / "da3-plan.json")
    usable, skipped = [], []
    for tier, key in plan["planned"]:
        directory = cache_dir(root, tier, key)
        missing = [mode for mode in DA3_MODES.values() if not (directory/f"{mode}.npz").is_file()]
        if missing:
            failure = directory / "failure.json"
            reason = read(failure)["reason"] if failure.is_file() else "No completed DA3 output"
            skipped.append(dict(tier=tier, window=key, missing=missing, reason=reason))
        else:
            usable.append((tier, key))
    save_json(root / "training-windows.json", dict(usable=usable, skipped=skipped))
    if set(tier for tier,_ in usable) != {"B","C","G","R"}:
        raise ValueError("A complete shared training split could not be built for every Stage 1 tier")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "seal", "train"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--arm", choices=tuple(f"R{i}" for i in range(7)))
    parser.add_argument("--memory-gib", type=float, default=24.)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--budget-hours", type=float, default=24.)
    cfg = parser.parse_args()
    if cfg.stage == "freeze":
        freeze(cfg.output, cfg.budget_hours)
    elif cfg.stage == "seal":
        completed_inventory(cfg.output)
    else:
        if cfg.arm is None:
            parser.error("--arm is required for training")
        train(cfg.output, cfg.arm, cfg.memory_gib, cfg.threads)
