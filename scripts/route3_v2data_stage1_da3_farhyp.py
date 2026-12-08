"""Paired full Stage 1 DA3 runs, using the frozen training schedule and reference pools."""
import argparse
from collections import Counter
from datetime import datetime
from functools import lru_cache, partial
from hashlib import sha256 as digest
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import torch

import route3_ovg_data as observations
from route3_v2data_B_batch import sha256, write_json
from route3_v2data_B_inputs import formal_unit
from route3_v2data_prior_ablation import OUT as ABLATION, AblationData, read
from route3_v2data_stage1 import SEED, TOTAL, batch_plan, model, phase_tiers, train
from route3_v2data_stage3a import thin_surface_ids
from route3_v2data_stage3a_prior_diagnostic import gt_regions
from route3_v2data_loader import MIX, ROOT
from src.ovg_far_hypothesis import (
    BCE_WEIGHT, COARSE_BINS, COARSE_MAX_M, COARSE_MIN_M, FINE_BINS, LOG_STEP, NEIGHBOR_CONFIDENCE,
    OCCLUSION_MARGIN, FarHypothesisOVGNet, diagnostic, selection_loss,
)

OUT = ROOT / "outputs/route3-v2data-stage1-da3-farhyp-2026-11-30-01"
RECORD = ROOT / "03_实验记录/records/route3-v2data-stage1-da3-farhyp-2026-11-30.json"
HISTORY = ROOT.parent / "route3-stage1-pair-20261122/outputs/route3-v2data-stage1-2026-11-22-01"
ORIGINAL = HISTORY / "1b/same-surface/checkpoints/step-030000.pt"
REF_BASES = tuple(range(0, 30_000, 5_000))
far_model = partial(model, network=FarHypothesisOVGNet)


def canonical(tier, key):
    return (tier, key) if tier == "B" else (tier, str(Path(key).resolve()))


def restored_schedule(selection):
    frozen = read(HISTORY / "paired-inventory.json")
    if frozen["seed"] != SEED:
        raise ValueError("The released Stage 1 seed and the frozen receipt seed differ")
    expected = {canonical(tier, key) for tier, key in selection}
    observed = {canonical(tier, key) for tier, rows in frozen["items"].items() for _, key, _ in rows}
    if observed != expected:
        raise ValueError(f"The prior cache and historical training windows differ: "
                         f"{len(observed-expected)} historical only, {len(expected-observed)} cache only")
    return frozen


def data_for(arm, output=None):
    selection = read(ABLATION / "training-windows.json")["usable"]
    # TrainingData paths point into this checkout. Resolve the corresponding
    # old paths once and preserve the historical ordering within each tier.
    from route3_v2data_loader import TrainingData

    roster = TrainingData()
    windows = {(tier, key) for tier, rows in roster.items.items() if tier != "A" for _, key, _ in rows}
    by_path = {canonical(tier,key):key for tier,key in windows}
    if len(by_path) != len(windows):
        raise ValueError("Ambiguous window alias in current training registry")
    translated = [(tier, by_path[canonical(tier,key)]) for tier,key in selection]
    if arm == "R6b":
        from route3_v2data_da3_translation import TranslationData
        inventory = TranslationData(ABLATION,"R6",translated,output)
        historical = read(ABLATION/"training/paired-inventory.json")
    else:
        inventory = AblationData(ABLATION,"R5",translated)
        historical = restored_schedule(selection)
    @lru_cache(maxsize=None)
    def mapped(tier, key):
        return by_path[canonical(tier,key)]
    def convert(rows):
        return [(tier,mapped(tier,key),idx) for tier,key,idx in rows]
    for tier, rows in historical["items"].items():
        translated_rows = convert(rows)
        if set(translated_rows) != set(inventory.items[tier]):
            raise ValueError(f"The complete historical frame schedule changed for {tier}")
        inventory.items[tier] = translated_rows
    inventory.g_groups = [convert(group) for group in historical["g_groups"]]
    return inventory


def seal_reference_pools(output, inventory):
    sources, used = {}, set()
    dest = output / "training/reference-pools"
    dest.mkdir(parents=True,exist_ok=True)
    for step in REF_BASES:
        source = HISTORY / "reference-pools" / f"step-{step:06d}.json"
        source_bytes = source.read_bytes()
        value = read(source)
        if value["step"] != step or not set(value["scene_ids"]).issubset(inventory.b):
            raise ValueError(f"Invalid historical pool {source.name}")
        target = dest / source.name
        if not target.is_file():
            target.write_bytes(source_bytes)
        if target.read_bytes() != source_bytes:
            raise ValueError(f"Sealed optical pool mismatch: {target}")
        used.update(value["scene_ids"])
        sources[source.name] = dict(scenes=len(value["scene_ids"]),sha256=sha256(source))
    # Lightweight references must still be readable from their recorded roots.
    from route3_v2data_stage1 import complete_optical
    if used - set(complete_optical(inventory)):
        raise ValueError("A historical optical scene lost its registered F2 or optical references")
    return sources


def seal(output):
    inventory = data_for("A")
    pools = seal_reference_pools(output, inventory)
    selection = read(ABLATION / "training-windows.json")["usable"]
    original_hash = sha256(ORIGINAL)
    if not original_hash.startswith("dfb1d7e5"):
        raise ValueError("The released Stage 1 checkpoint is unexpected")
    config = dict(at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        stage="configured", source_ablation="27af4af", official_geometry_sha256=original_hash,
        ablation_training_manifest_sha256=sha256(ABLATION/"training-windows.json"),
        original_inventory_sha256=sha256(HISTORY/"paired-inventory.json"), seed=SEED, ema=.999,
        training_windows=dict(Counter(tier for tier,_ in selection)), optical_reference_pools=pools,
        steps=dict(A=[30_000,30_000], B=[30_000,30_000], R6b=[5_000,5_000]), mix=MIX,
        variants={"A":"DA3 provided; unchanged R5 input interface",
                  "B":"A plus discrete far hypothesis and supervised full-resolution selection",
                  "R6b":"Estimated DA3 poses with validated translation scale, sensor intrinsics"},
        far=dict(coarse_depth_m=[COARSE_MIN_M,COARSE_MAX_M],coarse_bins=COARSE_BINS,
            coarse_neighbor_depth_ratio=float(np.exp(LOG_STEP)),fine_bins=FINE_BINS,
            fine="Eight log-uniform hypotheses within half a coarse interval around its winner on each side.",
            match="Original normalized descriptors and mean neighbor correlation. Fine argmax with a softmax straight-through gradient.",
            search_resolution="Quarter resolution on all static pixels. Full-resolution selector uses native decoded features.",
            occlusion=dict(neighbor_confidence=NEIGHBOR_CONFIDENCE,depth_margin=OCCLUSION_MARGIN,
                           rejected_count="Coarse bins visible in at least one neighbor but rejected by all visible neighbors."),
            selector="64 decoder features + 10 depth/evidence channels, 1x1 conv 16, GELU, 1x1 logit, initial logit bias -2.",
            train="Soft mixture of local and far before the existing geometry head and residual protection.",
            infer="Hard s>0.5; defaults to local where no far candidate survives.",
            loss=dict(weight=BCE_WEIGHT,definition="BCE on valid GT pixels and supported far proposals. Compare pre-head inverse-depth absolute errors. Ties choose local. R has no GT selector supervision."),
            training_diagnostic="B samples with rods within the first ten attempts of each 250-step interval.",
            residual_protection="Existing rule and anchoring to the original fused DA3 inverse depth."),
        evaluation=dict(development=15,legacy=3,test=0,frames=[1,30,60],stops=[1.4,2.0],focus=["P","G"],
                        render="Fixed visible surfels and F2 with 64 pupil rays. No learned hidden layer."),
        r6b=dict(scale_range=[.25,4.], track="Adjacent observed RGB KLT tracks with a forward-backward check",
            split="Alternate adjacent frame pairs for fitting and held-out evaluation", threshold=">=0.10 px and >=5% held-out median reprojection improvement, at least 32 tracks on each side",
            use_sensor_intrinsics=True, frozen_schedule="R5/R6 ablation 10k training inventory and step-000000 reference pool"))
    from route3_v2data_stage1 import ONE_A, ONE_B, RECORD as STAGE1_RECORD
    config["learning_rates"] = dict(phase1a=ONE_A["learning_rate"], phase1b=ONE_B["learning_rate"])
    config["same_surface_weight"] = read(STAGE1_RECORD)["same_surface_weight"]["selected"]
    write_json(output/"run-config.json",config)
    write_json(RECORD,config)
    print("DA3_SEALED",config["training_windows"],{k:v["scenes"] for k,v in pools.items()},flush=True)


@lru_cache(maxsize=192)
def checked_thin(name):
    return thin_surface_ids(formal_unit(name))


def extra_objective(prediction, batch, item, step):
    proposals = prediction.get("far_hypothesis")
    tier, scene, index = item
    if proposals is None or tier == "R":
        return prediction["inverse1"].sum() * 0., {}
    y = batch[1]
    if tier == "B":
        ref = observations.b_foreground_reference(scene, observations.TRAIN_FRAMES[index])
        depth = prediction["inverse1"].new_tensor(ref["gt"])[None]
        valid = y["valid"] & torch.as_tensor(ref["valid"],device=depth.device)[None]
    else:
        depth, valid = y["depth1"], y["valid"]
    bce, support = selection_loss(proposals,depth,valid)
    row = dict(far_bce=float(bce.detach()),far_bce_pixels=int(support.sum()))
    if tier == "B" and (step-1)%250 < 10 and (ids := checked_thin(scene)):
        masks,_ = gt_regions(ref,ids)
        row["pathways"] = {tag:diagnostic(proposals,depth,valid & torch.as_tensor(masks[k],device=depth.device)[None])
                           for tag,k in (("rod","foreground"),("gap","gap_background"))}
        row["scene"],row["frame"] = scene,observations.TRAIN_FRAMES[index]
    return BCE_WEIGHT*bce,row


def qualify(output, arm, memory_gib):
    import os
    from time import monotonic

    from route3_v2data_dryrun import stage_objective
    from route3_v2data_stage1 import frozen_inventory

    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.set_per_process_memory_fraction(memory_gib * 2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    inv = data_for(arm)
    common = output/"training"
    frozen_inventory(inv,common)
    net = (far_model if arm=="B" else model)("cuda").train()
    initial = digest()
    for key,value in net.state_dict().items():
        if not key.startswith(("encoder.","far_selector.")):
            initial.update(key.encode())
            initial.update(value.detach().cpu().numpy().tobytes())
    reference = set(read(common/"reference-pools/step-000000.json")["scene_ids"])
    plan = next((item,spec,seed) for step,tier in enumerate(phase_tiers("1b"),1) if tier=="B"
                for item,spec,seed in [batch_plan(inv,"1b",step,tier,reference)] if spec is not None)
    item,spec,seed = plan
    gen = torch.Generator(device="cuda").manual_seed(seed)
    batch=inv.load(item,"cuda")
    t0=monotonic()
    out=net(batch[0],protect_residual=True,render_heads=False)
    terms,support,weights = stage_objective(net,inv,item,"1b",gen,spec=spec,prepared=(batch,out), f2_version="v1")
    chosen = read(output/"run-config.json")["same_surface_weight"]
    loss=sum((chosen if k=="same_surface" else weights[k])*v for k,v in terms.items())
    extra = {}
    if arm=="B":
        direct,extra = extra_objective(out,batch,item,1)
        loss += direct
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite paired qualification objective")
    loss.backward()
    norms = {k:float(torch.linalg.vector_norm(p.grad)) for k,p in net.named_parameters()
             if p.grad is not None and k.startswith(("far_selector.","geometry.","shared_view."))}
    if not all(np.isfinite(v) for v in norms.values()):
        raise FloatingPointError("Nonfinite paired qualification gradients")
    selector_norms = [v for k,v in norms.items() if k.startswith("far_selector.")]
    if arm=="B" and (not selector_norms or max(selector_norms)==0 or not extra["far_bce_pixels"]):
        raise ValueError("The new selector received no supervised gradient")
    torch.cuda.synchronize()
    details=dict(arm=arm,batch=item,loss=float(loss.detach()),terms={k:float(v.detach()) for k,v in terms.items()},
                 support=support,common_parameters_initial_sha256=initial.hexdigest(),grads=norms,
                 wall_seconds=monotonic()-t0,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                 peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,extra=extra,pid=os.getpid())
    write_json(output/f"qualification-{arm}.json",details)
    print("FAR_QUALIFIED", arm, details["peak_reserved_gib"], flush=True)


def run_training(output, arm, memory, threads):
    import fcntl

    common = output / ("training-r6b" if arm == "R6b" else "training")
    local = common / arm
    local.mkdir(parents=True,exist_ok=True)
    inventory = data_for(arm,output)
    if arm == "R6b":
        pool = common/"reference-pools"
        pool.mkdir(exist_ok=True)
        source=ABLATION/"training/reference-pools/step-000000.json"
        target=pool/source.name
        if not target.is_file():
            target.write_bytes(source.read_bytes())
        if sha256(target)!=sha256(source):
            raise ValueError("R6b must use the frozen R5/R6 10k reference pool")
        steps = 5000
    else:
        steps = TOTAL
    start_1b = local / "1a" / "checkpoints" / f"step-{steps:06d}.pt"
    with (local/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for phase,start in (("1a",None),("1b",start_1b)):
            if (local/phase/"checkpoints"/f"step-{steps:06d}.pt").is_file():
                continue
            args = SimpleNamespace(run=common,output=local/phase,phase=phase,branch="same-surface",
                                   steps=steps,start=start,memory_gib=memory,threads=threads)
            train(args,f2_version="v1",inventory=inventory,phase_steps=steps,network_factory=far_model if arm=="B" else model,
                  extra_objective=extra_objective if arm=="B" else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("seal","qualify","train","evaluate","calibrate","summarize","collect"))
    parser.add_argument("--arm",choices=("A","B","R6b","full"))
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--memory-gib",type=float,default=15.)
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--only",nargs="*",default=[])
    args=parser.parse_args()
    if args.action in ("qualify","train","evaluate") and not args.arm:
        parser.error("--arm is required")
    if args.arm=="full" and args.action!="evaluate":
        parser.error("The archived full arm is available only for supplementary panels")
    if args.action=="seal":
        seal(args.output)
    elif args.action=="qualify":
        qualify(args.output,args.arm,args.memory_gib)
    elif args.action=="train":
        run_training(args.output,args.arm,args.memory_gib,args.threads)
    elif args.action=="calibrate":
        from route3_v2data_da3_translation import calibrate
        calibrate(args.output)
    else:
        from route3_v2data_stage1_da3_farhyp_eval import collect, evaluate
        if args.action=="evaluate":
            evaluate(args.output,args.arm,args.only)
        else:
            collect(args.output,pair_only=args.action=="summarize")


if __name__=="__main__":
    main()
