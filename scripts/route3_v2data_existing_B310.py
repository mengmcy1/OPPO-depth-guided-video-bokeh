"""Seal a matched optical test of seven existing methods on the B310 inventory."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from PIL import Image

from route3_v2data_bokeh_dev15 import CAMFIX, ROOT, OUT as DEV15, arrays, read, write


OUT=ROOT/"outputs/route3-v2data-existing-methods-B310-2026-12-01"
RECORD=ROOT/"03_实验记录/records/route3-v2data-existing-methods-B310-2026-12-01.json"
FRAME=30
MAIN=("bokehme","mpib","drbokeh","SHARP","Flash3D","InfiniSplat-v2-provided","AnySplat")
FULL_CLOUD={"SHARP-full":"SHARP","Flash3D-full":"Flash3D"}
CORRECTED_MAIN=tuple(f"{method}-full" if f"{method}-full" in FULL_CLOUD else method for method in MAIN)
ATB="any2bokeh-native"
OPTIONAL=("deeplens","bokehdiff","magicbokeh")
REGIONS=("near_in_focus","far_recoverable","boundary_2px","full_image")
IDS=("f030-focus0-N1.4","f030-focus1-N1.4")
BOOTSTRAP=2000
SEED=20261201


def roster():
    from route3_v2data_B_inputs import library_unit_paths

    units=[(p,role) for role in ("training","development")
           for p in library_unit_paths("train" if role=="training" else "dev")]
    if Counter(r for _,r in units)!={"training":295,"development":15}:
        raise ValueError("B310 differs from the specified 295/15 released roster")
    scenes=[]
    for p,role in units:
        manifest=read(p/"manifest.json")
        if manifest["scene_id"]!=p.name or manifest["partition"]!=role:
            raise ValueError(f"Unexpected B310 manifest role: {p.name}")
        scenes.append(dict(scene=p.name,category=manifest["category"],partition=role))
    return scenes


def scene_cases(unit,partition):
    from route3_v2data_B_inputs import FORMAL_DATA
    from route3_v2data_loader import b_k16_cases, b_optical_cases

    if partition=="training":
        spec=[r for r in b_optical_cases(unit) if r["frame"]==FRAME and r["fstop"]==1.4]
        truth_root=FORMAL_DATA/"optical"/unit.name
    else:
        from route3_v2data_stage1_evaluate import development_cases
        original=development_cases(unit)
        spec=[dict(truth=unit/"labels"/f'{r["id"]}-optics.npz', focus=r["focus_m"],frame=FRAME,fstop=1.4)
              for r in original if r["frame"]==FRAME and r["fstop"]==1.4]
        truth_root=unit
    if len(spec)!=2:
        raise ValueError(f"Missing paired f030 optical truth for {unit.name}")
    k16=b_k16_cases(unit,FRAME)
    for r in spec:
        expected=r["truth"].stem.removesuffix("-optics")
        focus=int(expected.split("-")[1][-1])
        if not math.isclose(k16[focus]["focus"],r["focus"],abs_tol=1e-5):
            raise ValueError(f"K16 and Cycles nominal focal distances differ: {unit.name}/{expected}")
        yield dict(id=expected,frame=FRAME,focus_m=r["focus"],focus_index=focus,fstop=1.4),truth_root


def prep_job(args):
    import torch
    from route3_ovg_subpixel import TRAIN_FRAMES
    from route3_v2data_B_inputs import FORMAL_DATA, cameras, observed_rgb, to_srgb8
    from route3_v2data_ffgs import disp, reference, score_support
    from route3_v2data_stage1_evaluate import near_subject, p2_focus
    from route3_v2data_stage2_eval import optical_target

    output,meta=args
    scene,part=meta["scene"],meta["partition"]
    unit=FORMAL_DATA/"units"/part/scene
    dest=output/"inputs"/scene/f"f{FRAME:03d}"
    if dest.with_suffix(".json").is_file():
        return read(dest.with_suffix(".json"))
    K,poses=cameras(unit)
    truth=reference(unit,scene,FRAME,K)
    support=output/"optical-support"/scene/f"f{FRAME:03d}.npz"
    skip=[]
    fields={}
    ready=[]
    optical_samples=[]
    for case,optical_root in scene_cases(unit,part):
        key=case["id"]
        with np.load(optical_root/"labels"/f"{key}-optics.npz") as optical:
            if optical["aperture_xy"].shape!=(64,2):
                raise ValueError(f"Expected 64 pupil positions for {scene}/{key}")
        optical_samples.append(key)
        subject=near_subject(truth["gt"],truth["valid"],K,case["focus_m"])
        ground=p2_focus(truth["gt"],subject)
        if ground is None:
            skip.append(dict(case=key,reason="No valid shared GT focus subject"))
            continue
        pixels=score_support(unit,scene,case,truth,K)
        fields.update({f"{key}/{k}":v for k,v in pixels.items()})
        fields[f"{key}/truth"]=optical_target(optical_root,scene,case)
        fields[f"{key}/subject"]=subject
        ready.append(dict(case,gt_focus=ground))
    fields["skips"]=np.asarray(json.dumps(skip))
    arrays(support,**fields)
    background=truth["valid"]&~np.isin(truth["object_id"],truth["foreground"])
    target=observed_rgb(unit,FRAME)
    arrays(dest.with_suffix(".npz"),rgb=disp(torch.from_numpy(target)),K=K,gt=truth["gt"],background=background)
    folder=output/"input"/scene
    folder.mkdir(parents=True,exist_ok=True)
    for f in TRAIN_FRAMES:
        image=folder/f"f{f:03d}.png"
        if not image.is_file():
            rgb=target if f==FRAME else observed_rgb(unit,f)
            Image.fromarray(to_srgb8(rgb)).save(image)
    indices=np.asarray(TRAIN_FRAMES)-1
    arrays(folder/"cameras.npz",frames=np.asarray(TRAIN_FRAMES),K=np.repeat(K[None],len(indices),axis=0),c2w=poses[indices])
    result=dict(**meta,cases=ready,skips=skip,expected_cases=optical_samples)
    write(dest.with_suffix(".json"),result)
    return result


def prepare(output,pilot_only):
    from route3_ovg_subpixel import TRAIN_FRAMES

    plan=roster()
    grouped={}
    for r in plan:
        if r["partition"]=="training":
            grouped.setdefault(r["category"],[]).append(r["scene"])
    # Fixed leading scene per category for timing, independent of model score.
    pilot=[grouped[k][0] for k in sorted(grouped)[:5]]
    panels=[s for k in sorted(grouped) for s in grouped[k][:2]]
    write(output/"plan.json",dict(scenes=plan,pilot=pilot,panels=panels,views=TRAIN_FRAMES))
    first=[r for r in plan if r["scene"] in pilot]
    second=[r for r in plan if r["scene"] not in pilot]
    cv2.setNumThreads(1)
    start=monotonic()
    result=[]
    for index,rows in enumerate((first,second)):
        if pilot_only and index==1:
            break
        with ProcessPoolExecutor(max_workers=4,initializer=cv2.setNumThreads,initargs=(1,)) as pool:
            for j,value in enumerate(pool.map(prep_job,((output,r) for r in rows)),1):
                result.append(value)
                if j%10==0 or index==0:
                    print("B310_PREPARED",value["scene"],len(value["cases"]),round(monotonic()-start,1),flush=True)
        export_inventory=[dict(name=r["scene"],cohort=r["partition"],view_frames=TRAIN_FRAMES,
                               targets=[dict(frame=FRAME,cases=r["cases"])]) for r in result]
        write(output/"inventory.json",export_inventory)
        if index==0:
            write(output/"pilot-ready.json",dict(scenes=pilot,seconds=monotonic()-start))
    if not pilot_only:
        write(output/"prepared.json",dict(scenes=len(result),cases=sum(len(x["cases"]) for x in result),
                                         seconds=monotonic()-start))


def packets(output,selection=(),*,training_only=False):
    for r in read(output/"plan.json")["scenes"]:
        scene=r["scene"]
        if (selection and scene not in selection) or (training_only and r["partition"]!="training"):
            continue
        p=output/"inputs"/scene/f"f{FRAME:03d}.json"
        if p.is_file():
            yield scene,FRAME,p,read(p)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--pilot-only",action="store_true")
    a=parser.parse_args()
    prepare(a.output,a.pilot_only)
