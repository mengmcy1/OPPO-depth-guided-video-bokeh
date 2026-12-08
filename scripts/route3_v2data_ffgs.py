"""Fixed-view 3D Gaussian baselines with the frozen Route 3 lens evaluation."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np
import torch

from route3_ldr_u1r import model as lpips_model
from route3_ovg_1c_evaluate import case_frames
import route3_ovg_data as ovg
from route3_ovg_subpixel import ROOT, save_json, save_npz
from route3_sharp_s1 import OFFICIAL, WEIGHT, raster as center_render
from route3_upper_bound_evaluate import display, score
from route3_v2data_B_inputs import cameras, library_unit_paths, observed_rgb, to_srgb8
from route3_v2data_stage1_evaluate import development_cases, legacy_masks, near_subject, new_regions, p2_focus
from route3_v2data_stage2_eval import bands, f2_for, optical_target
from route3_v2data_stage3a import gpu_setup
from src.aperture_renderer import GaussianScene, aperture_disk
from src.c1_bokehme import region_sse
from src.ovg_optics import raster
from src.sharp_anchor import anchor

OUT = ROOT / "outputs/route3-v2data-ffgs-baselines-2026-11-30"
FRAMES = (1, 30, 60)
STOPS = (1.4, 2.)
METHODS = ("InfiniSplat-v2-provided", "InfiniSplat-v2-da3-pose", "AnySplat", "Flash3D", "SHARP")
NATIVE_CAMERA_METHODS = ("InfiniSplat-v2-da3-pose", "AnySplat", "Flash3D")
PANEL_SCENES = {"002": (30,), "003": (1, 30), "004": (30,), "005": (30,), "008": (30,)}
NATIVE = 512


def jobs():
    for unit in library_unit_paths("dev"):
        cases = development_cases(unit)
        for frame in FRAMES:
            yield "development", unit.name, frame, unit, None, [c for c in cases if c["frame"] == frame]
    for name, frame, entry, _, _, _, _, original, _ in case_frames():
        if frame not in FRAMES:
            continue
        cases = [dict(c["case"], focus_m=c["case"]["nominal_focus_m"],
                      focus_index=int(c["case"]["nominal_focus_m"] != 1.4))
                 for c in original if c["case"]["protocol"] == "P2" and c["case"]["fstop"] in STOPS]
        yield "legacy", name, frame, None, entry, cases


def legacy_camera(name, frame):
    path=ovg.PREVIOUS / "truth" / name / "geometry" / f"f{frame:03d}-center.npz"
    with np.load(path) as reference:
        return reference["K"].astype(np.float32),reference["camera_c2w"].astype(np.float32)


def inventories(output):
    """Store RGB inputs and OpenCV camera metadata only for the locked development cases."""
    from PIL import Image
    grouped = {}
    for cohort, name, frame, unit, _, cases in jobs():
        if name not in grouped:
            dest = output / "input" / name
            dest.mkdir(parents=True, exist_ok=True)
            if unit:
                k, poses = cameras(unit)
                ks = np.stack([k for f in ovg.TRAIN_FRAMES])
                poses = np.stack([poses[f-1] for f in ovg.TRAIN_FRAMES])
                images = [observed_rgb(unit, f) for f in ovg.TRAIN_FRAMES]
            else:
                ks, poses=map(np.stack,zip(*(legacy_camera(name,f) for f in ovg.TRAIN_FRAMES)))
                images=[ovg.b_input(name,f)["rgb"] for f in ovg.TRAIN_FRAMES]
            for f, rgb in zip(ovg.TRAIN_FRAMES, images, strict=True):
                path = dest / f"f{f:03d}.png"
                if not path.exists():
                    Image.fromarray(to_srgb8(rgb)).save(path)
            save_npz(dest / "cameras.npz", frames=np.asarray(ovg.TRAIN_FRAMES), K=ks.astype(np.float32),
                     c2w=poses.astype(np.float32))
            grouped[name] = dict(name=name, cohort=cohort, targets=[], view_frames=list(ovg.TRAIN_FRAMES))
        grouped[name]["targets"].append(dict(frame=frame, cases=cases))
    save_json(output / "inventory.json", list(grouped.values()))
    return grouped


def cloud_dir(output, method, name, frame):
    return output / "clouds" / method / name / f"f{frame:03d}"


def save_cloud(path, cloud, timing):
    path.mkdir(parents=True, exist_ok=True)
    fields = {k: v.detach().cpu() for k, v in vars(cloud).items()}
    pending = path / "cloud.part"
    torch.save(fields, pending)
    pending.replace(path / "cloud.pt")
    save_json(path / "inference.json", timing)


def sharp_model():
    sys.path.insert(0, str(OFFICIAL / "src"))
    from sharp.models import create_predictor, PredictorParams
    network = create_predictor(PredictorParams())
    network.load_state_dict(torch.load(WEIGHT, map_location="cpu", weights_only=True), strict=True)
    return network.eval().cuda().requires_grad_(False)


@torch.no_grad()
def sharp_cloud(net, rgb, K):
    from sharp.cli.predict import predict_image
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    raw = predict_image(net, to_srgb8(rgb), float(K[0, 0]), torch.device("cuda"))
    torch.cuda.synchronize()
    timing = dict(seconds=time.monotonic()-start, input_views=1,
                  peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                  peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    layers = torch.arange(2, device="cuda").repeat_interleave(raw.mean_vectors.shape[1]//2)
    return GaussianScene(raw.mean_vectors[0], raw.quaternions[0], raw.singular_values[0],
                         raw.opacities[0].reshape(-1), raw.colors[0], layers), timing


def observed_target(unit, name, frame):
    if unit:
        K, _ = cameras(unit)
        return observed_rgb(unit, frame), K
    raw = ovg.b_input(name, frame)
    return raw["rgb"],legacy_camera(name,frame)[0]


def reference(unit, name, frame, K):
    row = dict(ovg.b_foreground_reference(name, frame))
    if unit:
        label = unit / "labels" / f"f{frame:03d}-pinhole.npz"
    else:
        label = ovg.OUT / "B" / name / "pinhole-subpixels" / f"f{frame:03d}.npz"
    with np.load(label) as a:
        row["valid"] = row["valid"] & a["valid"]
        row["boundary"] = a["depth_boundary"].astype(bool)
    row["edge2"] = bands(row, {"valid_alpha": torch.ones((1, NATIVE, NATIVE), dtype=torch.bool),
                                "alpha": torch.ones((1, NATIVE, NATIVE))})[0]
    return row


def score_support(unit, name, case, ref, K):
    local = (new_regions(unit, case, ref["gt"], ref["valid"], K) if unit else
             legacy_masks(ovg.PREVIOUS / "truth" / name, case))
    key = "near_in_focus" if case["focus_index"] == 0 else "far_recoverable"
    return {"full_image": np.ones((NATIVE,NATIVE),bool), "boundary_2px": ref["edge2"],
            key: local["in_focus" if case["focus_index"] == 0 else "recoverable"]}


def cloud_subset(cloud, subset):
    return GaussianScene(**{k: v[subset] for k, v in vars(cloud).items()})


def disp(rgb):
    return display(rgb.detach().cpu().numpy())


def arrays_for(path):
    return GaussianScene(**torch.load(path, map_location="cuda", weights_only=True))


def aperture_image(cloud, K, focus, rays, background):
    # Average in linear RGB. Use sub-batches to keep K64 memory bounded.
    result = torch.zeros((NATIVE,NATIVE,3),device=K.device,dtype=K.dtype)
    for sub, fill in zip(rays.split(4),background.split(4),strict=True):
        result += raster(cloud,K,focus,sub,NATIVE,NATIVE,fill).clamp(0,1).sum(0)
    return disp(result/len(rays))


def anchored(cloud, K, fill, target, path):
    if path.is_file():
        return replace(cloud, colors=torch.load(path, map_location="cuda", weights_only=True)), load_json(path.with_suffix(".json"))
    result, audit = anchor(cloud, K, fill, target, False, lambda row: None, steps=1000)
    if audit["completed_updates"] != 1000:
        raise RuntimeError(audit["stop_reason"])
    torch.save(result.colors.detach().cpu(), path)
    save_json(path.with_suffix(".json"), audit)
    return replace(result, colors=result.colors.detach()), audit


def load_json(path):
    return json.loads(path.read_text())


def case_targets(cases, unit, name, ref, intrinsics, *, cache=None):
    if cache is not None and cache.is_file():
        with np.load(cache) as stored:
            rows=[]
            for case in cases:
                key=case["id"]
                if key+"/subject" not in stored:
                    continue
                area="near_in_focus" if case["focus_index"]==0 else "far_recoverable"
                masks={k:stored[key+"/"+k] for k in ("full_image","boundary_2px",area)}
                rows.append((case,stored[key+"/subject"],stored[key+"/truth"],masks))
            return rows,json.loads(stored["skips"].item())

    prepared,failure=[],[]
    for case in cases:
        try:
            subject = near_subject(ref["gt"],ref["valid"],intrinsics,case["focus_m"])
            truth = optical_target(unit,name,case)
            masks = score_support(unit,name,case,ref,intrinsics)
            prepared.append((case,subject,truth,masks))
        except (ValueError,KeyError,RuntimeError,FloatingPointError,OSError) as error:
            failure.append(dict(case=case["id"],focus_index=case["focus_index"],fstop=case["fstop"],error=str(error)))
    if cache is not None:
        fields={"skips":np.asarray(json.dumps(failure,ensure_ascii=False))}
        for case,subject,truth,masks in prepared:
            key=case["id"]
            fields[key+"/subject"]=subject
            fields[key+"/truth"]=truth
            fields.update({key+"/"+k:m for k,m in masks.items()})
        save_npz(cache,**fields)
    return prepared,failure


def frame_evaluation(output, job, method, cloud, timing, lpips, *, supplement_panels=False, camera=None):
    cohort, name, frame, unit, entry, cases = job
    rgb, intrinsics = observed_target(unit, name, frame)
    sensor_K = torch.as_tensor(intrinsics, device="cuda", dtype=torch.float32)
    K = sensor_K if camera is None else sensor_K.new_tensor(camera["K"])
    render_input = {"K": sensor_K[None], "rgb": torch.as_tensor(rgb.transpose(2,0,1)[None],device="cuda")}
    target = disp(render_input["rgb"][0].permute(1,2,0))
    ref = reference(unit, name, frame, sensor_K)
    dest = output / "evaluation" / method / name / f"f{frame:03d}"
    dest.mkdir(parents=True, exist_ok=True)
    center = K.new_zeros((1,2))
    with torch.no_grad():
        raw_rgb, raw_z, alpha = center_render(cloud,K)
        z, al = raw_z.cpu().numpy(),alpha.cpu().numpy()
        visible = ref["valid"] & np.isfinite(z) & (z>0) & (al>=.1) & (ref["gt"]>0)
        scale = float(np.median(ref["gt"][visible].astype(np.float32))/np.median(z[visible])) if visible.any() else None
        fill0 = f2_for(unit, entry, frame, render_input, 1., center, version="v1")[0]
    failure = []
    try:
        optimized,audit = anchored(cloud,K,fill0,K.new_tensor(target),dest/"anchored-colors.pt")
    except (RuntimeError,ValueError) as error:
        optimized,audit = None,None
        failure.append(dict(scale="both",appearance="anchored",error=str(error)))
        torch.cuda.empty_cache()
    layers = torch.unique(cloud.source_frames).tolist()
    has_front = len(layers) > 1 and layers[0] == 0 and method in {"SHARP","Flash3D"}
    full = np.ones((NATIVE,NATIVE),bool)
    panels = {}
    rows = []
    case_specs=[case for case in cases if not supplement_panels or case["fstop"]==1.4]
    cache=output/"optical-support"/name/f"f{frame:03d}.npz" if camera is not None and not supplement_panels else None
    targets,target_skips=case_targets(case_specs,unit,name,ref,intrinsics,cache=cache)
    failure.extend(target_skips)
    prepared=[(case,subject,truth,masks,aperture_disk(64,.05/(2*case["fstop"]),device="cuda",dtype=K.dtype))
              for case,subject,truth,masks in targets]
    keep_panel = cohort == "development" and frame in PANEL_SCENES.get(name.split("-")[1],())
    if keep_panel:
        panels.update(input=target, ground_depth=ref["gt"].astype(np.float32))
    with torch.no_grad():
        for appearance,raw in (("as-is",cloud),("anchored",optimized)):
            if raw is None:
                continue
            modes = [("native",1.)]
            if scale is None:
                failure.append(dict(scale="GT",appearance=appearance,error="No common visible depth"))
            else:
                modes.append(("GT",scale))
            for geometry,factor in modes:
                current = replace(raw,means=raw.means*factor,scales=raw.scales*factor)
                # Scaling about the target center preserves projected support at zero aperture.
                ze_rgb,depth,ze_alpha = center_render(current,K)
                depth = depth.cpu().numpy()
                own = np.where(ze_alpha.cpu().numpy()>=.1,depth,0)
                zero_full = disp(ze_rgb+(1-ze_alpha[...,None])*fill0)
                zero_front = disp(center_render(cloud_subset(current,current.source_frames==0),K)[0]) if has_front else None
                zero_unfilled = disp(ze_rgb) if camera is not None or not has_front else None
                zero = dict(combined=region_sse(zero_full,target,full),
                            visible=region_sse(zero_front,target,full) if has_front else None,
                            native_unfilled=region_sse(zero_unfilled,target,full) if zero_unfilled is not None else None)
                if keep_panel:
                    panels[f"{appearance}/{geometry}/depth"]=own.astype(np.float16)
                    panels[f"{appearance}/{geometry}/zero_combined"]=zero_full.astype(np.float16)
                    if has_front:
                        panels[f"{appearance}/{geometry}/zero_visible"]=zero_front.astype(np.float16)
                    if zero_unfilled is not None:
                        panels[f"{appearance}/{geometry}/zero_native_unfilled"]=zero_unfilled.astype(np.float16)
                for case,subject,truth,masks,offsets in prepared:
                    for mode,focus in (("P",p2_focus(own,subject)),("G",p2_focus(ref["gt"],subject))):
                        if supplement_panels and mode != "P":
                            continue
                        key = dict(case=case["id"], focus_index=case["focus_index"], fstop=case["fstop"],
                                   geometry=geometry, appearance=appearance, focus_mode=mode)
                        if focus is None or not np.isfinite(focus):
                            failure.append(dict(**key,error="No valid pixels for shared P2 subject"))
                            continue
                        try:
                            torch.cuda.synchronize()
                            start=time.monotonic()
                            fill=f2_for(unit,entry,frame,render_input,focus,offsets, version="v1")
                            prediction=aperture_image(current,K,focus,offsets,fill)
                            torch.cuda.synchronize()
                            elapsed=time.monotonic()-start
                            if not supplement_panels:
                                metrics=score(prediction,truth,masks,lpips)
                                rows.append(dict(**key,focus_m=focus,seconds=elapsed,metrics=metrics))
                            if keep_panel and case["fstop"]==1.4 and mode=="P":
                                panels[f"truth/{case['focus_index']}"]=truth.astype(np.float16)
                                for k,m in masks.items():
                                    panels[f"mask/{case['focus_index']}/{k}"]=m
                                panels[f"{appearance}/{geometry}/P/{case['focus_index']}"]=prediction.astype(np.float16)
                        except (ValueError,RuntimeError,FloatingPointError,OSError) as error:
                            failure.append(dict(**key,error=str(error)))
                            torch.cuda.empty_cache()
                rows.append(dict(geometry=geometry,appearance=appearance,kind="zero",metrics=zero))
    if panels:
        save_npz(dest/"panels.npz",**panels)
    if supplement_panels:
        return
    cameras = None
    if camera is not None:
        cameras = {"native":camera, "gt_scaled_c2w":None}
        if scale is not None:
            pose=np.array(camera["c2w"],dtype=np.float64)
            pose[:3,3]*=scale
            cameras["gt_scaled_c2w"]=pose.tolist()
    save_json(dest/"report.json",dict(cohort=cohort,scene=name,frame=frame,method=method,rows=rows,
              skips=failure,gt_scale=scale,gt_scale_pixels=int(visible.sum()),inference=timing,anchor=audit, cameras=cameras))


def evaluate(output, method, selection, *, supplement_panels=False, native_camera=False):
    gpu_setup(dict(training=dict(max_process_gpu_gib=12 if native_camera else 28)))
    torch.set_num_threads(2)
    lpips = None if supplement_panels else lpips_model()
    sharp = None
    for job in jobs():
        _,name,frame,unit,_,cases=job
        if selection and f"{name.split('-')[1]}/{frame}" not in selection:
            continue
        report=output/"evaluation"/method/name/f"f{frame:03d}"/"report.json"
        if supplement_panels:
            if frame not in PANEL_SCENES.get(name.split("-")[1],()) or (report.parent/"panels.npz").is_file():
                continue
        elif report.is_file():
            continue
        directory=cloud_dir(output,method,name,frame)
        try:
            if method=="SHARP" and not (directory/"cloud.pt").is_file():
                if sharp is None:
                    sharp = sharp_model()
                rgb,K=observed_target(unit,name,frame)
                cloud,timing=sharp_cloud(sharp,rgb,K)
                save_cloud(directory,cloud,timing)
            elif (directory/"cloud.pt").is_file():
                cloud=arrays_for(directory/"cloud.pt")
                timing=load_json(directory/"inference.json")
            elif (directory/"failure.json").is_file():
                raise RuntimeError(load_json(directory/"failure.json")["error"])
            else:
                raise FileNotFoundError("Inference cloud has not been exported")
            camera=load_json(directory/"camera.json") if native_camera else None
            frame_evaluation(output,job,method,cloud,timing,lpips,supplement_panels=supplement_panels,camera=camera)
            del cloud
        except (ValueError,KeyError,RuntimeError,FloatingPointError,OSError) as error:
            if supplement_panels:
                print("FFGS_PANEL_SKIP",method,name,frame,str(error),flush=True)
            else:
                save_json(report,dict(cohort=job[0],scene=name,frame=frame,method=method,
                                      rows=[],skips=[dict(scope="frame",error=str(error),cases=cases)]))
            torch.cuda.empty_cache()
        print("FFGS_FRAME",method,name,frame,report,flush=True)


@torch.inference_mode()
def our_panels(output):
    """Fill missing pixels for the v2@4k comparison panels. Metrics stay archived."""
    import route3_v2data_E0_v4_optics as optics
    from route3_v2data_E0_evaluate import EInputs

    gpu_setup(dict(training=dict(max_process_gpu_gib=12)))
    network = optics.query_net()
    model, tear, _ = optics.checkpoint("v2",4000,stitch=True)
    inputs = EInputs(optics.v3.MODE)
    archived = ROOT/"outputs/route3-v2data-E-query-2026-11-27-01/C/frames"
    for cohort,name,frame,unit,entry,cases in jobs():
        if cohort!="development" or frame not in PANEL_SCENES.get(name.split("-")[1],()):
            continue
        target=output/"our-panel-cache"/name/f"f{frame:03d}.npz"
        if target.is_file():
            continue
        source=archived/name/f"f{frame:03d}.json"
        old={r["case"]:r for r in load_json(source) if r["focus_mode"]=="P" and r["status"]=="evaluated"}
        x,_=optics.base.sample(("B",name,ovg.TRAIN_FRAMES.index(frame)))
        K=x["K"][0]
        cloud,depth,limit=optics.build_visible(model,tear,inputs.native(name,frame),x)
        z=depth.cpu().numpy()
        views,memory=optics.base.gallery.scene_views(dict(unit=unit))
        active=[]
        for case in cases:
            if case["fstop"]==1.4 and case["id"] in old:
                focus=old[case["id"]]["focus_m"]
                active.append((case,focus,optics.base.optical_band(z,K,focus,1.4)))
        if not active:
            continue
        store=optics.base.FrameQueries(views,optics.base.pack_frame(views,frame,z,[a[2] for a in active],memory))
        offsets=aperture_disk(64,.05/(2*1.4),device="cuda",dtype=K.dtype)
        pictures={"depth":z.astype(np.float16)}
        with np.load(source.with_suffix(".npz")) as backup:
            if "P/Query" in backup:
                pictures["query/1"]=backup["P/Query"]
        for case,focus,band in active:
            side=f"query/{case['focus_index']}"
            if side in pictures and "zero_combined" in pictures:
                continue
            query=optics.base.hidden_cloud(network,store,dict(frame=frame,input="native",case=dict(case,focus_m=focus)),
                                            K,depth,band,placement_depth=limit)
            if side not in pictures:
                fill=f2_for(unit,entry,frame,x,focus,offsets, version="v1")
                pictures[side]=optics.render(cloud,query,K,focus,offsets,fill)[0].astype(np.float16)
            if "zero_combined" not in pictures:
                center=K.new_zeros((1,2))
                background=f2_for(unit,entry,frame,x,focus,center, version="v1")
                from src.layered_aperture import merge_layers
                combined=raster(merge_layers(cloud,query),K,focus,center,NATIVE,NATIVE,background)[0]
                visible=raster(cloud,K,focus,center,NATIVE,NATIVE)[0]
                pictures.update(zero_combined=disp(combined).astype(np.float16),
                                zero_visible=disp(visible).astype(np.float16))
        target.parent.mkdir(parents=True,exist_ok=True)
        save_npz(target,**pictures)
        print("FFGS_OUR_PANEL",name,frame,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("inputs","evaluate","ours-panels"))
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--method",choices=METHODS)
    parser.add_argument("--native-camera",action="store_true")
    parser.add_argument("--only",nargs="*",help="Optional short scene number/frame, e.g. 003/30")
    parser.add_argument("--supplement-panels",action="store_true",help="Render absent panel pixels without rescoring")
    args=parser.parse_args()
    if args.stage=="inputs":
        inventories(args.output)
    elif args.stage=="ours-panels":
        our_panels(args.output)
    else:
        if args.method is None:
            parser.error("--method is required for evaluation")
        if args.native_camera and args.method not in NATIVE_CAMERA_METHODS:
            parser.error("Native predicted cameras only apply to AnySplat, Flash3D and InfiniSplat-v2-da3-pose")
        if args.native_camera and not load_json(args.output/"zero-camera-qualification.json")["passed"]:
            parser.error("Native-camera optical evaluation requires the preflight to pass")
        evaluate(args.output,args.method,args.only,supplement_panels=args.supplement_panels,native_camera=args.native_camera)
