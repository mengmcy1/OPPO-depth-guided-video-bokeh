"""Qualify the predicted target cameras before scoring optical cases."""
import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch

from route3_ovg_subpixel import ROOT, save_json
from route3_v2data_ffgs import (NATIVE_CAMERA_METHODS, arrays_for, center_render,
                               cloud_dir, disp, jobs, load_json, observed_target)
from route3_v2data_ffgs_report import draw_grid, image_scalar, run as report
import route3_v2data_stage1_visualize as gallery
from route3_v2data_stage3a import gpu_setup
from src.c1_bokehme import region_sse
import cv2


OUT = ROOT/"outputs/route3-v2data-ffgs-baselines-camfix-2026-11-30"
CASES = ("001", "003", "005")
RECORD = ROOT/"03_实验记录/records/route3-v2data-ffgs-baselines-camfix-2026-11-30.json"
PREVIOUS = ROOT/"03_实验记录/records/route3-v2data-ffgs-baselines-2026-11-30.json"


def describe(output, archive):
    methods = load_json(archive/"methods.json")
    choices = {
        "AnySplat":"Native predicted OpenCV pose and normalized intrinsics. SH evaluated at the predicted target center.",
        "Flash3D":"OpenCV input camera with native UniDepth pixel intrinsics and the predicted Gaussian world coordinates.",
        "InfiniSplat-v2-da3-pose":"The effective DA3 target camera and pixel intrinsics in the original predicted metric gauge."
    }
    for method, description in choices.items():
        methods[method]["coordinate_conversion"] = description
    save_json(output/"methods.json",methods)


@torch.inference_mode()
def preflight(output, archive):
    gpu_setup(dict(training=dict(max_process_gpu_gib=12)))
    torch.set_num_threads(2)
    describe(output,archive)
    evaluations = []
    figures = []
    for cohort,scene,frame,unit,_,_ in jobs():
        if cohort!="development" or frame!=30 or scene.split("-")[1] not in CASES:
            continue
        rgb,sensor = observed_target(unit,scene,frame)
        target = disp(torch.from_numpy(rgb))
        K = torch.as_tensor(sensor,device="cuda",dtype=torch.float32)
        visible = np.ones(target.shape[:2],dtype=bool)
        old_views,new_views = [],[]
        for method in NATIVE_CAMERA_METHODS:
            folder=cloud_dir(output,method,scene,frame)
            old_folder=cloud_dir(archive,method,scene,frame)
            old_rgb,_,_=center_render(arrays_for(old_folder/"cloud.pt"),K)
            old_view=disp(old_rgb)
            previous=region_sse(old_view,target,visible)
            old_views.append(old_view)
            verdict=dict(scene=scene,frame=frame,method=method,before=previous)
            current=None
            try:
                camera=load_json(folder/"camera.json")
                native=K.new_tensor(camera["K"])
                native_rgb,_,coverage=center_render(arrays_for(folder/"cloud.pt"),native)
                current=disp(native_rgb)
                metric=region_sse(current,target,visible)
                verdict.update(after=metric,camera=camera,coverage_alpha_ge_0_1=float((coverage>=.1).float().mean()),
                               passed=metric["psnr"] is not None and metric["psnr"]>=20 and metric["pixels"]==visible.size)
            except (OSError,RuntimeError,ValueError,KeyError) as error:
                verdict.update(passed=False,error=str(error))
            new_views.append(current)
            evaluations.append(verdict)
        short=scene.split("-")[1]
        name=output/"qualification"/f"dev{short}-f030.png"
        frames=[target,*new_views]
        images=lambda xs:[gallery.rgb_image(x) if x is not None else None for x in xs]
        errors=[image_scalar(abs(x-target).mean(-1),.25,cv2.COLORMAP_INFERNO) if x is not None else None for x in frames]
        draw_grid(name,f"dev{short} f030 · 零光圈 · 全云无 F2",("输入",*NATIVE_CAMERA_METHODS),[
            ("原相机约定",images([target,*old_views])),("预测目标相机",images(frames)),("修正后 |预测−输入|",errors)])
        figures.append(str(name.relative_to(output)))
    rows=load_json(PREVIOUS)["summary"]["development"]["zero"]
    controls={method:rows[f"{method} · native · as-is"][key]
              for method,key in (("SHARP","visible"),("InfiniSplat-v2-provided","native_unfilled"))}
    result=dict(recorded_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        threshold_db=20.,cases=evaluations,panels=figures,archived_controls=controls,
        passed=len(evaluations)==9 and all(row["passed"] for row in evaluations))
    save_json(output/"zero-camera-qualification.json",result)
    return result["passed"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("preflight","report"))
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--archive",type=Path)
    args=parser.parse_args()
    if args.stage=="preflight":
        if args.archive is None:
            parser.error("--archive is needed for the original-camera comparison")
        if not preflight(args.output,args.archive):
            raise SystemExit(2)
    else:
        qualification=load_json(args.output/"zero-camera-qualification.json")
        if qualification["passed"]:
            zeros=load_json(PREVIOUS)["summary"]["development"]["zero"]
            qualification["original_development_zero"]={method:zeros[f"{method} · native · as-is"]
                                                        for method in NATIVE_CAMERA_METHODS}
            report(args.output,True,record=RECORD,camera_qualification=qualification)
        else:
            save_json(RECORD,dict(status="stopped_at_zero_aperture",qualification=qualification,archive_commit="142ae84"))


if __name__=="__main__":
    main()
