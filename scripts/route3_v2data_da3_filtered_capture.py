"""Replay the released DA3 windows while observing the sky overwrite."""
import argparse
import inspect
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from route3_ovg_subpixel import save_json, save_npz
from route3_v2data_B_inputs import library_unit_paths
from route3_v2data_prior_ablation import cache_dir
from route3_v2data_prior_da3 import OUT as OLD, ROOT, load_views, run_mode


OUT = ROOT / 'outputs/route3-v2data-da3-filtered-audit-2026-12-03'
WEIGHTS = ROOT / 'models/DA3NESTED-GIANT-LARGE-1.1'


class SkyCapture:
    def __init__(self, api):
        self.api = api
        self.data = {}

    def inference(self, *args, **kwargs):
        from depth_anything_3 import api as api_module
        from depth_anything_3.model import da3

        assign_sky = da3.set_sky_regions_to_max_depth
        align_poses = api_module.align_poses_umeyama
        values = {}

        def overwrite(depth, conf, non_sky_mask, **options):
            # The metric mono submodel also calls this helper, without confidence.
            if conf is not None:
                if 'sky' in values:
                    raise ValueError('More than one confidence-bearing sky overwrite')
                values.update(pre_depth=depth[0].float().cpu().numpy().copy(),
                              pre_conf=conf[0].float().cpu().numpy().copy(),
                              sky=(~non_sky_mask[0]).cpu().numpy().copy())
            return assign_sky(depth, conf, non_sky_mask, **options)

        def align(*args, **kwargs):
            result = align_poses(*args, **kwargs)
            values['camera_scale'] = float(result[2])
            return result

        with patch.object(da3, 'set_sky_regions_to_max_depth', overwrite), \
                patch.object(api_module, 'align_poses_umeyama', align):
            result = self.api.inference(*args, **kwargs)
        camera_scale = values.pop('camera_scale',None)
        if set(values) != {'pre_depth', 'pre_conf', 'sky'} or ((kwargs.get('extrinsics') is not None) != (camera_scale is not None)):
            raise ValueError('Unexpected nested sky overwrite or API camera alignment')
        meter = values['pre_depth'] if camera_scale is None else values['pre_depth']/camera_scale
        self.data = dict(pre_depth=meter, pre_conf=values['pre_conf'], sky=values['sky'],
                         final_depth=np.asarray(result.depth), final_conf=np.asarray(result.conf))
        if not all(x.shape == result.depth.shape for x in self.data.values()):
            raise ValueError('Sky hook is not aligned with the final view tensor')
        if not np.array_equal(self.data['final_conf'][self.data['sky']],
                              np.ones_like(self.data['final_conf'][self.data['sky']])):
            raise ValueError('Hook did not observe the actual overwritten sky mask')
        return result


def cache_comparison(rebuilt, original, sky):
    valid = rebuilt['depth'] > 0
    source_valid = original['depth'] > 0
    both = valid & source_valid
    differs = (rebuilt['depth'] != original['depth']) | (rebuilt['confidence'] != original['confidence'])
    # A bilinear pixel can mix overwritten sky and regular confident samples.
    h, w = valid.shape[-2:]
    influence = np.stack([cv2.resize(x.astype(np.float32), (w,h), interpolation=cv2.INTER_LINEAR) for x in sky])
    rows = dict(pixels=valid.size, filter_mismatch=int((valid != source_valid).sum()),
                depth_mismatch=int((rebuilt['depth'] != original['depth']).sum()),
                confidence_mismatch=int((rebuilt['confidence'] != original['confidence']).sum()),
                differing_pixels=int(differs.sum()), differences_on_sky_footprint=int((differs & (influence > 0)).sum()),
                depth_max_abs_on_shared=float(np.max(np.abs(rebuilt['depth'][both].astype('f')-original['depth'][both]))),
                confidence_max_abs=float(np.max(np.abs(rebuilt['confidence'].astype('f')-original['confidence']))),
                indices_exact=bool(np.array_equal(rebuilt['indices'],original['indices'])),
                pose_max_abs=float(np.abs(rebuilt['pose']-original['pose']).max()),
                K_max_abs=float(np.abs(rebuilt['predicted_K']-original['predicted_K']).max()))
    return rows


def load_capture_model(weights):
    from depth_anything_3.api import DepthAnything3
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(22*2**30/torch.cuda.get_device_properties(0).total_memory)
    return SkyCapture(DepthAnything3.from_pretrained(str(weights)).eval().to('cuda'))


def capture(weights):
    from depth_anything_3.api import DepthAnything3
    from depth_anything_3.model import da3

    vendor = {Path(inspect.getfile(m)).name: sha256(Path(inspect.getfile(m)).read_bytes()).hexdigest()
              for m in (DepthAnything3,da3)}
    model = load_capture_model(weights)
    for unit in library_unit_paths('dev'):
        dest = OUT / 'capture' / unit.name
        if (dest/'replay.json').is_file():
            continue
        ids, images, K, poses = load_views('B',unit.name)
        existing = cache_dir(OLD,'B',unit.name)/'provided.npz'
        # DA3 samples points in its metric alignment and sky depth quantile.
        # The old job did not log a per-window RNG state.
        torch.manual_seed(20261118)
        arrays, timing = run_mode(model,'provided', ids, images, K, poses,504)
        with np.load(existing) as old:
            comparison = cache_comparison(arrays,old,model.data['sky'])
        save_npz(dest/'same-forward.npz',**model.data,indices=arrays['indices'])
        save_json(dest/'replay.json',dict(check=comparison,timing=timing,weights=weights.name,vendor=vendor))
        print('DA3_FILTER_REPLAY',unit.name,comparison,flush=True)


def candidate_cache(weights, plan, cache, mode):
    model=load_capture_model(weights)
    for tier,key in json.loads(plan.read_text()):
        dest=cache_dir(cache,tier,key)/f'{mode}.npz'
        if dest.is_file():
            continue
        ids,rgb,K,poses=load_views(tier,key)
        torch.manual_seed(20261118)
        arrays,_=run_mode(model,mode,ids,rgb,K,poses,504)
        h,w=rgb[0].shape[:2]
        def resize(name,mode=cv2.INTER_LINEAR):
            return np.stack([cv2.resize(v.astype(np.float32),(w,h),interpolation=mode) for v in model.data[name]])
        z=resize('pre_depth')
        sky=resize('sky',cv2.INTER_NEAREST_EXACT)>0
        with np.load(cache_dir(OLD,tier,key)/f'{mode}.npz') as saved:
            if not np.array_equal(saved['indices'],arrays['indices']):
                raise ValueError(f'DA3 candidate view IDs changed for {tier}/{dest.parent.name}')
            empty=saved['depth']==0
        eligible=empty & ~sky & (resize('final_conf')==1) & np.isfinite(z) & (z>=.05) & (z<=200.)
        save_npz(dest, depth=np.where(eligible,z,0.).astype(np.float16), indices=arrays['indices'])
        print('DA3_A1_CANDIDATE',tier,dest.parent.name,int(eligible.sum()),flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--weights',type=Path,default=WEIGHTS)
    cli.add_argument('--candidate-plan',type=Path)
    cli.add_argument('--candidate-cache',type=Path)
    cli.add_argument('--candidate-mode',choices=('provided','estimated'),default='provided')
    a=cli.parse_args()
    if a.candidate_plan is None:
        capture(a.weights)
    else:
        if a.candidate_cache is None:
            cli.error('--candidate-cache is required with --candidate-plan')
        candidate_cache(a.weights,a.candidate_plan,a.candidate_cache,a.candidate_mode)
