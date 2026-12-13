"""Readout-only D counterfactuals and metric image-plane diagnosis."""
import numpy as np
import torch

from route3_ovg_subpixel import TRAIN_FRAMES
from route3_v2data_B_inputs import cameras
from route3_v2data_prior_ablation import neighbor_ids
from route3_v2data_stage2_eval import f2_for
from route3_v2data_thin_depth_eval import aperture_disk, cloud, render, score_support, tear_features
from src.c1_bokehme import region_sse
from src.ovg_net import project, rays


D_READOUTS = ('D', 'D-noprop', 'D-FGanchor')
DISPARITY_SCENES = {'003','004','005'}


def fg_anchor(d, base, info):
    """Replace only FG in D's hard readout using the actual saved state indices."""
    if not info:
        return d
    fg = info['indices'][info['state']==0]
    result = dict(d)
    for k in ('inverse1','depth1'):
        dflat = d[k].flatten()
        result[k] = dflat.scatter(0,fg,base[k].flatten()[fg]).reshape_as(d[k])
    return result


def fg_diagnostics(state, rho, proposal, base, gt, pairs, masks):
    fg = state==0
    rod,wall = pairs.T
    selected = fg.ravel()[rod]
    threshold = .5*(gt.ravel()[rod]+gt.ravel()[wall])
    # The pair protocol supplies one wall depth for each unique reliable rod pixel.
    into_wall = rho.ravel()[rod]<=threshold
    row = dict(rod_fg=int(fg[masks['rod']].sum()),gap_fg=int(fg[masks['gap']].sum()),
               rod_fg_pairs=int(selected.sum()),rod_fg_to_wall=int((selected&into_wall).sum()),
               state_counts={k:np.bincount(state[m],minlength=3).tolist() for k,m in masks.items()})
    zones = dict(all=masks['rod']|masks['gap']|masks['normal'],**masks)
    vectors = {}
    for name,zone in zones.items():
        use = fg&zone
        for label,value in (('rho_fg',proposal),('rho_A',base)):
            vectors[f'{name}/{label}'] = abs(np.log(value[use]/gt[use])).astype(np.float32)
    return row,vectors


def seed_diagnostics(info, ref, zones, destination):
    """Count the actual reseeded map, including trusted A seeds outside the route."""
    m = np.zeros(ref['gt'].shape,bool)
    if 'seed_map' in info:
        y0,y1,x0,x1 = info['bounds']
        m[y0:y1,x0:x1] = info['seed_map'].cpu().numpy()
    if int(m.sum())!=info.get('seed_count',0):
        raise ValueError('D seed count mismatch')
    gt_valid = ref['valid']&np.isfinite(ref['gt'])&(ref['gt']>0)
    rod, gap = zones['rod'],zones['gap']
    if (rod&gap).any():
        raise ValueError('D seed labels overlap: label mismatch')
    destination['D/seed_mask'] = m
    return dict(total=int(m.sum()),rod=int((m&rod).sum()),gap=int((m&gap).sum()),
                normal=int((m&gt_valid&~(rod|gap)).sum()),unlabelled=int((m&~gt_valid).sum()))


def disparity_diagnostics(unit, item, lab, old, new, four_ids):
    """Project each GT rod and paired wall depth on the same center-pixel ray."""
    _,_,index = item
    intrinsic,truth_poses = cameras(unit)
    K = old['K'][0].float()
    real_K = K.new_tensor(intrinsic)
    real_poses = K.new_tensor(truth_poses)
    shape = lab['gt'].shape
    rod,wall = lab['pairs'].T
    gt = K.new_tensor(lab['gt']).flatten()
    ray = rays(real_K[None],shape,K.dtype,K.device)[0].reshape(-1,3)[rod]
    xyz = ray[:,None]*torch.stack((gt[rod],gt[wall]),1)[...,None]
    px_scale = K.new_tensor((shape[1]/2,shape[0]/2))
    old_ids = [TRAIN_FRAMES[i]-1 for i in neighbor_ids(*item)]
    if len(old_ids)!=2 or len(four_ids)!=4:
        raise ValueError('Disparity view count mismatch')
    center = TRAIN_FRAMES[index]-1
    arrays = dict(pairs=lab['pairs'].astype(np.int32))
    for tag,view_ids,model in (('D4',four_ids,new),('HR2',old_ids,old)):
        collected = {k:[] for k in ('disparity_px','rod_reprojection_px','wall_reprojection_px',
                                     'rod_error_over_disparity','wall_error_over_disparity','joint_in_view')}
        for j,native_index in enumerate(view_ids):
            actual,inside,_ = project(xyz,model['pose'][0].float(),model['neighbor_pose'][0,j].float(),
                                       model['neighbor_K'][0,j].float(),shape)
            known,ref_inside,_ = project(xyz,real_poses[center],real_poses[native_index],real_K,shape)
            dis = torch.linalg.vector_norm((actual[:,0]-actual[:,1])*px_scale,dim=-1)
            errors = torch.linalg.vector_norm((actual-known)*px_scale,dim=-1)
            good = (inside&ref_inside).all(1)&torch.isfinite(dis)&torch.isfinite(errors).all(1)
            positive = good&(dis>1e-6)
            def masked(value, valid=good):
                return value.masked_fill(~valid,torch.nan).cpu().numpy()
            collected['disparity_px'].append(masked(dis))
            collected['rod_reprojection_px'].append(masked(errors[:,0]))
            collected['wall_reprojection_px'].append(masked(errors[:,1]))
            collected['rod_error_over_disparity'].append(masked(errors[:,0]/dis.clamp_min(1e-6),positive))
            collected['wall_error_over_disparity'].append(masked(errors[:,1]/dis.clamp_min(1e-6),positive))
            collected['joint_in_view'].append(good.cpu().numpy())
        arrays[tag+'/frames'] = np.asarray(view_ids)+1
        arrays.update({tag+'/'+k:np.stack(v) for k,v in collected.items()})
    return arrays


def shared_focus_optics(d, anchor, tear, unit, frame, x, K, ref, zones, cases, d_records, a_records, fills, panel):
    """Compare D and D-FGanchor at D's actual P focus with identical F2-v2 support."""
    def p_rows(records):
        return {v['case']:v['对焦距离'] for v in records if v['mode']=='P'}

    def as_cloud(pred):
        depth = pred['depth1'][0]
        feature = tear_features(pred['features'],x['rgb'],depth[None].reciprocal()).half().float()
        field = (tear(feature).sigmoid()[0]>.5).cpu().numpy()
        return cloud(x['rgb'][0].permute(1,2,0),depth,K,field)

    d_focus, a_focus = p_rows(d_records),p_rows(a_records)
    if d_focus.keys()!=a_focus.keys():
        raise ValueError('D FG-anchor P score support mismatch')
    if not d_focus:
        return [],{}
    equal = torch.equal(d['depth1'],anchor['depth1'])
    visible = as_cloud(d)
    other = visible if equal else as_cloud(anchor)
    rows,pictures = [],{}
    for case,_,target,support,region,_ in cases:
        key = case['id']
        if key not in d_focus:
            continue
        focus,stop = d_focus[key],case['fstop']
        pupil = aperture_disk(64,.05/(2*stop),device=K.device,dtype=K.dtype)
        fill = fills.get((focus,stop))
        if fill is None:
            fill = f2_for(unit,None,frame,x,focus,pupil,version='v2')
        first = render(visible,None,K,focus,pupil,fill)[0]
        second = render(other,None,K,focus,pupil,fill)[0]
        masks = score_support(unit,unit.name,case,ref,K.cpu().numpy())
        masks.update({region:support,'rod_roi':zones['rod'],'gap_roi':zones['gap']})
        by_region = {}
        for k,mask in masks.items():
            a = region_sse(first,target,mask)
            b = region_sse(second,target,mask)
            delta = a['psnr'] is not None and b['psnr'] is not None
            if a['excluded_nonfinite_pixels'] or b['excluded_nonfinite_pixels']:
                raise ValueError('Nonfinite score support at shared D P focus')
            direct = float(np.abs(first[mask]-second[mask]).mean()) if a['pixels'] else None
            by_region[k] = dict(D=a,anchor=b,anchor_minus_D_db=b['psnr']-a['psnr'] if delta else None,
                                mean_absolute_RGB=direct)
        rows.append(dict(case=key,focus_index=case['focus_index'],stop=stop,D_actual_m=focus,
                         anchor_actual_m=a_focus[key],common_focus_m=focus,scores=by_region,
                         identical_hard_depth=equal))
        if panel and stop==1.4:
            pictures[key+'/D']=first
            pictures[key+'/D-FGanchor']=second
    return rows,pictures
