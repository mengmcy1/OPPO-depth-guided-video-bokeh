"""Shared native-resolution route, four matching views and pinned supervision."""
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch
from torch.nn import functional as F

from route3_ovg_subpixel import ROOT, TRAIN_FRAMES
from route3_v2data_B_inputs import cameras, formal_unit, observed_rgb
from route3_v2data_prior_ablation import OUT as DA3, cache_dir, load_da3, observation, read, view_ids
from route3_v2data_thin_match_train import OUT as THIN_MATCH, label_fields, key
from src.ovg_connected_depth import DIRECTIONS, edge_slices
from src.ovg_net import project, rays
from src.ovg_tear_head import tear_features
from src.ovg_thin_match import pairs


OUT = ROOT/'outputs/route3-v2data-thin-surface-2026-12-13'
ARMS = ('B', 'C', 'D')
SEQUENCE = THIN_MATCH/'plan.json'


def item_here(item):
    tier, name, i = item
    if tier != 'B':
        name = str(ROOT/'data/processed'/name.split('/data/processed/',1)[1])
    return tier,name,i


def labels(item, original=None):
    if original:
        path = THIN_MATCH/'labels'/item[0]/(key(original)+'.npz')
        # Only missing thin-surface identity can invalidate the old training receipt.
        if item[0] != 'B' or not needs_fallback(item[1]):
            with np.load(path) as f:
                return {k:f[k] for k in f.files}
    gt, valid, rod, gap = label_fields(item, dev=original is None)
    return dict(gt=gt, reliable=valid, rod=rod, gap=gap, pairs=pairs(gt,rod,gap,valid))


@lru_cache(maxsize=512)
def needs_fallback(name):
    from route3_v2data_stage3a import thin_surface_ids

    unit = formal_unit(name)
    return (read(unit/'scene-spec.json')['category']=='thin_structure'
            and not len(thin_surface_ids(unit)))


def nearest_four(index, count):
    if count<5 or not 0<=index<count:
        raise ValueError(f'Expected a valid center and four temporal views, got {index=} {count=}')
    start = min(max(index-2, 0), count-5)
    return [j for j in range(start,start+5) if j!=index]


def interpolate_pose(pose, ids, target):
    ids = np.asarray(ids)
    j = np.searchsorted(ids,target)
    if j < len(ids) and ids[j]==target:
        return pose[j]
    i,j = max(0,j-1), min(len(ids)-1,j)
    t = (target-ids[i])/(ids[j]-ids[i])
    p = np.eye(4,dtype=np.float32)
    p[:3,:3] = Slerp([0,1],Rotation.from_matrix(pose[[i,j],:3,:3]))([t]).as_matrix()[0]
    p[:3,3] = (1-t)*pose[i,:3,3]+t*pose[j,:3,3]
    return p


def projected_prior(depth, confidence, K, source, target):
    """Nearest cached observation projected to an uncached camera, with a z buffer."""
    height,width = depth.shape
    ray = rays(K[None],(height,width),depth.dtype,depth.device)[0]
    xyz = ray*depth[...,None]
    grid, safe, axial = project(xyz.reshape(-1,3),source,target,K,(height,width))
    okay = safe & (confidence.reshape(-1)>.1) & (depth.reshape(-1)>0)
    uv = ((grid[okay]+1)*grid.new_tensor([width,height])/2).floor().long()
    address = uv[:,1].clamp(0,height-1)*width+uv[:,0].clamp(0,width-1)
    z = depth.new_full((height*width,),torch.inf)
    z.scatter_reduce_(0,address,axial[okay],reduce='amin')
    q = torch.zeros_like(z)
    front = axial[okay] <= z[address]*1.01
    q.scatter_reduce_(0,address[front],confidence.reshape(-1)[okay][front],reduce='amax')
    return z.masked_fill(q==0,0).view(height,width),q.view(height,width)


@lru_cache(maxsize=32)
def native_rgb(unit, frame):
    return observed_rgb(unit,frame)


@torch.no_grad()
def four_views(item, x, pose='provided', scale=1.):
    """A keeps its historical input. Only the new matcher receives these views."""
    tier, name, i = item
    data = load_da3(cache_dir(DA3,tier,name)/f'{pose}.npz')
    like = x['rgb']
    as_tensor = lambda a: torch.as_tensor(a,device=like.device,dtype=like.dtype)
    indices = data['indices'].tolist()
    if tier=='B':
        center = TRAIN_FRAMES[i]-1
        unit = formal_unit(name)
        k, native_pose = cameras(unit)
        times = [TRAIN_FRAMES[j]-1 for j in indices]
        source_poses = native_pose[times] if pose=='provided' else data['pose']
        neighbors = nearest_four(center,len(native_pose))
        get_rgb = lambda j: native_rgb(unit,j+1)
        pose_at = lambda j: native_pose[j] if pose=='provided' else interpolate_pose(source_poses,times,j)
        get_k = lambda j: k
    elif tier=='C':
        center = i
        times = indices
        source_poses = [observation(tier,name,j)['pose'] for j in indices] if pose=='provided' else data['pose']
        neighbors = nearest_four(center,len(view_ids(tier,name)))
        get_rgb = lambda j: observation(tier,name,j)['rgb']
        pose_at = lambda j: observation(tier,name,j)['pose'] if pose=='provided' else interpolate_pose(source_poses,times,j)
        get_k = lambda j: observation(tier,name,j)['K']
    else:
        raise ValueError(f'Unexpected matcher tier {tier}')
    obs = {k:[] for k in ('neighbors','neighbor_K','neighbor_pose','neighbor_depth','neighbor_conf')}
    for j in neighbors:
        pos = min(range(len(times)),key=lambda n:(abs(times[n]-j),n))
        k = as_tensor(get_k(j))
        p = as_tensor(pose_at(j)).clone()
        src = as_tensor(source_poses[pos]).clone()
        z,q = as_tensor(data['depth'][pos]), as_tensor(data['confidence'][pos])
        if pose=='estimated':
            p[:3,3] *= scale
            src[:3,3] *= scale
        if times[pos]!=j:
            z,q = projected_prior(z,q,k,src,p)
        obs['neighbors'].append(as_tensor(get_rgb(j)).permute(2,0,1))
        obs['neighbor_K'].append(k)
        obs['neighbor_pose'].append(p)
        obs['neighbor_depth'].append(z)
        obs['neighbor_conf'].append(q)
    return dict(x,**{k:torch.stack(v)[None] for k,v in obs.items()}),neighbors


@torch.no_grad()
def routing(x,a,tear):
    rho = a['fused_depth'].clamp_min(.05).reciprocal()
    local = F.max_pool2d(rho[:,None],3,1,1)[:,0] + F.max_pool2d(-rho[:,None],3,1,1)[:,0]
    gradient = local > .03*rho
    directional = tear(tear_features(a['features'],x['rgb'],a['inverse1']).half().float()).sigmoid()
    t = torch.zeros_like(directional[:,0])
    for direction,(dy,dx) in enumerate(DIRECTIONS):
        u,v = edge_slices(dy,dx)
        at,other = (slice(None), *u), (slice(None), *v)
        value = directional[:,direction][at]
        t[at] = torch.maximum(t[at],value)
        t[other] = torch.maximum(t[other],value)
    cut = t>.5
    halo = F.max_pool2d(cut[:,None].float(),5,1,2)[:,0].bool()
    low = a['confidence'] < .6
    static = ~x['motion'].bool()
    return (gradient | halo | low) & static, t, (gradient,halo,low,static)


def prepare_development_frame(task):
    from route3_ovg_subpixel import save_npz

    name,frame = task
    item = ('B',name,TRAIN_FRAMES.index(frame))
    old_path = THIN_MATCH/'dev-labels'/(key(item)+'.npz')
    path = OUT/'dev-labels'/name/f'f{frame:03d}.npz'
    with np.load(old_path) as f:
        previous = {k:f[k] for k in ('gt','reliable','rod','gap','pairs')}
    if not path.exists():
        current = labels(item) if needs_fallback(name) else previous
        save_npz(path,**current)
    else:
        with np.load(path) as f:
            current = {k:f[k] for k in f.files}
    if current['gt'].shape!=previous['gt'].shape or not np.array_equal(current['reliable'],previous['reliable']):
        raise ValueError(f'Development reliability mismatch for {name}/f{frame:03d}')
    return name,len(previous['pairs']),len(current['pairs'])


def prepare_development_labels(workers):
    from collections import Counter
    from concurrent.futures import ProcessPoolExecutor
    from PIL import Image
    from route3_ovg_subpixel import save_json
    from route3_upper_bound_evaluate import display
    from route3_v2data_B_inputs import library_unit_paths

    units = list(library_unit_paths('dev'))
    if len(units)!=15:
        raise ValueError('Development label inventory mismatch')
    jobs = [(u.name,frame) for u in units for frame in (1,30,60)]
    prev,now = Counter(),Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name,old_count,new_count in pool.map(prepare_development_frame,jobs):
            prev[name]+=old_count
            now[name]+=new_count
    receipt = dict(old=dict(prev),new=dict(now))
    path = OUT/'label-pairs.json'
    if path.exists() and read(path)!=receipt:
        raise ValueError('Saved development pair count mismatch')
    if not path.exists():
        save_json(path,receipt)
    overlay = OUT/'dev003-f030-label-overlay.png'
    if not overlay.exists():
        unit = next(u for u in units if u.name.split('-')[1]=='003')
        rgb = display(observed_rgb(unit,30))
        show = rgb.copy()
        with np.load(OUT/'dev-labels'/unit.name/'f030.npz') as lab:
            for k,color,opacity in (('rod',(1.,.13,.13),.7),('gap',(.06,.89,.94),.29)):
                m = lab[k]&lab['reliable']
                show[m] = (1-opacity)*show[m]+opacity*np.asarray(color)
        Image.fromarray(np.rint(255*np.concatenate((rgb,show),axis=1)).astype(np.uint8)).save(overlay)
    print(f'Development labels prepared for {len(jobs)} frames')


if __name__=='__main__':
    import argparse

    parser=argparse.ArgumentParser(description='Prepare and audit the 15 development label files at the three scored frames.')
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    prepare_development_labels(args.workers)
