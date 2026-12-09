"""Frozen-A dual-centre cross-view refinement. HR/LR differ only in sampling."""
import math
import numpy as np
from scipy.ndimage import rank_filter, distance_transform_edt
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .ovg_a1 import changes
from .ovg_net import conv, project, rays, resize, sample


def search_mask(x, a, thresholds):
    d, q = x['prior_depth'][:, 1], x['prior_conf'][:, 1]
    has = (q > 0) & torch.isfinite(d) & (d > 0)
    edge, detail, valid = changes(torch.where(has, d.clamp_min(.05).reciprocal(), 0.), x['rgb'], has)
    rgb_detail = valid & (detail >= thresholds['rgb_detail']) & (edge <= thresholds['weak_depth'])
    old = a['mv_mask'].bool()
    expanded = lambda m: F.max_pool2d(m[:, None].float(), 5, 1, 2)[:, 0].bool()
    return old | rgb_detail | expanded(old) | expanded(rgb_detail), old, rgb_detail


def pairs(gt, rod, gap, reliable):
    """Nearest reliable gap within 6 px, GT inverse step >3%; repeated gaps retained."""
    rod, gap = rod & reliable, gap & reliable
    if not rod.any() or not gap.any():
        return np.empty((0, 2), np.int32)
    dist, xy = distance_transform_edt(~gap, return_indices=True)
    good = rod & (dist <= 6) & (gt[tuple(xy)] > 1.03 * gt)
    return np.column_stack((np.flatnonzero(good), np.ravel_multi_index(xy[:, good], gt.shape))).astype(np.int32)


def far_centres(z, window):
    # Linear percentile on a nearest-edge-padded native pixel window.
    # Rank filter on GPU via separable spatial chunks is implemented below;
    # CPU helper retained for a direct small-array test.
    rank = .95 * (window*window-1)
    lo, hi = math.floor(rank), math.ceil(rank)
    a = rank_filter(z, lo, size=window, mode='nearest')
    b = rank_filter(z, hi, size=window, mode='nearest') if hi != lo else a
    return 1 / (a + (b-a)*(rank-lo))


def centres_at(z, indices, window, chunk=8192):
    h,w=z.shape
    pad=window//2
    zz=F.pad(z[None,None],(pad,)*4,mode='replicate')[0,0]
    axis=torch.arange(window,device=z.device)
    offset=(axis[:,None]*(w+2*pad)+axis[None,:]).flatten()
    pos=(indices//w)*(w+2*pad)+indices%w
    rank=.95*(window*window-1)
    lo,hi=math.floor(rank),math.ceil(rank)
    result=[]
    for p in pos.split(chunk):
        patch=zz.flatten()[p[:,None]+offset]
        a=patch.kthvalue(lo+1,dim=1).values
        b=patch.kthvalue(hi+1,dim=1).values if hi!=lo else a
        result.append((a+(b-a)*(rank-lo)).reciprocal())
    return torch.cat(result) if result else z.new_empty(0)


def bins_at(rho, far):
    t=torch.linspace(0,1,16,device=rho.device,dtype=rho.dtype)
    near=rho[:,None]*torch.exp((2*t-1)*math.log(4))
    fallback=far>rho/2
    distant=torch.where(fallback[:,None],rho[:,None]*torch.exp(math.log(1/16)+t*math.log(4)),
                       far[:,None]*torch.exp((2*t-1)*math.log(4)))
    return torch.cat((near,distant),1),fallback


def visibility(x, indices, bins, ray=None):
    h,w=x['rgb'].shape[-2:]
    ray=rays(x['K'].float(),(h,w),torch.float32,bins.device)[0] if ray is None else ray
    xyz=ray.reshape(-1,3)[indices,None]/bins[...,None]
    conf=x['prior_conf'][0,1].flatten()[indices,None]
    views=[]
    for j in range(x['neighbors'].shape[1]):
        uv,projected,z=project(xyz,x['pose'][0].float(),x['neighbor_pose'][0,j].float(),
                               x['neighbor_K'][0,j].float(),(h,w))
        known=sample(x['neighbor_conf'][0,j,None].float(),uv)[:,:,0]>.1
        observed=sample(x['neighbor_depth'][0,j,None].float(),uv,'nearest')[:,:,0]
        accepted=projected & (~known | (z<=1.05*observed) | (conf<.6))
        state=torch.where(projected,torch.where(~known,1,torch.where(accepted,2,3)),0).byte()
        views.append((uv,accepted,state))
    return views


class ThinMatch(nn.Module):
    def __init__(self):
        super().__init__()
        # Native-resolution skip with a learnt context trunk; no input-image
        # resizing. Context branch RF 3+2+4+5*8=49px, fused at full resolution.
        self.stem=conv(3,32)
        self.half_stage=conv(32,64,2)
        self.context=nn.Sequential(conv(64,80,2),*[conv(80,80) for _ in range(4)])
        self.fuse=nn.Sequential(conv(112,48),nn.Conv2d(48,32,3,padding=1))
        self.readout=nn.Sequential(nn.Linear(128,96),nn.GELU(),nn.Linear(96,64),nn.GELU(),nn.Linear(64,33))
        self.temperature=nn.Parameter(torch.tensor(math.log(8.)))
        self.s=nn.Parameter(torch.zeros(()))

    def describe(self,x,arm):
        rgb=torch.cat((x['rgb'],x['neighbors'][0]),dim=0)
        # Same native descriptor for both arms, only the final 4x4 average differs.
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=rgb.is_cuda):
            stem=self.stem(rgb.contiguous(memory_format=torch.channels_last))
            context=self.context(self.half_stage(stem))
            full=self.fuse(torch.cat((stem,resize(context,stem.shape[-2:])),1))
        full=full.float()
        if arm=='LR':
            full=F.avg_pool2d(full,4,4)
        elif arm!='HR':
            raise ValueError(arm)
        return F.normalize(full,dim=1)

    def score(self,desc,x,a,indices,bins,ray,arm,diagnostics=False):
        h,w=x['rgb'].shape[-2:]
        y,col=indices//w,indices%w
        coords=torch.stack((2*(col+.5)/w-1,2*(y+.5)/h-1),-1)
        target=F.normalize(sample(desc[0],coords),dim=-1)
        total=bins.new_zeros(bins.shape)
        count=torch.zeros_like(bins,dtype=torch.int16)
        states=[]
        for j,(uv,valid,state) in enumerate(visibility(x,indices,bins,ray)):
            other=F.normalize(sample(desc[j+1],uv),dim=-1)
            correlation=(other*target[:,None]).sum(-1)
            total=total+torch.where(valid,correlation,0.)
            count=count+valid
            if diagnostics:states.append(state)
        valid=count>0
        score=total/count.clamp_min(1)
        base=a['inverse1'].flatten()[indices]
        feature=a['features'][0,:,y,col].T
        raw=self.readout(torch.cat((torch.where(valid,score,-2.),(bins/base[:,None]).log(),feature),-1))
        logits=score*self.temperature.exp().clamp(max=100)+raw[:,:32]
        has=valid.any(1)
        probability=torch.softmax(torch.where(has[:,None],logits.masked_fill(~valid,-torch.inf),0.),dim=-1)
        probability=torch.where(valid,probability,0.)
        hat=torch.where(has,(probability*bins).sum(1),base)
        # s=0 permits a gradient to s on the first step, and exact A output.
        gate=torch.where(has,raw[:,32].sigmoid()*self.s,0.)
        new=base+gate*(hat-base)
        if diagnostics:
            return dict(new=new,hat=hat,gate=gate,score=score,probability=probability,
                        valid=valid,state=torch.stack(states,-1))
        return new,gate,has

    def forward(self,x,a,mask,window,arm,indices=None,*,enabled=True,diagnostics=False,chunk=4096):
        if not enabled:
            return a,{}
        if indices is None:
            indices=mask.flatten().nonzero().flatten()
        if not len(indices):
            return a,{}
        if not mask.flatten()[indices].all():raise ValueError('Non-routed pixel in matcher')
        base=a['inverse1'].flatten()[indices]
        far=centres_at(a['depth1'][0],indices,window)
        bins,fallback=bins_at(base,far)
        desc=self.describe(x,arm)
        ray=rays(x['K'].float(),x['rgb'].shape[-2:],torch.float32,desc.device)[0]
        parts=[]
        for ii,bn in zip(indices.split(chunk),bins.split(chunk)):
            if diagnostics:
                parts.append(self.score(desc,x,a,ii,bn,ray,arm,True))
            else:
                def call(d,i,b):return self.score(d,x,a,i,b,ray,arm)
                parts.append(checkpoint(call,desc,ii,bn,use_reentrant=False) if self.training and torch.is_grad_enabled() else call(desc,ii,bn))
        if diagnostics:
            info={k:torch.cat([p[k] for p in parts]) for k in parts[0]}
        else:
            info=dict(new=torch.cat([p[0] for p in parts]),gate=torch.cat([p[1] for p in parts]),has=torch.cat([p[2] for p in parts]))
        # The specified scalar s is unconstrained. Nonpositive depth is
        # treated as divergence rather than silently clipping the output.
        result=a['inverse1'].flatten().scatter(0,indices,info['new']).reshape_as(a['inverse1'])
        if not torch.isfinite(result).all() or not (result>0).all():
            raise ValueError('Nonpositive/nonfinite written depth (training divergence)')
        out=dict(a,inverse1=result,depth1=result.reciprocal())
        if diagnostics:info.update(indices=indices,bins=bins,far=far,fallback=fallback,base=base)
        return out,info
