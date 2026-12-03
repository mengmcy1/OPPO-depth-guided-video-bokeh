"""Full-resolution candidate comparison with a frozen depth fallback."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .ovg_net import project, rays, sample


LOG_INTERVAL = math.log(20./.3)/31
CANDIDATES = 32


def changes(inverse, rgb, prior):
    # Do not read missing-depth edges as evidence of physical discontinuities.
    d = inverse[:,None]
    fmax = F.max_pool2d(d,3,1,1)
    fmin = -F.max_pool2d(-d,3,1,1)
    relative = ((fmax - fmin)/fmax.clamp_min(1e-6))[:,0]
    all_valid = -F.max_pool2d(-prior[:,None].float(),3,1,1)[:,0] > .5
    rgb_delta=(F.max_pool2d(rgb,3,1,1)+F.max_pool2d(-rgb,3,1,1)).amax(1)
    return relative,rgb_delta,all_valid


def routing(inputs, thresholds):
    depth, confidence = inputs['prior_depth'][:,1], inputs['prior_conf'][:,1]
    has = (confidence>0) & torch.isfinite(depth) & (depth>0)
    inverse = torch.where(has,depth.clamp_min(.05).reciprocal(),0.)
    edge, detail, neighbors_valid = changes(inverse,inputs['rgb'],has)
    strong = neighbors_valid & (edge>=thresholds['depth_edge'])
    around_edge = F.max_pool2d(strong[:,None].float(),5,1,2)[:,0].bool()
    routed = ~has | (confidence<thresholds['confidence']) | around_edge
    routed |= neighbors_valid & (detail>=thresholds['rgb_detail']) & (edge<=thresholds['weak_depth'])
    return routed,has


class CandidateScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(3,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,8,1))
        self.score=nn.Sequential(nn.Linear(5,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def describe(self, rgb, color_radius):
        # A separate local support for each camera view. Pixels outside the
        # 3x3 radius or beyond the RGB cutoff carry exactly zero weight.
        features=self.features(rgb)
        descriptor=torch.cat((rgb,features),1)
        h,w=rgb.shape[-2:]
        padded=F.pad(descriptor,(1,1,1,1),mode='replicate')
        out=0.
        norm=0.
        for j in range(3):
            for i in range(3):
                value=padded[:,:,j:j+h,i:i+w]
                color=(value[:,:3]-rgb).abs().mean(1,keepdim=True)
                weight=torch.exp(-color/color_radius) * (color<=color_radius) * math.exp(-.5*((i-1)**2+(j-1)**2))
                out=out+value*weight
                norm=norm+weight
        out=out/norm
        return torch.cat((out[:,:3],F.normalize(out[:,3:],dim=1)),1)

    def encode(self, x, neighbors, thresholds):
        return self.describe(torch.cat((x['rgb'],neighbors['rgb']),0),thresholds['color_radius'])

    def compare(self, descriptor, x, neighbors, indices, depth, thresholds, *, return_views=False):
        h,w=descriptor.shape[-2:]
        grid=rays(x['K'],(h,w),descriptor.dtype,descriptor.device)[0]
        row,col=indices//w,indices%w
        target=descriptor[0,:,row,col].T[:,None]
        xyz=grid[row,col,None]*depth[...,None]
        costs=[]
        for j,source in enumerate(descriptor[1:]):
            uv,possible,z=project(xyz,x['pose'][0],neighbors['pose'][j],neighbors['K'][j],(h,w))
            other=sample(source,uv)
            dc=sample(neighbors['conf'][j,None],uv)[:,:,0]
            dz=sample(neighbors['depth'][j,None],uv,'nearest')[:,:,0]
            valid=possible & (depth>0) & ((dc<thresholds['occlusion_confidence']) | (z<=1.05*dz))
            color=(target[...,:3]-other[...,:3]).abs().mean(-1)
            feature=1-(target[...,3:]*other[...,3:]).sum(-1)
            evidence=torch.stack((color,feature,dc,depth.clamp_min(.05).log()/3,possible.float()),-1)
            cost=color+.15*feature+.20*self.score(evidence)[...,0]
            costs.append(cost.masked_fill(~valid,float('inf')))
        best=torch.stack(costs).topk(2,dim=0,largest=False).values
        combined = best.mean(0)
        return (combined, best) if return_views else combined


def peak_choice(depth, cost, margins):
    good=torch.isfinite(cost)
    fallback=depth[:,0]
    ref_cost=cost[:,0]
    selected=cost.argmin(1)
    k=selected[:,None]
    local=depth.gather(1,k)
    optimum=cost.gather(1,k)[:,0]
    log_sep=(depth.clamp_min(.05).log()-local.clamp_min(.05).log()).abs()
    # Compare separate local minima in depth order, including boundary minima.
    order=depth.argsort(dim=1)
    sorted_cost=cost.gather(1,order)
    left=F.pad(sorted_cost,(1,0),value=float('inf'))[:,:-1]
    right=F.pad(sorted_cost,(0,1),value=float('inf'))[:,1:]
    minimum=(sorted_cost<=left)&(sorted_cost<=right)&((sorted_cost<left)|(sorted_cost<right))
    peaks=torch.zeros_like(good).scatter(1,order,minimum)
    rank=order.argsort(1)
    neighbors=(rank-rank.gather(1,k)).abs()<=1
    ridge=torch.isfinite(optimum)[:,None] & (cost-optimum[:,None]<=margins['m2'])
    close=good & ridge & neighbors & (log_sep<=LOG_INTERVAL*1.001) & (~peaks | (rank==rank.gather(1,k)))
    distinct=good & peaks & (log_sep>LOG_INTERVAL*1.001)
    alternate=cost.masked_fill(~distinct,float('inf')).amin(1)
    margin_fallback=torch.where(torch.isfinite(ref_cost),ref_cost-optimum,torch.zeros_like(optimum))
    margin_peak=alternate-optimum
    yes=torch.isfinite(ref_cost)&torch.isfinite(optimum)&(margin_fallback>=margins['m1'])&(margin_peak>=margins['m2'])
    # Keep all-rejected output exactly equal to the frozen fallback.
    weights=torch.softmax(torch.where(close,-30*(cost-optimum[:,None]),-1e8),1)*close
    proposed=(weights*depth).sum(1)/weights.sum(1).clamp_min(1e-8)
    proposed=torch.where(close.any(1),proposed,fallback)
    return dict(proposed=proposed, accepted=yes, winner=selected,
                ref_margin=margin_fallback,peak_margin=margin_peak, valid=good)


def apply_candidates(frozen, indices, choice, *, enabled):
    # Scatter only accepted values. In particular, inverse1 is never computed
    # by reciprocating the rejected fallback depths.
    keep=choice['accepted'] & enabled
    z=frozen['depth1'].clone().flatten()
    rho=frozen['inverse1'].clone().flatten()
    z[indices[keep]]=choice['proposed'][keep]
    rho[indices[keep]]=choice['proposed'][keep].reciprocal()
    return dict(frozen,depth1=z.reshape_as(frozen['depth1']),inverse1=rho.reshape_as(frozen['inverse1'])),keep
