"""Bounded HR matching and asymmetric surface assignment on a frozen backbone."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .ovg_net import conv, rays, sample
from .ovg_thin_match import ThinMatch, bins_at, centres_at, visibility


def width_and_strength(logits, valid):
    logits = logits.masked_fill(~valid,-1e4)
    p = logits.softmax(-1)*valid
    peak = p.amax(-1)
    n = valid.sum(-1)
    width = (p >= peak[...,None]/2).logical_and(valid).sum(-1)/n.clamp_min(1)
    flat = (peak*n<=2) | (n<2)
    return p, peak, width, flat


def read_depth(a, indices, rho, preserve=None):
    base = a['inverse1'].flatten()[indices]
    if preserve is None:
        preserve = rho == base
    z = torch.where(preserve,a['depth1'].flatten()[indices],rho.reciprocal())
    return dict(a, inverse1=a['inverse1'].flatten().scatter(0,indices,rho).reshape_as(a['inverse1']),
                depth1=a['depth1'].flatten().scatter(0,indices,z).reshape_as(a['depth1']))


class ThinSurface(ThinMatch):
    def __init__(self, arm, *, native=False):
        super().__init__()
        del self.readout, self.s
        self.arm = arm
        self.native = native
        self.keep_bias = nn.Parameter(torch.tensor(2.))
        self.keep = nn.Sequential(nn.Linear(100,48),nn.GELU(),nn.Linear(48,1))
        nn.init.zeros_(self.keep[-1].weight)
        nn.init.zeros_(self.keep[-1].bias)
        if arm in ('C','D'):
            self.reliability = nn.Sequential(nn.Linear(9,24),nn.GELU(),nn.Linear(24,1))
            nn.init.zeros_(self.reliability[-1].weight)
            nn.init.zeros_(self.reliability[-1].bias)
        if arm == 'D':
            self.spatial = nn.Sequential(conv(68,24),conv(24,24),nn.Conv2d(24,24,3,padding=1))
            nn.init.zeros_(self.spatial[-1].weight)
            nn.init.zeros_(self.spatial[-1].bias)
            self.states = nn.Sequential(nn.Linear(7,32),nn.GELU(),nn.Linear(32,3))
            nn.init.zeros_(self.states[-1].weight)
            with torch.no_grad():
                self.states[-1].bias.copy_(torch.tensor([0.,0.,2.]))

    def match(self, desc, x, a, indices, bins, ray):
        h,w = x['rgb'].shape[-2:]
        y,col = indices//w,indices%w
        uv0 = torch.stack((2*(col+.5)/w-1,2*(y+.5)/h-1),-1)
        target = F.normalize(sample(desc[0],uv0),dim=-1)
        curves, validity, flags, context = [],[],[],[]
        for j,(uv,ok,state) in enumerate(visibility(x,indices,bins,ray)):
            if self.native:
                from .ovg_thin_surface_match import native_scores
                corr,difference = native_scores(desc[j+1].permute(1,2,0),target,uv,ok)
            else:
                other = F.normalize(sample(desc[j+1],uv),dim=-1)
                corr = (other*target[:,None]).sum(-1)
                difference = (other-target[:,None]).abs().mean(-1)
            logit = corr*self.temperature.exp().clamp(max=100)
            _,peak,width,flat = width_and_strength(logit,ok)
            fraction = lambda mask: mask.float().mean(-1)
            best = corr.masked_fill(~ok,-1.).amax(-1)
            diff = torch.where(ok,difference,0).sum(-1)/ok.sum(-1).clamp_min(1)
            context.append(torch.stack((best,peak,width,flat.float(),fraction(state==2),
                                        fraction(state==3),fraction(state==1),fraction(ok),diff),-1))
            curves.append(logit)
            validity.append(ok)
            flags.append(state)
        curves = torch.stack(curves,1)
        valid = torch.stack(validity,1)
        stat = torch.stack(context,1)
        present = valid.any(-1)
        if self.arm == 'B':
            view_weight = present/present.sum(1,keepdim=True).clamp_min(1)
            logits = (curves*valid).sum(1)/valid.sum(1).clamp_min(1)
        else:
            weight_logits = self.reliability(stat).squeeze(-1).masked_fill(~present,-1e4)
            view_weight = weight_logits.softmax(1)*present
            logits = (view_weight[:,:,None]*curves*valid).sum(1)
        has = valid.any(1)
        _,peak,width,flat = width_and_strength(logits,has)
        features = a['features'][0,:,y,col].T
        summary = torch.stack((peak,width,flat.float(),has.float().mean(-1)),-1)
        keep = self.keep_bias+self.keep(torch.cat((target,features,summary),-1)).flatten()
        return logits,has,keep,view_weight,torch.stack(flags,1)

    def propagate(self, x, a, t, route, indices, far, seed_far):
        y,xidx = route[0].nonzero().T
        h,w = route.shape[-2:]
        y0,y1 = max(0,int(y.min())-32),min(h,int(y.max())+33)
        x0,x1 = max(0,int(xidx.min())-32),min(w,int(xidx.max())+33)
        area = (slice(y0,y1),slice(x0,x1))
        hh,ww = y1-y0,x1-x0
        base = a['inverse1'][0][area]
        conf = a['confidence'][0][area]
        trust = (~route[0][area]) & (conf>=.6) & (t[0][area]<=.5)
        idx = ((indices//w-y0)*ww + indices%w-x0).long()
        seeds = trust.flatten().scatter(0,idx,seed_far).view_as(trust)
        seed_rho = base.flatten().scatter(0,idx,far).view_as(base)
        initial = torch.stack((seeds*seed_rho,seeds.float()))[None]
        features = torch.cat((x['rgb'],a['features'],1-t[:,None]),1)[...,area[0],area[1]]
        fields = self.spatial(features).float()
        delta = fields[:,:16].reshape(1,8,2,hh,ww).tanh()*24
        shifts = base.new_tensor([[-8,0],[-8,-8],[0,-8],[8,-8],[8,0],[8,8],[0,8],[-8,8]])
        yy,xx = torch.meshgrid(torch.arange(hh,device=base.device),torch.arange(ww,device=base.device),indexing='ij')
        xy = torch.stack((xx+.5,yy+.5),0)
        points = xy[None,None]+delta+shifts[None,:,:,None,None]
        dims = base.new_tensor([ww,hh])[None,None,:,None,None]
        grid = (2*points/dims-1).permute(0,3,4,1,2).reshape(1,hh,ww*8,2)
        affinity = fields[:,16:].softmax(1).permute(0,2,3,1)[:,None]
        def spread(start, coords, weights):
            state = start
            for _ in range(12):
                neighbors = F.grid_sample(state,coords,align_corners=False).reshape(1,2,hh,ww,8)
                state = torch.where(seeds[None,None],start,(neighbors*weights).sum(-1)*.98)
            return state
        state = (checkpoint(spread,initial,grid,affinity,use_reentrant=False)
                 if self.training else spread(initial,grid,affinity))
        mass = state[0,1].flatten()[idx]
        depth = torch.where(mass>1e-6,state[0,0].flatten()[idx]/mass.clamp_min(1e-6),
                            a['inverse1'].flatten()[indices])
        return depth,mass,(y0,y1,x0,x1),seeds

    def forward(self,x,a,route,t,indices=None,*,diagnostics=False,chunk=4096,noprop=False,check=False):
        indices = route.flatten().nonzero().flatten() if indices is None else indices
        if not len(indices):
            return a,{}
        base = a['inverse1'].flatten()[indices]
        far = centres_at(a['depth1'][0],indices,15)
        bins,fallback = bins_at(base,far)
        descriptor = self.describe(x,'HR')
        if self.native:
            chunk = 16384
            descriptor = descriptor.contiguous(memory_format=torch.channels_last)
        ray = rays(x['K'].float(),x['rgb'].shape[-2:],torch.float32,base.device)[0]
        parts = []
        for ii,bn in zip(indices.split(chunk),bins.split(chunk)):
            def f(d,i,b):
                return self.match(d,x,a,i,b,ray)
            parts.append(checkpoint(f,descriptor,ii,bn,use_reentrant=False)
                         if self.training and not check else f(descriptor,ii,bn))
        logits,valid,keep,views,wv = (torch.cat(items) for items in zip(*parts))
        q,peak,width,flat = width_and_strength(logits,valid)
        have = valid.any(1)
        p_keep = torch.where(have,keep.sigmoid(),1.)
        pc = (1-p_keep[:,None])*q
        soft = base+(pc*(bins-base[:,None])).sum(1)
        index = pc.argmax(1)
        chosen_keep = p_keep >= pc.amax(1)
        candidates = torch.arange(32,device=index.device)
        local = abs(candidates[None]-index[:,None])<=1
        local = local*pc
        hard = torch.where(chosen_keep,base,(local*bins).sum(1)/local.sum(1).clamp_min(1e-20))
        readout = soft if self.training else hard
        out = dict(indices=indices,keep=p_keep,soft=soft,hard=hard,grad_logits=logits,
                   used=have,bins=bins,primary=bins.gather(1,index[:,None])[:,0])
        if self.arm == 'D':
            near,npeak,nwidth,nflat = width_and_strength(logits[:,:16],valid[:,:16])
            rear,fpeak,_,fflat = width_and_strength(logits[:,16:],valid[:,16:])
            near_max = near.argmax(1)
            rho_fg = torch.where(valid[:,:16].any(1),(near*bins[:,:16]).sum(1),base)
            rho_far = bins[:,16:].gather(1,rear.argmax(1,keepdim=True))[:,0]
            # Only inferred gaps become seeds. Labels never enter the propagation.
            forward_votes = (views*(wv[:,:,:16]==2).any(-1)).sum(-1)
            seed = ~fflat & nflat & (forward_votes<.75) & (rho_far<.9*base)
            seed &= route.flatten()[indices]
            if noprop:
                rho_bg = torch.where(valid[:,16:].any(1),rho_far,base)
                c_bg = torch.where(valid[:,16:].any(1),fpeak,0.)
                bounds,seed_count = None,int(seed.sum())
            else:
                rho_bg,c_bg,bounds,seed_map = self.propagate(x,a,t,route,indices,rho_far,seed)
                seed_count = int(seed_map.sum())
                if diagnostics:
                    out['seed_map'] = seed_map
            t_local = t.flatten()[indices]
            ev = torch.stack((npeak,nwidth,nflat.float(),forward_votes,c_bg,
                              (rho_fg/rho_bg).log(),t_local),-1)
            state_logits = self.states(ev)
            state_logits = torch.stack((state_logits[:,0].masked_fill(~valid[:,:16].any(1),-1e4),
                                        state_logits[:,1].masked_fill(c_bg<=1e-6,-1e4),
                                        state_logits[:,2]),-1)
            probability = state_logits.softmax(-1)
            options = torch.stack((rho_fg,rho_bg,base),-1)
            state = probability.argmax(-1)
            soft = base+(probability*(options-base[:,None])).sum(1)
            hard = options.gather(1,state[:,None])[:,0]
            readout = soft if self.training else hard
            out.update(state=state,state_prob=probability,rho_fg=rho_fg,rho_bg=rho_bg,c_bg=c_bg,
                       seed_count=seed_count,bounds=bounds,soft=soft,hard=hard,keep=probability[:,2],
                       primary=bins.gather(1,near_max[:,None])[:,0],far_peak=rho_far)
            # Preserve the same explicit identity test for every arm.
            forced = torch.isposinf(self.keep_bias)
            readout = torch.where(forced,base,readout)
        if diagnostics:
            out.update(probabilities=pc,view_weights=views,valid=valid,view_state=wv,
                       fallback=fallback,curve_flat=flat,curve_width=width,curve_peak=peak)
        return read_depth(a,indices,readout),out
