"""Native bilinear descriptor scores with bounded intermediate GPU storage."""
import torch
import triton
import triton.language as tl


@triton.jit
def interpolate(desc, grid, mask, point, k, channel, H: tl.constexpr, W: tl.constexpr):
    active = tl.load(mask+point*32+k)
    gx = tl.load(grid+point*64+2*k)
    gy = tl.load(grid+point*64+2*k+1)
    x = ((gx+1)*W-1)*.5
    y = ((gy+1)*H-1)*.5
    ix,iy = tl.floor(x).to(tl.int32),tl.floor(y).to(tl.int32)
    tx,ty = x-ix,y-iy
    x_ok,y_ok = (ix>=0)&(ix<W),(iy>=0)&(iy<H)
    x1_ok,y1_ok = (ix+1>=0)&(ix+1<W),(iy+1>=0)&(iy+1<H)
    index = (iy*W+ix)*32
    p00 = tl.load(desc+index[:,None]+channel[None,:],(active&x_ok&y_ok)[:,None],0)
    p01 = tl.load(desc+index[:,None]+32+channel[None,:],(active&x1_ok&y_ok)[:,None],0)
    p10 = tl.load(desc+index[:,None]+W*32+channel[None,:],(active&x_ok&y1_ok)[:,None],0)
    p11 = tl.load(desc+index[:,None]+(W+1)*32+channel[None,:],(active&x1_ok&y1_ok)[:,None],0)
    w00,w01,w10,w11 = (1-tx)*(1-ty),tx*(1-ty),(1-tx)*ty,tx*ty
    vector = p00*w00[:,None]+p01*w01[:,None]+p10*w10[:,None]+p11*w11[:,None]
    raw_norm = tl.sqrt(tl.sum(vector*vector,axis=1))
    norm = tl.maximum(raw_norm,1e-12)
    return vector/norm[:,None],raw_norm,index,w00,w01,w10,w11,active,x_ok,x1_ok,y_ok,y1_ok


@triton.jit
def forward(desc, target, grid, mask, corr, distance, H: tl.constexpr, W: tl.constexpr):
    point = tl.program_id(0)
    k = tl.arange(0,32)
    channel = tl.arange(0,32)
    vector,_,_,_,_,_,_,active,_,_,_,_ = interpolate(desc,grid,mask,point,k,channel,H,W)
    ref = tl.load(target+point*32+channel)
    dot = tl.sum(vector*ref[None,:],axis=1)
    diff = tl.sum(tl.abs(vector-ref[None,:]),axis=1)/32
    tl.store(corr+point*32+k,tl.where(active,dot,0))
    tl.store(distance+point*32+k,tl.where(active,diff,0))


@triton.jit
def backward(desc, target, grid, mask, grad_corr, grad_dist, grad_desc, grad_target,
             H: tl.constexpr, W: tl.constexpr):
    point = tl.program_id(0)
    k = tl.arange(0,32)
    channel = tl.arange(0,32)
    vector,norm,index,w00,w01,w10,w11,active,x_ok,x1_ok,y_ok,y1_ok = interpolate(
        desc,grid,mask,point,k,channel,H,W)
    ref = tl.load(target+point*32+channel)
    gc = tl.load(grad_corr+point*32+k,active,0)
    gd = tl.load(grad_dist+point*32+k,active,0)/32
    delta = vector-ref[None,:]
    sign = (delta>0).to(tl.float32)-(delta<0).to(tl.float32)
    g = gc[:,None]*ref[None,:]+gd[:,None]*sign
    dot = tl.sum(g*vector,axis=1)
    g = (g-tl.where(norm[:,None]>1e-12,dot[:,None]*vector,0))/tl.maximum(norm[:,None],1e-12)
    ptr = grad_desc+index[:,None]+channel[None,:]
    tl.atomic_add(ptr,g*w00[:,None],(active&x_ok&y_ok)[:,None],sem="relaxed")
    tl.atomic_add(ptr+32,g*w01[:,None],(active&x1_ok&y_ok)[:,None],sem="relaxed")
    tl.atomic_add(ptr+W*32,g*w10[:,None],(active&x_ok&y1_ok)[:,None],sem="relaxed")
    tl.atomic_add(ptr+(W+1)*32,g*w11[:,None],(active&x1_ok&y1_ok)[:,None],sem="relaxed")
    gt = tl.sum(gc[:,None]*vector-gd[:,None]*sign,axis=0)
    tl.store(grad_target+point*32+channel,gt)


class _Scores(torch.autograd.Function):
    @staticmethod
    def forward(ctx,desc,target,grid,valid):
        h,w,_ = desc.shape
        corr = target.new_empty(valid.shape)
        dis = torch.empty_like(corr)
        forward[(len(target),)](desc,target,grid,valid,corr,dis,h,w,num_warps=4,enable_fp_fusion=False)
        ctx.save_for_backward(desc,target,grid,valid)
        return corr,dis

    @staticmethod
    def backward(ctx,corr,dis):
        desc,target,grid,valid = ctx.saved_tensors
        h,w,_ = desc.shape
        gd = torch.zeros_like(desc)
        gt = torch.empty_like(target)
        backward[(len(target),)](desc,target,grid,valid,corr.contiguous(),dis.contiguous(),
                                 gd,gt,h,w,num_warps=4,enable_fp_fusion=False)
        return gd,gt,None,None


def native_scores(desc,target,grid,valid):
    """Exact zero-padded bilinear sample, cosine and mean absolute difference."""
    return _Scores.apply(desc.contiguous(),target.contiguous(),grid.contiguous(),valid.contiguous())
