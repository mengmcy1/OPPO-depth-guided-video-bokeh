// Forward only. Camera-aligned, unrotated small Gaussians.
// Each point lands on at most 2 x 2 sensor samples in the supported regime.
// Store only actual contributions. If any support or list exceeds the
// checked limits, the caller discards the entire result and uses gsplat.
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int Capacity = 256;
constexpr int Prefix = 32;
constexpr int PagesPerPixel = Capacity / Prefix - 1;
__device__ __forceinline__ int page_id(int k, int slot) {
    return k * PagesPerPixel + slot / Prefix - 1;
}

constexpr unsigned full = 0xffffffffU;
using Key = unsigned long long;
constexpr Key sentinel = ~Key(0);

// With compact storage only the first 32 intersections are dense. Every
// subsequent group of up to 32 has one allocated page. The first thread
// of a group records the page. Other threads need not wait for it.
template<bool Compact>
__global__ void scatter(
    const float3* xyz, const float3* scale, const float* opacity, const float* K,
    float focus,const float2* lens, int W, int H, int n,
    int* counts, int2* hits, int* invalid, int* pages, int4* spill) {
    const int gid = blockIdx.x*blockDim.x+threadIdx.x;
    if (gid>=n) return;
    const float3 v=xyz[gid];
    if(v.z<1.e-4f||v.z>1.e5f)return;
    const float2 o=lens[blockIdx.y];
    const float fx=K[0], fy=K[4];
    const float cx=K[2]+fx*o.x/focus, cy=K[5]+fy*o.y/focus;
    const float X=v.x-o.x,Y=v.y-o.y,iz=1.f/v.z;
    const float u=fx*X*iz+cx, r=fy*Y*iz+cy;
    const float3 s=scale[gid];
    const float jx=fx*iz,jy=fy*iz;
    const float px=-fx*(v.z*fminf((W-cx)/fx+.15f*W/fx,fmaxf(-(cx+.15f*W)/fx,X*iz)))*(iz*iz);
    const float py=-fy*(v.z*fminf((H-cy)/fy+.15f*H/fy,fmaxf(-(cy+.15f*H)/fy,Y*iz)))*(iz*iz);
    const float xx=(jx*(s.x*s.x))*jx+(px*(s.z*s.z))*px;
    const float xy=(px*(s.z*s.z))*py;
    const float yy=(jy*(s.y*s.y))*jy+(py*(s.z*s.z))*py;
    const float a=xx+.0015f,b=yy+.0015f,det=a*b-xy*xy;
    const float amp=opacity[gid]*sqrtf(fmaxf(0.f,(xx*yy-xy*xy)/det));
    if(!isfinite(u)||!isfinite(r)||!isfinite(amp)||!isfinite(det)||opacity[gid]>1.f){
        atomicExch(invalid,1);return;
    }
    if(amp<1.f/255.f)return;
    // 3.34 sigmas is conservative at alpha = 1/255 and opacity <= 1.
    if(fmaxf(a,b)*11.1556f>=1.f){atomicExch(invalid,1);return;}
    // Check footprint first: a large offscreen Gaussian could still cover the sensor.
    if(u< -1||u>W+1||r< -1||r>H+1)return;
    const int ix=__float2int_rd(u),iy=__float2int_rd(r);
    const float inv=1.f/det;
    const float c0=b*inv,c1=-xy*inv,c2=a*inv;
    int nx=a*11.1556f>=.25f?2:1,ny=b*11.1556f>=.25f?2:1;
    for(int j=0;j<ny;++j) {
        const int y=iy+(j==0?0:(r<iy+.5f?-1:1));
        if(y<0||y>=H)continue;
        for(int i=0;i<nx;++i) {
            const int x=ix+(i==0?0:(u<ix+.5f?-1:1));
            if(x<0||x>=W)continue;
            const float dx=u-(x+.5f),dy=r-(y+.5f);
            const float e=.5f*(c0*dx*dx+c2*dy*dy)+c1*dx*dy;
            const float alpha=fminf(.999f,amp*__expf(-e));
            if(e<0||alpha<1.f/255.f)continue;
            const int k=(blockIdx.y*H+y)*W+x;
            const int slot=atomicAdd(counts+k,1);
            if(slot>=Capacity) {
                atomicExch(invalid,2);
            } else if(!Compact || slot<Prefix) {
                hits[k*(Compact ? Prefix : Capacity)+slot]=make_int2(gid,__float_as_int(alpha));
            } else {
                const int size=W*H;  // one view at a time
                const int t=atomicAdd(counts+size,1);
                if(t < 4*size+Capacity) spill[t]=make_int4(k,slot,gid,__float_as_int(alpha));
                else atomicExch(invalid+1,1);
                if(slot%Prefix==0) {
                    const int page=atomicAdd(counts+size+1,1);
                    if(page<size/8+PagesPerPixel) pages[page_id(k,slot)]=page;
                    else atomicExch(invalid+1,1);
                }
            }
        }
    }
}

__device__ __forceinline__ Key load_key(int2 rec,const float3* xyz){
    return (Key(__float_as_uint(xyz[rec.x].z))<<32)|unsigned(rec.x);
}

// A kernel boundary makes all page assignments visible, even when two
// overflows for one pixel originated in different thread blocks.
__global__ void pack_tail(const int* counts,int size,const int* pages,const int4* spill,
                          int2* hits,const int* invalid) {
    if(invalid[1])return;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<counts[size];i+=blockDim.x*gridDim.x){
        const int4 v=spill[i];
        const int page=pages[page_id(v.x,v.y)];
        hits[(size+page)*Prefix+v.y%Prefix]=make_int2(v.z,v.w);
    }
}

template<bool Compact>
__device__ __forceinline__ int2 lookup(const int2* hits,const int* pages,int size,int k,int slot) {
    if(!Compact)return hits[k*Capacity+slot];
    const int page=slot<Prefix ? k : size+pages[page_id(k,slot)];
    return hits[page*Prefix+slot%Prefix];
}

// One warp per (pixel, sub-view). Order positive float depths, then the
// original point index, regardless of the scheduling order of atomic writes.
template<int C,bool Compact>
__global__ void resolve(const int* counts,const int2* hits,const float3* xyz,
                       const float* colors,int size,float* out,float* cover,
                       const int* pages,const int* invalid) {
    const int k=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(k>=size || (Compact && invalid[1]))return;
    const int n=min(counts[k],Capacity);
    float T=1.f,c[C]={};
    int2 item=lane<n?lookup<Compact>(hits,pages,size,k,lane):make_int2(-1,0);
    Key key=lane<n?load_key(item,xyz):sentinel;
    if(n<=32){
        // Bitonic sort of the sparse list in registers.
        #pragma unroll
        for(int m=2;m<=32;m*=2){
            #pragma unroll
            for(int d=m/2;d>0;d/=2){
                Key peer=__shfl_xor_sync(full,key,d);
                int ap=__shfl_xor_sync(full,item.y,d);
                bool high=((lane&m)!=0)^((lane&d)!=0);
                if(high?peer>key:peer<key){key=peer;item.y=ap;}
            }
        }
        // Use the same front-to-back order and stop rule as the reference.
        for(int i=0;i<n;i++){
            unsigned gid=__shfl_sync(full,unsigned(key),i);
            float a=__int_as_float(__shfl_sync(full,item.y,i));
            const float next=T*(1.f-a);
            if(next<=1.e-4f)break;
            if(lane==0){
                #pragma unroll
                for(int v=0;v<C;++v)c[v]+=colors[gid*C+v]*(a*T);
            }
            T=next;
        }
    }else if(n<=96){
        int2 r1=lane+32<n?lookup<Compact>(hits,pages,size,k,lane+32):make_int2(-1,0);
        int2 r2=lane+64<n?lookup<Compact>(hits,pages,size,k,lane+64):make_int2(-1,0);
        Key k1=lane+32<n?load_key(r1,xyz):sentinel;
        Key k2=lane+64<n?load_key(r2,xyz):sentinel;
        for(int i=0;i<n;++i){
            Key win=min(key,min(k1,k2));
            #pragma unroll
            for(int d=16;d;d/=2){
                Key peer=__shfl_xor_sync(full,win,d);
                win=min(win,peer);
            }
            int src=__ffs(__ballot_sync(full,win==key||win==k1||win==k2))-1;
            int bits=win==key?item.y:(win==k1?r1.y:r2.y);
            float a=__int_as_float(__shfl_sync(full,bits,src));
            const float next=T*(1.f-a);
            if(next<=1.e-4f)break;
            if(lane==0){
                #pragma unroll
                for(int v=0;v<C;++v)c[v]+=colors[unsigned(win)*C+v]*(a*T);
            }
            T=next;
            if(key==win)key=sentinel;
            if(k1==win)k1=sentinel;
            if(k2==win)k2=sentinel;
        }
    }else{
        // Strong compression at a moving contour can occasionally bring
        // more than three warps of hits onto a single pixel.
        Key last=0;
        for(int i=0;i<n;++i){
            Key win=sentinel;
            int bits=0;
            for(int j=lane;j<n;j+=32){
                int2 q=lookup<Compact>(hits,pages,size,k,j);
                Key cand=load_key(q,xyz);
                if(cand>last && cand<win){win=cand;bits=q.y;}
            }
            #pragma unroll
            for(int d=16;d;d/=2){
                Key peer=__shfl_xor_sync(full,win,d);
                int op=__shfl_xor_sync(full,bits,d);
                if(peer<win){win=peer;bits=op;}
            }
            if(win==sentinel) break;
            const float a=__int_as_float(bits);
            const float next=T*(1.f-a);
            if(next<=1.e-4f)break;
            if(lane==0){
                #pragma unroll
                for(int v=0;v<C;++v)c[v]+=colors[unsigned(win)*C+v]*(a*T);
            }
            last=win;
            T=next;
        }
    }
    if(lane==0){
        #pragma unroll
        for(int v=0;v<C;++v)out[k*C+v]=c[v];
        cover[k]=1.f-T;
    }
}
} // namespace

extern "C" int run_small(
    const float3* points,const float3* scales,const float* opacity,const float* colors,
    const float* K,float focus,const float2* offsets,int W,int H,int n,int C,int rays,
    int* counts,int2* hits,int* invalid,float* out,float* alpha,cudaStream_t stream,
    int* pages,int4* spill){
    if(rays!=1 || (pages==nullptr)!=(spill==nullptr))return int(cudaErrorInvalidValue);
    const int size=W*H;
    if(pages) {
        scatter<true><<<(n+255)/256,256,0,stream>>>(
            points,scales,opacity,K,focus,offsets,W,H,n,counts,hits,invalid,pages,spill);
        pack_tail<<<min(256,1+size/1024),256,0,stream>>>(counts,size,pages,spill,hits,invalid);
    } else {
        scatter<false><<<(n+255)/256,256,0,stream>>>(
            points,scales,opacity,K,focus,offsets,W,H,n,counts,hits,invalid,nullptr,nullptr);
    }
    if(C==3){
        if(pages)resolve<3,true><<<(size+3)/4,128,0,stream>>>(counts,hits,points,colors,size,out,alpha,pages,invalid);
        else resolve<3,false><<<(size+3)/4,128,0,stream>>>(counts,hits,points,colors,size,out,alpha,nullptr,invalid);
    }else if(C==8){
        if(pages)resolve<8,true><<<(size+3)/4,128,0,stream>>>(counts,hits,points,colors,size,out,alpha,pages,invalid);
        else resolve<8,false><<<(size+3)/4,128,0,stream>>>(counts,hits,points,colors,size,out,alpha,nullptr,invalid);
    }else return int(cudaErrorInvalidValue);
    return int(cudaGetLastError());
}

// Forward-only counterpart of ovg_connected_depth.subdivide. Keep the
// discrete diagonal choice, fallback ordering, and FP32 rounding of NumPy.
namespace {
__device__ __forceinline__ bool joined(const uint8_t* cuts,int H,int W,
                                       int y,int x,int dy,int dx) {
    if (dy < 0 || (dy == 0 && dx < 0)) {
        y += dy; x += dx; dy = -dy; dx = -dx;
    }
    if (y < 0 || y >= H || x < 0 || x >= W) return false;
    int channel = dy == 0 ? 0 : (dx == 0 ? 1 : (dx == 1 ? 2 : 3));
    return !cuts[(channel*H+y)*W+x];
}

__device__ __forceinline__ float val(const float* inv,int H,int W,int y,int x) {
    if (y < 0 || y >= H || x < 0 || x >= W) return 0.f;
    return inv[y*W+x];
}

__device__ __forceinline__ float blend(float a,int wa,float b,int wb,float c,int wc) {
    return __fadd_rn(__fadd_rn(__fmul_rn(a,wa/5.f),__fmul_rn(b,wb/5.f)),__fmul_rn(c,wc/5.f));
}

__global__ void refine_grid(const float* depth,const float* inv,const uint8_t* cuts,
                             int H,int W,float* fine) {
    int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= 25*H*W) return;
    const int row = j/(W*5), col = j%(W*5);
    const int y = row/5, x = col/5, dy = row%5-2, dx = col%5-2;
    if (!dx && !dy) { fine[j]=depth[y*W+x]; return; }
    const int sy = dy < 0 ? -1 : 1, sx = dx < 0 ? -1 : 1;
    const int u = abs(dx), w = abs(dy);
    float p = inv[y*W+x];
    if (y+sy >= 0 && y+sy < H && x+sx >= 0 && x+sx < W) {
        float q = inv[y*W+x+sx], r = inv[(y+sy)*W+x], s = inv[(y+sy)*W+x+sx];
        float own = fabsf(p-s), other = fabsf(q-r);
        bool owner = own < other || (own == other && sy == sx);
        bool horiz = joined(cuts,H,W,y,x,0,sx);
        bool vert = joined(cuts,H,W,y,x,sy,0);
        if (!owner && horiz && vert && joined(cuts,H,W,y,x+sx,sy,-sx)) {
            fine[j]=__fdiv_rn(1.f,blend(p,5-u-w,q,u,r,w)); return;
        }
        if (owner && joined(cuts,H,W,y,x,sy,sx)) {
            if (u>=w && horiz && joined(cuts,H,W,y,x+sx,sy,0)) {
                fine[j]=__fdiv_rn(1.f,blend(p,5-u,q,u-w,s,w)); return;
            }
            if (w>u && vert && joined(cuts,H,W,y+sy,x,0,sx)) {
                fine[j]=__fdiv_rn(1.f,blend(p,5-w,r,w-u,s,u)); return;
            }
        }
    }
    // Largest positive projection onto a legal incident segment. The
    // ordinal resolves ties exactly like the reference sequence of tests.
    constexpr int ey[] = {0,1,1,1,0,-1,-1,-1};
    constexpr int ex[] = {1,0,1,-1,-1,0,-1,1};
    float estimate=p;
    int best=0;
    #pragma unroll
    for (int i=0; i<8; ++i) {
        const int d = ey[i]*dy + ex[i]*dx;
        const int len = ey[i]*ey[i] + ex[i]*ex[i];
        const int rank = 2*d*d/len;
        if (d>0 && rank>best && joined(cuts,H,W,y,x,ey[i],ex[i])) {
            float adjacent = val(inv,H,W,y+ey[i],x+ex[i]);
            estimate=__fadd_rn(__fmul_rn(p,(5*len-d)/(5.f*len)),
                               __fmul_rn(adjacent,d/(5.f*len)));
            best=rank;
        }
    }
    fine[j]=__fdiv_rn(1.f,estimate);
}
} // namespace

extern "C" int refine_small(const float* depth,const float* inv,const uint8_t* cuts,
                            int H,int W,float* fine,cudaStream_t stream) {
    refine_grid<<<(25*W*H+255)/256,256,0,stream>>>(depth,inv,cuts,H,W,fine);
    return int(cudaGetLastError());
}
