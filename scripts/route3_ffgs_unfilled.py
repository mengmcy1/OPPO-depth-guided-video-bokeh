"""Shared native no-F2 and sub-aperture neutral-fill renderer."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
from gsplat import rasterization
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

from route3_v2data_ffgs import disp
from src.ovg_optics import raster, subcamera


ALPHA=.5
FAR_SIDE=.03


def visible_background(alpha, depth):
    ready=(alpha>=ALPHA)&np.isfinite(depth)&(depth>0)
    if not ready.any():
        return ready
    near=np.where(ready,depth,np.finfo(np.float32).max).astype(np.float32,copy=False)
    nearby=cv2.erode(near,np.ones((3,3),np.uint8),borderType=cv2.BORDER_REPLICATE)
    farther=ready & ((depth>=float(np.median(depth[ready]))) | (depth>=(1+FAR_SIDE)*nearby.astype(np.float64)))
    return farther


def fill_neutral(rgb,alpha,depth):
    """Copy nearest rendered background color within the same sub-aperture."""
    need=alpha<ALPHA
    if not need.any():
        return rgb,0,0
    bg=visible_background(alpha,depth)
    if not bg.any():
        return rgb,int(need.sum()),0
    yy,xx=distance_transform_edt(~bg,return_distances=False,return_indices=True)
    source_y,source_x=yy[need],xx[need]
    color=rgb[source_y,source_x]/alpha[source_y,source_x,None]
    out=rgb.copy()
    out[need]+=(1-alpha[need,None])*color
    return out,int(need.sum()),int(need.sum())


def rgba_depth(cloud,K,focus,ray):
    intr,view=subcamera(K,focus,ray)
    image,alpha,_=rasterization(cloud.means,cloud.quats,cloud.scales,cloud.opacities,cloud.colors,
        view[None],intr[None],512,512,packed=False,render_mode="RGB+ED",
        rasterize_mode="antialiased",eps2d=.0015,near_plane=1e-4,far_plane=1e5)
    return image[0,...,:3],alpha[0,...,0],image[0,...,3]


def pupil_images(rgb,alpha,depth,with_f2):
    neutral,holes,filled=fill_neutral(rgb,alpha,depth)
    images=dict(no_F2=rgb,neutral=neutral)
    if with_f2 is not None:
        images["with_F2"]=with_f2
    return images,holes,filled


def pupil_results(cloud,K,focus,offsets,background):
    # Keep light integration in its original offset order while computing the
    # same nearest-background lookup on the CPU alongside rasterization.
    with ThreadPoolExecutor(max_workers=3) as workers:
        pending=deque()
        for index,ray in enumerate(offsets):
            rgb,alpha,depth=rgba_depth(cloud,K,focus,ray)
            fill=(rgb+(1-alpha[...,None])*background[index]).cpu().numpy() if background is not None else None
            pending.append(workers.submit(pupil_images,*(x.cpu().numpy() for x in (rgb,alpha,depth)),fill))
            if len(pending)==6:
                yield pending.popleft().result()
        for result in pending:
            yield result.result()


def evaluate_images(cloud,K,focus,offsets,background,*,neutral_only=False):
    sums={}
    hole_pixels,filled_pixels=0,0
    if background is None and not neutral_only:
        # Multiview uses complete cloud and blacks out all absent coverage.
        layers=(raster(cloud,K,focus,r,512,512).clamp(0,1).sum(0) for r in offsets.split(4))
        rendered=disp(sum(layers)/len(offsets))
        return dict(no_F2=rendered),{}
    for images,n,k in pupil_results(cloud,K,focus,offsets,background):
        hole_pixels+=n
        filled_pixels+=k
        for key,img in images.items():
            if key not in sums:
                sums[key]=np.clip(img,0,1).astype(np.float64)
            else:
                sums[key]+=np.clip(img,0,1)
    return {key:disp(torch.from_numpy((value/len(offsets)).astype(np.float32))) for key,value in sums.items()},dict(
        subapertures=len(offsets),hole_pixels=hole_pixels,neutral_filled=filled_pixels)
