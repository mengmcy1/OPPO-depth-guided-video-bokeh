"""An optional discrete far-depth hypothesis, using only observed inputs."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from src.ovg_net import OVGNet, project, resize, sample


COARSE_MIN_M = .5
COARSE_MAX_M = 20.
COARSE_BINS = 16
FINE_BINS = 8
LOG_STEP = math.log(COARSE_MAX_M / COARSE_MIN_M) / (COARSE_BINS - 1)
NEIGHBOR_CONFIDENCE = .6
OCCLUSION_MARGIN = 1.05
BCE_WEIGHT = 1.
CHUNK_SIZE = 2048


def match_candidates(z_depth, ray, descriptor, other, inputs, batch):
    xyz = ray[:, None] * z_depth[..., None]
    cost = torch.zeros_like(z_depth)
    accepted = torch.zeros_like(z_depth)
    available = torch.zeros_like(z_depth)
    known = torch.zeros_like(z_depth)
    rejected = torch.zeros_like(z_depth)
    for view, features in enumerate(other):
        grid, visible, z = project(xyz, inputs["pose"][batch], inputs["neighbor_pose"][batch, view],
                                   inputs["neighbor_K"][batch, view], inputs["rgb"].shape[-2:])
        observed = sample(inputs["neighbor_depth"][batch, view, None], grid, mode="nearest")[...,0]
        confidence = sample(inputs["neighbor_conf"][batch, view, None], grid, mode="nearest")[...,0]
        trusted = visible & (confidence >= NEIGHBOR_CONFIDENCE) & (observed > 0) & torch.isfinite(observed)
        occluded = trusted & (z > OCCLUSION_MARGIN * observed)
        keep = visible & ~occluded
        correlation = (sample(features, grid) * descriptor[:, None]).sum(-1)
        cost = cost + torch.where(keep, correlation, 0.)
        accepted = accepted + keep
        available = available + visible
        known = known + trusted
        rejected = rejected + occluded
    return (torch.where(accepted > 0, cost / accepted.clamp_min(1), -2.),
            accepted, available, known, rejected)


def search(ray, descriptor, other, inputs, batch):
    dtype, device = ray.dtype, ray.device
    base = torch.linspace(math.log(COARSE_MIN_M), math.log(COARSE_MAX_M), COARSE_BINS,
                          device=device, dtype=dtype)
    with torch.no_grad():
        z = base.exp()[None].expand(len(ray), -1)
        score, accept, view, known, rejected = match_candidates(z, ray, descriptor, other, inputs, batch)
        winner = base[score.argmax(-1)]
        # Count hypotheses rejected in every view in which they could be projected.
        rejected_bins = ((view > 0) & (accept == 0)).sum(-1)
        potential = (view > 0).sum(-1)
        observed = known.sum(-1) / view.sum(-1).clamp_min(1)
        conflicts = ((rejected > 0) & (accept > 0)).sum(-1)
    fine = winner[:, None] + torch.linspace(-LOG_STEP / 2, LOG_STEP / 2, FINE_BINS, device=device, dtype=dtype)
    fine = fine.clamp(math.log(COARSE_MIN_M), math.log(COARSE_MAX_M))
    fine_scores, count, _, _, _ = match_candidates(fine.exp(), ray, descriptor, other, inputs, batch)
    idx = fine_scores.argmax(-1, keepdim=True)
    chosen = fine.gather(1, idx)[:,0]
    if torch.is_grad_enabled():
        # The forward value is the winning bin. This gradient lets the output
        # loss improve fine matching without mixing the selected depths.
        expectation = (fine_scores.mul(8).softmax(-1) * fine).sum(-1)
        chosen = chosen + (expectation - expectation.detach())
    supported = count.gather(1, idx)[:,0] > 0
    values = torch.stack(((-chosen).exp(), fine_scores.gather(1,idx)[:,0], supported.to(dtype),
                          fine[:,0], fine[:,-1], rejected_bins, potential, observed, conflicts), dim=0)
    return values


class FarHypothesisOVGNet(OVGNet):
    needs_search_context = True

    def __init__(self, encoder, learned_prior_selection=False):
        super().__init__(encoder, learned_prior_selection)
        self.far_selector = nn.Sequential(nn.Conv2d(64+10, 16, 1), nn.GELU(), nn.Conv2d(16,1,1))
        nn.init.constant_(self.far_selector[-1].bias, -2.)

    def prior_hypothesis(self, local, phi, rgb, confidence, motion, context, inputs):
        if context is None:
            return local, {}
        target, other, ray, static, local_score = context
        b, _, h, w = target.shape
        fields = []
        for i in range(b):
            y, x = static[i].nonzero().T
            maps = target.new_zeros(9, h, w)
            for sy, sx in zip(y.split(CHUNK_SIZE), x.split(CHUNK_SIZE), strict=True):
                if sy.numel():
                    maps[:,sy,sx] = search(ray[i,sy,sx], target[i,:,sy,sx].T, other[i], inputs, i)
            fields.append(maps)
        small = torch.stack(fields)
        full = F.interpolate(small, local.shape[-2:], mode="nearest")
        far, score, available, lo, hi, rejected, potential, observed, conflicts = full.unbind(dim=1)
        local_score = F.interpolate(local_score[:,None], local.shape[-2:], mode="nearest")[:,0]
        valid = (available > 0) & ~motion
        far = torch.where(valid,far,local)
        evidence = torch.stack((local,far,local_score,score,rejected/COARSE_BINS,potential/COARSE_BINS,
                                observed,conflicts/COARSE_BINS,confidence,valid.to(phi.dtype)), dim=1)
        logits = self.far_selector(torch.cat((phi,evidence),dim=1))[:,0]
        probability = torch.where(valid, logits.sigmoid(), 0.)
        selected = probability > .5
        result = local.lerp(far, probability) if self.training else torch.where(selected,far,local)
        hypotheses = dict(local=local, far=far, logits=logits, probability=probability, valid=valid,
                          selected=selected, far_score=score, local_score=local_score,
                          low_log_m=lo, high_log_m=hi, rejected=rejected,
                          potential=potential, observed=observed, conflicts=conflicts)
        return result, {"far_hypothesis":hypotheses}


def selection_loss(proposals, depth, valid_gt):
    truth = depth.clamp_min(.05).reciprocal()
    mask = proposals["valid"] & valid_gt & torch.isfinite(depth) & (depth > 0)
    target = (proposals["far"].detach()-truth).abs() < (proposals["local"].detach()-truth).abs()
    loss = F.binary_cross_entropy_with_logits(proposals["logits"],target.to(depth.dtype),reduction="none")
    return torch.where(mask,loss,0.).sum()/mask.sum().clamp_min(1), mask


def diagnostic(proposals, depth, mask):
    log_depth = depth.clamp_min(.05).log()
    # Fine bins tile the explored interval with half a sample of slack at its edges.
    tolerance = LOG_STEP / (2 * (FINE_BINS-1))
    searched = proposals["high_log_m"] > proposals["low_log_m"]
    covered = (searched & (log_depth >= proposals["low_log_m"]-tolerance) &
               (log_depth <= proposals["high_log_m"]+tolerance) &
               (depth >= COARSE_MIN_M) & (depth <= COARSE_MAX_M))
    # A projected far proposal can lack enough photometric support to authorize selection.
    valid = proposals["valid"]
    better = valid & (proposals["far_score"] > proposals["local_score"])
    def count(values):
        return int((mask & values).sum())
    return dict(pixels=int(mask.sum()), searched=count(searched), fine_covered=count(covered), matched=count(valid),
                beats_local=count(better), selected=count(proposals["selected"]))
