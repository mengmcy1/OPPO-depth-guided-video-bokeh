"""DA3-specific residual gating for the frozen Stage 1 input convention."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .ovg_net import OVGNet, masked_mean


INITIAL_GATE = 0.20
BCE_WEIGHT = 0.10


class DA3GateOVGNet(OVGNet):
    def __init__(self, encoder, learned_prior_selection=False):
        super().__init__(encoder, learned_prior_selection)
        self.da3_gate = nn.Conv2d(65, 1, 1)
        nn.init.zeros_(self.da3_gate.weight)
        nn.init.constant_(self.da3_gate.bias, math.log(INITIAL_GATE / (1 - INITIAL_GATE)))

    def apply_inverse_depth_residual(self, fused, final, phi, priors, confidence):
        logits = self.da3_gate(torch.cat((phi, confidence[:, 1:2]), dim=1))[:, 0]
        gate = logits.sigmoid()
        return fused + gate * (final - fused), dict(da3_gate={
            "logits": logits, "probability": gate, "fused": fused, "final": final})


def gate_loss(proposal, depth, valid):
    support = valid & torch.isfinite(depth) & (depth > 0)
    with torch.no_grad():
        truth = torch.where(support, depth, 1.).reciprocal()
        target = (proposal["final"] - truth).abs() < (proposal["fused"] - truth).abs()
    loss = F.binary_cross_entropy_with_logits(proposal["logits"], target.to(depth.dtype), reduction="none")
    return masked_mean(loss, support), support, target
