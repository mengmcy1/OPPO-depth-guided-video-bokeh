"""Memory-limited wrappers for the frozen, offline VDA-L front end.

Split only the independent per-image feature encoder and pointwise MLPs.
Temporal attention and the temporal window are left exactly as configured.
Applied after loading the upstream state dict. The upstream repo is read-only.
"""

import torch
from torch import nn


class FrameEncoder(nn.Module):
    def __init__(self, base, size):
        super().__init__()
        self.base = base
        self.size = size

    def get_intermediate_layers(self, x, indices, *, return_class_token):
        if not return_class_token or torch.is_grad_enabled():
            raise RuntimeError("Use the inference-only VDA token interface")
        chunks = [
            self.base.get_intermediate_layers(v, indices, return_class_token=True) for v in x.split(self.size)
        ]
        layers = []
        for observations in zip(*chunks, strict=True):
            patch, cls = zip(*observations, strict=True)
            layers.append((torch.cat(patch), torch.cat(cls)))
        return tuple(layers)


class PointMLP(nn.Module):
    def __init__(self, base, chunk):
        super().__init__()
        self.base = base
        self.chunk = chunk

    def forward(self, x):
        return torch.cat([self.base(part) for part in x.split(self.chunk)])


def split_independent(net, frame_batch=8, ff_batch=4):
    """Per-clip inference only. Evaluates complete time series before each MLP."""
    if net.training or frame_batch < 1 or ff_batch < 1 or isinstance(net.pretrained, FrameEncoder):
        raise ValueError("Configure an unwrapped VDA-L in eval mode once")
    if frame_batch < 32:
        net.pretrained = FrameEncoder(net.pretrained, frame_batch)
    for module in net.head.motion_modules:
        for block in module.temporal_transformer.transformer_blocks:
            if ff_batch < 32:
                block.ff = PointMLP(block.ff, ff_batch)
    return net.eval()


class DeferredDecoder(nn.Module):
    """Stream the two high-resolution skips after the final time-mixing operation.

    This adapter uses the loaded ViT-L modules directly. It is specific to
    offline VDA with no class readout or streaming state. Low-resolution
    features retain the complete temporal axis throughout attention.
    """

    def __init__(self, base, chunk=4):
        super().__init__()
        self.base = base
        self.chunk = chunk
        if base.use_clstoken or len(base.motion_modules) != 4:
            raise ValueError("Expected the ViT-L offline head")

    def forward(self, tokens, h, w, length):
        from torch.nn import functional as F

        model = self.base
        stages = model.scratch
        n = tokens[0][0].shape[0]
        if self.training or torch.is_grad_enabled() or n != length:
            raise ValueError("Expected one inference window")

        def expand(index, selection=slice(None)):
            values = tokens[index][0][selection].transpose(1, 2).unflatten(2, (h, w)).contiguous()
            return model.resize_layers[index](model.projects[index](values))

        def time_filter(index, x):
            sequence = x.transpose(0, 1).unsqueeze(0)
            out, _ = model.motion_modules[index](sequence, None)
            return out.squeeze(0).transpose(0, 1)

        # Skip maps 1 and 2 are not used by the time filters.
        skip = stages.layer3_rn(time_filter(0, expand(2)))
        deep = stages.layer4_rn(time_filter(1, expand(3)))
        x = time_filter(2, stages.refinenet4(deep, size=(h, w)))
        del deep
        sequence = time_filter(3, stages.refinenet3(x, skip, size=(2 * h, 2 * w)))
        del x, skip
        result = []
        for i in range(0, n, self.chunk):
            sel = slice(i, i + self.chunk)
            b = stages.layer2_rn(expand(1, sel))
            x = stages.refinenet2(sequence[sel], b, size=(4 * h, 4 * w))
            a = stages.layer1_rn(expand(0, sel))
            x = stages.output_conv1(stages.refinenet1(x, a))
            x = F.interpolate(x, size=(14 * h, 14 * w), mode="bilinear", align_corners=True)
            with torch.autocast(device_type="cuda", enabled=False):
                depth = stages.output_conv2(x.float())
            result.append(depth.to(x.dtype))
            del a, b, x
        return torch.cat(result), []


def memory_mode(net, frame_batch, *, hidden_batch=4, deferred=True):
    split_independent(net, frame_batch, ff_batch=hidden_batch)
    if deferred:
        net.head = DeferredDecoder(net.head)
    return net.eval()


def defer_high_resolution(net):
    """Keep all ViT and temporal operations at the source batch sizes."""
    if net.training or isinstance(net.head, DeferredDecoder):
        raise ValueError("Configure the frozen offline VDA once after loading")
    net.head = DeferredDecoder(net.head).eval()
    return net
