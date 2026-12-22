"""Independent test of RGB evidence for apparent depth steps including spurious ones."""

import argparse
import copy
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.aperture_renderer import linear_to_srgb
from src.ff_defocus import box, smooth
from src.ff_depth_step import StepVerifier, features, span
from src.ff_video_io import dump

from .step_train import Examples, crop


def pair(source, n, *, held=False):
    rgb, h, a, front, back, negative = source.batch(n, held=held)

    def r():
        return torch.rand(n, 1, 1, 1, device=h.device)

    # True and fake examples share the noisy geometry exactly. A fake depth
    # jump can lie on a texture, a gentle illumination gradient or elsewhere.
    im = torch.where(r() > 0.5, front, back)
    tint = r() * 0.35
    ramp = source.x[None, None] * torch.cos(6 * r()) + source.y[None, None] * torch.sin(6 * r())
    im = im * (1.0 - tint * smooth((ramp + 15.0) / 30.0))
    fake = linear_to_srgb(im)
    fake = torch.lerp(fake, box(fake, 3), r() * 0.3)
    fake = (fake + torch.randn_like(fake) * r() * 0.013).clamp(0.0, 1.0).mul(255).round() / 255
    # A subset of the negative pairs use a genuine two-sided color change
    # from the other side of the crop, disconnected from the depth transition.
    fake = torch.where(r() < 0.18, rgb.roll(rgb.shape[-1] // 2, 3), fake)
    cues = features(torch.cat((rgb, fake)), h.repeat(2, 1, 1, 1))
    valid = (span(h, 5) > 1.0) & (span(h, 15) > 2.5)
    weight = torch.cat([valid, valid & ~negative]).float()
    label = torch.cat([~negative, torch.zeros_like(negative)]).float().expand_as(weight)
    return cues, label, weight


@torch.inference_mode()
def evaluate(model, source):
    tp = fp = positive = neg = 0.0
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(70691)
        for _ in range(16):
            cues, y, w = pair(source, 16, held=True)
            yes = crop(model(cues)) > 0
            y, w = crop(y), crop(w)
            tp += float((yes * y * w).sum())
            fp += float((yes * (1 - y) * w).sum())
            positive += float((y * w).sum())
            neg += float(((1 - y) * w).sum())
    return dict(
        n_positive=int(positive),
        n_negative=int(neg),
        recall=tp / positive,
        false_positive_rate=fp / neg,
        precision=tp / max(1.0, tp + fp),
    )


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    net = StepVerifier().cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    source = Examples(args.data)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, fused=True)
    start = time.monotonic()
    args.out.mkdir(parents=True)
    for i in range(1, args.steps + 1):
        cues, target, weight = pair(source, 12)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(cues)
        loss = (
            crop(F.binary_cross_entropy_with_logits(logits, target, reduction="none")) * crop(weight)
        ).sum()
        loss = loss / crop(weight).sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 0.0001 + 0.00045 * (1.0 + math.cos(i * math.pi / args.steps))
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), max(0.012, 1.0 / i))
        if i == 1 or i % 500 == 0:
            print(i, float(loss), round(time.monotonic() - start, 1), flush=True)
    scores = evaluate(ema, source)
    torch.save(ema.state_dict(), args.out / "head.pt")
    dump(
        args.out / "scores.json",
        dict(
            seed=args.seed,
            steps=args.steps,
            params=sum(v.numel() for v in net.parameters()),
            validation=scores,
            seconds=time.monotonic() - start,
        ),
    )
    print(scores, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seed", type=int, default=2191)
    train(p.parse_args())
