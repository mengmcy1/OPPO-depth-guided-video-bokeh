"""Hold the predicted guide fixed while changing imaging artifacts, not the optical label."""

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from torch.nn import functional as F

from route3_ff_motion.camera_report import tidy
from route3_ff_motion.input_aperture_train import DEST, SEED, exposures, fit, models
from route3_ff_motion.render import restore
from src.aperture_renderer import linear_to_srgb, srgb_to_linear
from src.ff_input_aperture import InputAperture, variance


@torch.no_grad()
def degrade(data, *, training):
    rng = np.random.default_rng(SEED + 11)
    photos = []
    for v in (data[:, :3].float().clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy():
        quality = int(rng.integers(65, 98)) if training else 85
        ok, packet = cv2.imencode(".jpg", v[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        assert ok
        photos.append(cv2.imdecode(packet, cv2.IMREAD_COLOR)[:, :, ::-1])
    jpg = torch.as_tensor(np.stack(photos), device=data.device).permute(0, 3, 1, 2).half() / 255
    spatial = []
    motion = []
    for batch in data.split(64):
        v = batch[:, :3].float()
        k = int(rng.choice([5, 9, 17])) if training else 13
        sweep = F.avg_pool2d(srgb_to_linear(v), (1, k), 1, (0, k // 2), count_include_pad=False)
        motion.append(linear_to_srgb(sweep).clamp(0, 1))
        factor = float(rng.choice([0.41, 0.59, 0.72, 0.83])) if training else 0.5
        lo = F.interpolate(v, scale_factor=factor, mode="area")
        spatial.append(F.interpolate(lo, size=v.shape[2:], mode="bicubic", align_corners=False).clamp(0, 1))

    def quantize(x):
        return (torch.cat(x) * 255).round().half() / 255

    return [jpg, quantize(motion), quantize(spatial)]


@torch.inference_mode()
def stress(inputs, target, nets):
    output = {}
    levels = target.cpu().numpy()
    for name, z in zip(
        ("native", "jpeg85", "sweep13", "resize_half"),
        [inputs[:, :3], *degrade(inputs, training=False)],
        strict=True,
    ):
        values = torch.cat((z, inputs[:, 3:]), 1)
        results = {}
        for k, net in nets.items():
            v = torch.cat([variance(net(x.float())) for x in values.split(48)]).cpu().numpy().clip(0, 1)
            cases = []
            for i in range(4):
                a = np.sqrt(v[i::4])
                err = a - levels[i::4]
                cases.append(
                    dict(
                        n=len(a),
                        med=np.median(a),
                        mae=np.mean(abs(err)),
                        var_mae=np.mean(abs(v[i::4] - levels[i::4] ** 2)),
                        reduced_gt5=int((np.sqrt(1 - v[i::4]) < 0.95).sum()),
                    )
                )
            results[k] = dict(modes=cases, predicted=v)
        print(
            name,
            [(k, np.round([row["med"] for row in w["modes"]], 3).tolist()) for k, w in results.items()],
            flush=True,
        )
        output[name] = results
    return tidy(output)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    x, y = exposures("dev")
    if not (DEST / "base-stress.json").exists():
        put(DEST / "base-stress.json", stress(x, y, models()))
    if not (DEST / "aug" / "train.json").exists():
        data, labels = exposures("train")
        fit(data, labels, "aug", perturbations=degrade(data, training=True))
        del data
    net = restore(InputAperture(True), DEST / "aug/net.pt")
    put(DEST / "robust-stress.json", stress(x, y, {"aug": net}))


if __name__ == "__main__":
    main()
