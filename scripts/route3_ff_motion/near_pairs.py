"""Order-swapped negatives on the original training exposures.

For a static background the time average of transmittance is 1-alpha.
Replacing the plate changes the sharp linear observation by
(1-alpha) * strip_opacity * (strip_color - plate). Do not do this for
moving backgrounds: their color and visibility vary together in time.
"""

import json

import numpy as np
import torch

from src.aperture_renderer import linear_to_srgb, srgb_to_linear


def paired_data(images, folder, split):
    """Read only the corresponding labeled crops. Check alignment before use."""
    if split not in ("train", "dev"):
        raise ValueError(split)
    root = folder / "plates" / split
    labels = json.loads((folder / split / "index.json").read_text())
    offset = matched = 0
    layers = []
    for path in sorted(root.glob("[0-9][0-9][0-9][0-9].npz")):
        if offset >= len(labels):
            break
        with np.load(path) as z:
            count = int(z["same"])
            info = json.loads(str(z["info"]))[:count]
            batch = z["images"][:count]
        if count <= 0:
            raise ValueError("Missing matching exposures")
        keep = []
        radii = []
        for j, item in enumerate(info):
            base = labels[offset + j]
            assert all(item[k] == base[k] for k in ("name", "bg", "kind", "seed", "k"))
            if item["kind"] != "occluder":
                keep.append(j)
                radii.append(0.0 if item["kind"] == "pan" else item["k"])
        offset += count
        values = torch.as_tensor(batch[keep], device=images.device)
        original = images[matched : matched + len(keep), :6]
        if not torch.equal((original.float() * 255).round().byte(), values[..., :6].permute(0, 3, 1, 2)):
            raise ValueError("Plate and image order differ")
        matched += len(keep)
        info = values[..., [6, 7, 8, 10]].permute(0, 3, 1, 2).float() / 255
        # Channel five stores a positive distance in diopters times the
        # reference lens factor. Zero selects the plain negative.
        scale = info.new_tensor(radii).view(-1, 1, 1, 1).expand_as(info[:, :1])
        layers.append(torch.cat((info, scale), 1).half())
    if matched != len(images) or offset != len(labels):
        raise ValueError("Missing original crops")
    return torch.cat((images, torch.cat(layers)), 1)


def rear_example(raw, plate_info, opacity, pm, free, guidance, generator):
    """An intervention for supervision only. Zero aperture throughout."""
    background, alpha, far = plate_info.split((3, 1, 1), 1)
    fraction = 0.2 + 0.6 * torch.rand((len(raw), 1, 1, 1), device=raw.device, generator=generator)
    static = (far > 0).float()
    visibility = (1 - alpha) * static
    sharp = srgb_to_linear(raw) + visibility * (pm - opacity * srgb_to_linear(background))
    image = (linear_to_srgb(sharp.clamp(0, 1)) * 255).round() / 255
    # The matched absent observation stays exact wherever nothing can appear.
    changed = (opacity > 0) & (visibility > 0)
    image = torch.where(changed, image, raw)
    disparity = torch.lerp(free, -fraction * far, guidance * visibility)
    return image, disparity
