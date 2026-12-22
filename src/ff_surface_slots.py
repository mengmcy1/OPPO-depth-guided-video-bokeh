"""Composite the measured footprint of each predicted sheet in local depth order.

Slot indices must persist from the producer. Neither semantic classes nor
ground-truth depth are accepted by this renderer. Supplying correct sheets in
a synthetic test is an explicit upper-bound condition.
"""

import torch

from .ff_aperture_visibility import exclusive_product


def compose_slots(hits, cloud, slot, background, count, *, within="density", fixed=False):
    """Pool only within a sheet and depth-sort the resulting fragments per ray.

    Missing entries remain transparent. Nearby but distinct sheets never share
    a normalizer, even if their inverse depths coincide. This reference version
    assumes one local intersection per sheet. A folded sheet needs extra slots.
    """
    if slot.shape != cloud.disparity.shape or slot.dtype != torch.long or count < 1:
        raise ValueError("One integer sheet index per Gaussian is required")
    rays, ids, mass = hits
    if not len(rays):
        return background
    key = rays * count + slot[ids]
    if within == "density":
        # Preserve the preexisting order inside each sheet. The weight
        # transmittance must restart for each new ray and sheet.
        order = torch.argsort(key, stable=True)
        key, ids, mass = key[order], ids[order], mass[order]
        start = torch.ones_like(key, dtype=torch.bool)
        start[1:] = key[1:] != key[:-1]
        mass = mass * exclusive_product(mass, start)
    elif within != "linear":
        raise ValueError(within)
    n = background.numel() // 3
    d = cloud.disparity[ids, None]
    payload = torch.cat([cloud.rgba[ids], d, torch.ones_like(d)], 1)
    total = background.new_zeros((n * count, 6)).index_add_(0, key, payload * mass[:, None])
    value = (total[:, :5] / total[:, 5:].clamp_min(1.0e-10)).view(n, count, 5)
    if not fixed:
        order = value[..., 4].argsort(dim=1, descending=True, stable=True)
        value = value.gather(1, order[..., None].expand(-1, -1, 5))
    signal = background.reshape(-1, 3)
    for i in reversed(range(count)):
        signal = value[:, i, :3] + (1.0 - value[:, i, 3:4].clamp(0, 1)) * signal
    return signal.view_as(background)
