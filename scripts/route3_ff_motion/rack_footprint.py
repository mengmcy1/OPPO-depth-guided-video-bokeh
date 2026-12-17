"""Sensor-phase test independent of any video, pose or validation score.

A source square and the sensor box each have variance 1/12 on either
axis. Their overlap is a tent on a plane. Compare with the actual K
normalization, alpha cutoff and ordered projection used for focus pulls.
"""

import argparse
import math

import numpy as np
from route3_ff_atb import put

from route3_ff_motion.rack_atb import OUT
from src.ff_rack import RASTER_EPS as EPS
from src.ff_rack import basis as kernel

DEST = OUT / "sensor"
MASS = 0.09 * 0.35**2


def basis(mode):
    if mode in ("initial", "moment"):
        return [0.0], *kernel(mode)
    elif mode == "quadrature":
        offsets = [-0.5 / math.sqrt(3), 0.5 / math.sqrt(3)]
        variance = 1 / 12
    else:
        raise ValueError(mode)
    var = variance - EPS
    return offsets, math.sqrt(var), MASS / (len(offsets) ** 2 * var)


def analyze(mode):
    steps = 64
    u = np.linspace(-0.5, 0.5, steps + 1)
    x, y = np.meshgrid(u, u)
    offsets, s, a = basis(mode)
    v = s * s + EPS
    base = a * s * s / v
    values = np.arange(-2, 3)
    weight = np.zeros((*x.shape, len(values), len(values)))
    truth = weight.copy()
    t = np.ones_like(x)
    for iy, r in enumerate(values):
        for oy in offsets:
            for ix, c in enumerate(values):
                truth[..., iy, ix] = np.maximum(0, 1 - abs(x - c)) * np.maximum(0, 1 - abs(y - r))
                for ox in offsets:
                    ray = base * np.exp(-((x - c - ox) ** 2 + (y - r - oy) ** 2) / (2 * v))
                    ray[ray < 1.0 / 255] = 0
                    weight[..., iy, ix] += t * ray
                    t *= 1 - ray
    mass = 1 - t
    assert mass.min() > 0
    weight /= mass[..., None, None]
    err = weight - truth
    shift_at_origin = weight[steps // 2, steps // 2, 2, 2]
    spatial = np.mean(np.sum(err * err, (-1, -2))) ** 0.5
    temporal = np.concatenate([np.sum(np.diff(err, axis=i) ** 2, (-1, -2)).ravel() for i in (0, 1)])
    return dict(
        offsets=offsets,
        sigma=s,
        opacity=a,
        mass=MASS,
        minimum=float(mass.min()),
        maximum=float(mass.max()),
        central_response=float(shift_at_origin),
        spatial_rms=float(spatial),
        temporal_rms=float(temporal.mean() ** 0.5),
        maximum_change=float(temporal.max() ** 0.5),
        step=1.0 / steps,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    DEST.mkdir(exist_ok=True)
    results = {method: analyze(method) for method in ("initial", "moment", "quadrature")}
    print(results)
    put(DEST / "basis.json", results)
