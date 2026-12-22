"""Independent visibility check. Three seeds x twelve two/three-plane configurations.

Known geometry and hidden colors are an upper-bound condition. This suite
isolates rendering from inference. It does not reproduce a third party's
undisclosed scenes. Held-out colors set a single soft-z coefficient.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_aperture_visibility import pack, projection, ray_block
from src.ff_optical_gs import display, pull_views
from src.ff_quadrature import pupil
from src.ff_video_io import dump

from .stats import read

H, W = 96, 128
RMAX = 10.0
CASES = [(1.0, 6.0), (0.4, 10.0), (0.0, 8.0)]
BETAS = (0.0, 2.0, 4.0, 8.0, 12.0, 20.0, 32.0)
SEEDS = (3101, 3102, 3103)
PILOT = 3000


def texture(rng, i):
    y, x = np.mgrid[:H, :W]
    smooth = cv2.resize(rng.random((9, 12, 3)).astype("f"), (W, H), interpolation=cv2.INTER_CUBIC)
    wave = np.cos(0.72 * x + 0.13 * y + i)[:, :, None]
    a = 0.065 + 0.62 * smooth + 0.13 * wave + 0.035 * rng.normal(size=smooth.shape)
    return np.clip(a, 0.008, 0.98).astype("f")


def geometry(rng, k):
    y, x = np.mgrid[:H, :W].astype("f")
    y -= H / 2
    x -= W / 2
    t = rng.uniform(-0.55, 0.55)
    u = x * np.cos(t) + y * np.sin(t) + rng.uniform(-4, 4)
    v = y * np.cos(t) - x * np.sin(t)
    if k % 6 == 0:
        top = u > 0
    elif k % 6 == 1:
        top = u + 5 * np.sin(0.18 * v) > 0
    elif k % 6 == 2:
        top = ((u + 30) % 19) < 4
    elif k % 6 == 3:
        top = (u**2 + v**2 < 28**2) & (u**2 + v**2 > 18**2)
    elif k % 6 == 4:
        top = (abs(u) < 25) & (abs(v) < 21)
    else:
        top = abs(u + 3 * np.sin(v * 0.31)) < 1.6
    masks = [top]
    if k >= 6:
        masks.append((v < 0.35 * u + 5) | ((u + 64) % 27 < 5))
    return masks + [np.ones_like(top)]


def scenes(seed, noise):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(12):
        valid = geometry(rng, k)
        depth = [1.0, 0.0] if len(valid) == 2 else [1.0, 0.48, 0.0]
        colors = [texture(rng, k * 3 + j) for j in range(len(depth))]
        # Inject smooth and white disparity errors, shared across all methods.
        residual = [
            (0.55 * rng.normal(size=(H, W)) + 0.85 * cv2.resize(rng.normal(size=(9, 12)), (W, H))).astype("f")
            for _ in valid
        ]
        predicted = [np.clip(z + noise * err, -0.2, 1.2) for z, err in zip(depth, residual, strict=True)]
        seen = np.ones_like(valid[0])
        sheets = []
        for j, (mask, z, rgb) in enumerate(zip(valid, predicted, colors, strict=True)):
            observed = seen & mask
            include = mask.copy()
            for i in range(j):
                distance = cv2.distanceTransform(valid[i].astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                include &= distance <= RMAX * np.maximum(predicted[i] - z, 0.0) + 1.5
            sheets.append((z, rgb, mask, observed, include | observed))
            seen &= ~mask
        rows.append((sheets, depth))
    return rows


def tensor(v):
    return torch.as_tensor(v, device="cuda")


def make(row):
    sheets, depths = row
    parts = []
    colors = []
    first = np.zeros_like(sheets[0][1])
    d0 = np.zeros_like(sheets[0][0])
    for d, tex, mask, observed, include in sheets:
        first[observed] = tex[observed]
        d0[observed] = d[observed]
        label = tensor(mask).float()
        color = tensor(tex).permute(2, 0, 1)
        parts.append(
            (
                tensor(d),
                torch.cat([color, torch.ones_like(label)[None]]),
                tensor(include),
                tensor(~observed),
                None,
            )
        )
        colors.append(torch.cat([color * label, label[None]]))
    ims = tensor(first).permute(2, 0, 1)
    base = pack(
        [
            (
                tensor(d0),
                torch.cat([ims, torch.ones_like(ims[:1])]),
                tensor(np.ones_like(d0, dtype=bool)),
                tensor(np.zeros_like(d0, dtype=bool)),
                None,
            )
        ]
    )
    return pack(parts), base, colors, depths, ims, tensor(d0)


def reference(images, depths, points, focus):
    frames = []
    for pts in points.split(32):
        f = pts.new_full((len(pts),), focus)
        value = None
        for rgb, d in reversed(list(zip(images, depths, strict=True))):
            warp = pull_views(rgb, torch.full_like(rgb[0], d), pts, f)
            value = warp[:, :3] if value is None else warp[:, :3] + (1.0 - warp[:, 3:]) * value
        frames.append(value)
    return torch.cat(frames).mean(0).permute(1, 2, 0)


def clip_error(pred, target, edge):
    diff = (display(pred) - display(target)).square().mean(2)
    valid = torch.zeros_like(edge)
    valid[14:-14, 14:-14] = True
    mask = valid & edge
    return [
        float(diff[mask].sum(dtype=torch.float64)),
        int(mask.sum()),
        float(diff[valid & ~mask].sum(dtype=torch.float64)),
        int((valid & ~mask).sum()),
    ]


def aggregate(rows, region):
    offset = 0 if region == "edge" else 2
    data = {}
    for name in rows[0]:
        err, count = np.array([r[name][offset : offset + 2] for r in rows]).sum(0)
        data[name] = float(-10 * np.log10(max(err / count, 1e-12))) if count else None
    return data


def render(cloud, base, pin, z, points, focus, check=False):
    results = {}
    for pts in points.split(8):
        block = ray_block(
            cloud,
            pts,
            focus,
            pin,
            z,
            methods=("low", "opaque", "over", "group", "tent_group", "tent_cover", "fallback"),
            betas=BETAS,
            check=check,
        )
        block["hole_fraction"] = block.pop("fallback").float()
        bare = ray_block(base, pts, focus, pin, z, methods=("low", "group", "fallback", "tent_cover"))
        block["bare_fraction"] = bare.pop("fallback").float()
        for k, v in bare.items():
            block[k + "_bare"] = v
        for k, v in block.items():
            results.setdefault(k, []).append(v)
    return {k: torch.cat(v).mean(0) for k, v in results.items()}


def two_point_check():
    mask = torch.zeros((24, 24), device="cuda", dtype=torch.bool)
    mask[12, 12] = True
    d = mask.float()
    parts = []
    for channel, z in enumerate([1.0, 0.0]):
        tex = torch.zeros((4, 24, 24), device=d.device)
        tex[channel] = tex[3] = 1.0
        parts.append((torch.full_like(d, z), tex, mask, mask & (channel == 1), None))
    cloud = pack(parts)
    result = ray_block(
        cloud,
        d.new_zeros((1, 2)),
        1.0,
        tex[:3],
        d,
        methods=("low", "opaque", "group", "tent_group"),
        betas=(0.0,),
        check=True,
    )
    _, _, meta = projection(cloud, d.new_zeros((1, 2)), 1.0)
    opacity = float(meta["opacities"][0, 0])
    values = {k: float(v[0, 12, 12, 0]) for k, v in result.items()}
    assert abs(values["low"] - 1 / (2 - opacity)) < 1.0e-4 and abs(values["group"] - 1) < 1.0e-5
    print("point", opacity, values, flush=True)
    return dict(effective_density=opacity, near_share=values)


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    test = two_point_check()
    target = pupil(256, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    unit = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    for seed in (PILOT, *SEEDS):
        for noise in [0.0] if seed == PILOT else [0.0, 0.035]:
            path = out / f"{seed}-{noise:.3f}.json"
            if path.exists():
                continue
            rows = []
            for k, row in enumerate(scenes(seed, noise)):
                cloud, base, colors, depths, pin, z = make(row)
                binary = np.zeros((H, W), bool)
                for _, _, mask, visible, _ in row[0][:-1]:
                    kernel = np.ones((9, 9), "uint8")
                    binary |= cv2.morphologyEx(visible.astype("uint8"), cv2.MORPH_GRADIENT, kernel) > 0
                near = tensor(binary)
                cases = []
                fractions = []
                pin_check = {}
                for i, (f, r) in enumerate([(1.0, 0.0), *CASES]):
                    gt = pin.permute(1, 2, 0) if not i else reference(colors, depths, target * r, f)
                    fields = render(cloud, base, pin, z, unit * r if i else unit[:1] * 0, f, check=k == 0)
                    fields["fixed_layers_oracle"] = reference(colors, depths, unit * r, f)
                    fractions.append(
                        [float(fields.pop(a)[near].mean()) for a in ("bare_fraction", "hole_fraction")]
                    )
                    if not i:
                        for name in ("group", "tent_cover", "tent_group"):
                            diff = abs(fields[name] - gt)
                            pin_check[name] = [float(diff.max()), float(diff.square().mean())]
                            assert pin_check[name][0] < 1.0e-5
                    cases.append({key: clip_error(value, gt, near) for key, value in fields.items()})
                    if k in (1, 8) and i == 2 and seed == SEEDS[0]:
                        panel = torch.cat(
                            [
                                gt,
                                *[
                                    fields[name]
                                    for name in (
                                        "low",
                                        "z0",
                                        "z4",
                                        "opaque",
                                        "group",
                                        "tent_group",
                                        "tent_cover",
                                    )
                                ],
                            ],
                            1,
                        )
                        image = (display(panel) * 255 + 0.5).byte().cpu().numpy()
                        if not cv2.imwrite(str(out / f"panel-{k}-{noise}.png"), image[:, :, ::-1]):
                            raise OSError("Image write error")
                rows.append(
                    dict(
                        geometry=k,
                        added=int(cloud.extra.sum()),
                        pin=cases[0],
                        cases=cases[1:],
                        holes=fractions[1:],
                        pin_raw=pin_check,
                    )
                )
            dump(path, rows)
            print(path.name, aggregate([v for s in rows for v in s["cases"]], "edge"), flush=True)
            if args.smoke:
                return
    pilot = read(out / f"{PILOT}-0.000.json")
    e = aggregate([q for row in pilot for q in row["cases"]], "edge")
    selected = max([f"z{b:g}" for b in BETAS], key=e.get)
    summary = {"point": test, "beta_from_pilot": selected, "conditions": {}}
    for noise in [0.0, 0.035]:
        rows = [v for seed in SEEDS for v in read(out / f"{seed}-{noise:.3f}.json")]
        combined = [q for row in rows for q in row["cases"]]
        pin = [{key: [v[0] + v[2], v[1] + v[3], 0, 0] for key, v in row["pin"].items()} for row in rows]
        summary["conditions"][str(noise)] = dict(
            edge=aggregate(combined, "edge"),
            interior=aggregate(combined, "interior"),
            pin=aggregate(pin, "edge"),
            added_over_visible=np.mean([r["added"] / (H * W) for r in rows]),
            holes_bare_and_added=np.mean([r["holes"] for r in rows], axis=(0, 1)).tolist(),
            pin_max={k: max(r["pin_raw"][k][0] for r in rows) for k in rows[0]["pin_raw"]},
        )
    dump(out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
