"""Diagnose a halo on the untracked foreground rock, without changing the predictor.

For each rear ray, record its normalized splat, its hole decision and the
backward lookup. Pass binary source-side tags through the same prefilter,
projection, and interpolation as RGB. The tags never enter geometry or color.
Use only the frozen scene or a prediction checked against the frozen RGB.
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_edge_repair import SELECTED
from src.ff_gs_scene import LocalGS, Sheet
from src.ff_optical_gs import bounded_sheet, project, pull_views
from src.ff_pupil import prefilter
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import colors
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import prepare_tracked, read_heads
from .edge_control import paired
from .edge_real import SNAP, camera
from .halo_strength import coc_map, common_region, fit, raw_maps
from .motion_replay import Models
from .motion_variants import PRIORS, read_frames, store_arrays
from .stats import read

# Approximate rock/mountain split traced on f013 of the *input* RGB, not the
# disparity or output. The tracked strip is deliberately distant from the goat.
Y_KNOTS = [412, 420, 425, 430, 435, 440, 445, 450, 455, 460, 465, 470, 475, 480,
           485, 490, 495, 500, 505, 510, 515, 520, 525, 530, 540, 550, 560]
X_KNOTS = [151, 173, 177, 181, 182, 184, 187, 189, 192, 193, 195, 197, 199, 200,
           202, 203, 206, 210, 212, 215, 218, 221, 223, 226, 234, 236, 244]
REF_Y, REF_X = 365, 38
HEIGHT, WIDTH = 180, 260
TRACK = np.s_[415:505, 43:224]


def trace_line(raw, template):
    """Locate the rock by RGB alone, then refine its bright-to-dark edge locally."""
    score = cv2.matchTemplate(raw[280:, :340], template, cv2.TM_CCOEFF_NORMED)
    _, corr, _, (x, y) = cv2.minMaxLoc(score)
    if corr < .65:
        raise ValueError("Rock moved out of the inspection window")
    dx, dy = x - 43, y - 135
    yy = np.arange(raw.shape[0])
    expected = np.rint(np.interp(yy-dy, Y_KNOTS, X_KNOTS)).astype(int) + dx
    gray = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY).astype("f")
    field = cv2.GaussianBlur(gray, (3, 3), .65)
    shifts = np.arange(-6, 7)
    cols = expected[:, None] + shifts
    contrast = field[yy[:, None], cols-1] - field[yy[:, None], cols]
    active = (yy >= 420+dy) & (yy < 542+dy)
    # A short continuous path suppresses distraction by texture further away.
    cost = 1.2 * shifts**2 - np.where(active[:, None], contrast.clip(0, 80), 0.)
    jump = 8 * np.abs(shifts[:, None] - shifts[None])
    prev = np.zeros_like(cost, dtype=int)
    for i in range(1, len(cost)):
        m = cost[i-1][:, None] + jump
        prev[i] = m.argmin(0)
        cost[i] += m.min(0)
    seq = [int(cost[-1].argmin())]
    for i in range(len(cost)-1, 0, -1):
        seq.append(prev[i, seq[-1]])
    edge = expected + shifts[seq[::-1]]
    roi = np.s_[REF_Y+dy:REF_Y+dy+HEIGHT, REF_X+dx:REF_X+dx+WIDTH]
    if roi[0].stop > raw.shape[0] or min(roi[0].start, roi[1].start) < 0:
        raise ValueError("Invalid crop")
    return roi, edge, float(corr)


def spatial_masks(shape, edge, roi):
    offset = np.arange(shape[1])[None] - edge[:, None]
    local = offset[roi]
    y = np.arange(local.shape[0])[:, None] + REF_Y
    keep = (y >= 434) & (y < 520)
    masks = {key: keep & (local >= a) & (local < b) for key, a, b in [
        ("near", -12, -3), ("inner", -6, -2), ("edge", -1, 2),
        ("outer", 3, 7), ("outer_shift_minus1", 2, 6), ("outer_shift_plus1", 4, 8),
        ("far", 7, 16), ("away", 17, 24)]}
    masks["probe"] = keep & (local == 3) & (y == 456)
    # The horizontal trace only defines the tilted right edge of the rock.
    # Keep the source tag off the sky above it; the scored rows are lower.
    y0 = np.arange(shape[0])[:, None] - roi[0].start + REF_Y
    source = np.stack([(offset < b) & (y0 >= 420) for b in (-1, 0, 1)], axis=0)
    return source, masks, local, keep


def rgb(v):
    return colors(v.permute(1, 2, 0))


def luma(image):
    return cv2.cvtColor(image.astype("f"), cv2.COLOR_RGB2GRAY)


def stats(arrays, masks):
    return {area: {k: float(a[mask].mean(dtype="d")) for k, a in arrays.items()}
            for area, mask in masks.items()}


def trace(part, radius, unit, points, roi, source, *, kernel_samples=32):
    """Return radiance, signed source provenance, and two diagnostic counterfactuals."""
    d = part.disparity
    device = d.device
    rep = (part.mean, None, None, part.density, part.covariance)
    tags = torch.as_tensor(source, device=device, dtype=d.dtype)
    src = torch.cat([part.texture, tags], 0)
    filtered = prefilter(src.permute(1, 2, 0), radius*(d-1), kernel_samples, 1.35).permute(2, 0, 1)
    # Channel 7 is the unfiltered disparity at the backward lookup endpoint.
    packed = torch.cat((filtered, d[None]), 0)
    fallback, splat, alpha = [], [], []
    for block in points.split(8):
        pos = block * radius
        f = pos.new_ones(len(block))
        values = project(rep, filtered, pos, f, None)
        a = values[:, -1:, roi[0], roi[1]].clone()
        v = values[:, :-1, roi[0], roi[1]] / a.clamp_min(1e-6)
        b = pull_views(packed, d, pos, f)[:, :, roi[0], roi[1]].clone()
        splat.append(v)
        fallback.append(b)
        alpha.append(a)
    a = torch.cat(alpha)
    s = torch.cat(splat)
    b = torch.cat(fallback)
    hit = a > 1e-6
    miss = ~hit
    signal = torch.where(hit, s, b[:, :6])
    base = signal.mean(0)
    # Diagnostic only: drop misses and average available rays at the same
    # output coordinate. This changes the effective pupil and is not a fix.
    count = hit.sum(0)
    mean_hit = torch.where(count > 0, (s*hit).sum(0)/count.clamp_min(1), base)
    # Intervene only when a fallback fetches a much nearer depth. The threshold
    # is expressed at the original nominal strength, not fitted to the output.
    crosses = miss & ((b[:, 6:7] - d[roi][None, None]) * unit > 3.)
    revised = torch.where(crosses, mean_hit[None], signal).mean(0)
    # A second proxy uses the center-ray texture. It can retain unblurred detail.
    center = torch.where(crosses, filtered[:, roi[0], roi[1]][None], signal).mean(0)
    direct_mass = (hit * s[:, 3:6]).mean(0)
    fallback_mass = (miss * b[:, 3:6]).mean(0)
    np.testing.assert_allclose((direct_mass+fallback_mass).cpu(), base[3:].cpu(), atol=2e-6)
    fields = {
        "miss": miss.float().mean(0)[0], "cross": crosses.float().mean(0)[0],
        "no_hit": (count[0] == 0).float(),
        "from_rock": base[4], "hit_rock": direct_mass[1], "miss_rock": fallback_mass[1],
        "miss_rock_eroded": fallback_mass[0], "miss_rock_expanded": fallback_mass[2],
        "miss_only": (base[4] - mean_hit[4]),
    }
    pics = {"normal": rgb(base[:3]), "valid": rgb(mean_hit[:3]),
            "redirect": rgb(revised[:3]), "center": rgb(center[:3])}
    return pics, {k: v.cpu().numpy() for k, v in fields.items()}


def disk(samples):
    return pupil(samples, 1., device="cuda", dtype=torch.float32, scheme="split")


def sample_detail(part, c, roi, edge, adjust, name, frame, target, args, count=32, kernel=32):
    unit = c.radius
    sources, masks, offset, keep = spatial_masks(part.disparity.shape, edge, roi)
    raw_coc = (unit * (1-part.disparity[roi])).cpu().numpy()
    a = float(np.median(raw_coc[masks["near"]]))
    b = float(np.median(raw_coc[masks["far"]]))
    if b <= 0 or b <= a:
        raise ValueError((a, b))
    gain = adjust(b, b-a)
    pics, data = trace(part, unit*gain, unit, disk(count), roi, sources, kernel_samples=kernel)
    if target is not None:
        np.testing.assert_array_equal(pics["normal"], target, err_msg=name)
    measured = {**data, **{k: luma(v) for k, v in pics.items()}}
    selected = stats(measured, masks)
    if frame == SNAP:
        profiles = {str(i): {k: float(v[(offset == i) & keep].mean(dtype="d"))
                             for k, v in measured.items()} for i in range(-12, 25)}
    else:
        profiles = {}
    folder = args.out / f"{frame+1:02}"
    store_arrays(folder / (name+".npz"), {**pics, **{k: data[k] for k in ("miss", "cross", "miss_rock", "hit_rock")},
                                         "signed": raw_coc * gain})
    return dict(gain=gain, near=a*gain, far=b*gain, jump=(b-a)*gain, n=int(masks["outer"].sum()),
                statistics=selected, profiles=profiles, count=count, kernel=kernel)

def run_frame(code, p, j, raw, c, scene, template, args, match):
    folder = args.out / f"{j+1:02}"
    roi, edge, corr = trace_line(raw, template)
    ref = read_frames(args.real / p / code / f"{j:05}.npz")
    np.testing.assert_array_equal(raw, ref["off"])
    np.testing.assert_array_equal(ref["before"][roi], ref["after"][roi])
    np.testing.assert_array_equal(ref["query"][roi], ref["after"][roi])
    official = args.real / "atb" / p / code
    meta = read(official / "complete.json")
    assert meta["focus"][j] == c.anchors[j] and meta["k"] == 16
    atb = cv2.imread(str(official / f"{j:05}.png"))[:, :, ::-1]
    _, masks, offset, keep = spatial_masks(raw.shape[:2], edge, roi)
    examples = dict(raw=raw[roi], atb=atb[roi])
    store_arrays(folder / (p+"-inputs.npz"), dict(**examples, offset=offset, row=keep))
    measured = {k: luma(v) for k, v in examples.items()}
    entry = dict(frame=j+1, corr=corr, left=roi[1].start, top=roi[0].start, statistics=stats(measured, masks),
                 profiles={str(i): {k: float(v[(offset == i) & keep].mean(dtype="d"))
                                    for k, v in measured.items()} for i in range(-12, 25)} if j == SNAP else {})
    scaled = None
    if match:
        # One clip-level ratio from the common background, without looking at the
        # halo metric. Unlike the main comparison, this arm uses the ATB output.
        ratio, measured = match
        r = ratio*c.radius
        scaled = rgb(scene.render(disk(32)*r, 1., radius=r))
        entry["fit"] = fit(luma(raw), {"scaled": luma(scaled)}, measured[j], j)["scaled"]
        arms = [("scaled", lambda b, gap: ratio, 32, 32)]
    else:
        arms = [("one", lambda b, gap: 1., 32, 32), ("local8", lambda b, gap: 8/b, 32, 32),
                ("jump8", lambda b, gap: 8/gap, 32, 32)]
    if not match and p == "vda":
        arms.append(("large", lambda b, gap: 1.5, 32, 32))
    if j == SNAP and not match:
        arms.extend([("half", lambda b, gap: .5, 32, 32),
                     ("local12", lambda b, gap: 12/b, 32, 32),
                     ("jump12", lambda b, gap: 12/gap, 32, 32),
                     ("plain", lambda b, gap: 1., 32, 1),
                     ("dense", lambda b, gap: 1., 256, 256),
                     ("dense32", lambda b, gap: 1., 256, 32)])
        if p == "dpL":
            arms.append(("large", lambda b, gap: 1.5, 32, 32))
    for key, adjust, count, kernel in arms:
        target = ref["after"][roi] if key == "one" else None
        if key == "scaled":
            target = scaled[roi]
        if j == SNAP and key in ("half", "one", "large"):
            ix = ("half", "one", "large").index(key)
            with np.load(args.real / p / code / f"lens/{ix}-00.npz") as lens:
                target = lens["rgb"][roi]
            if key == "one":
                np.testing.assert_array_equal(ref["after"][roi], target)
        entry[key] = sample_detail(scene.rear, c, roi, edge, adjust, p+"-"+key, j, target, args, count, kernel)
    dump(folder / (p+".json"), entry)
    band = entry["scaled" if match else "one"]["statistics"]["outer"]
    print(p, j+1, "miss/rock/bright/valid/atb", [round(band[k], 4) for k in
          ("miss", "miss_rock", "normal", "valid")], round(entry["statistics"]["outer"]["atb"], 3), flush=True)


@torch.inference_mode()
def real(args):
    from types import SimpleNamespace

    p, code = args.prior, "goat"
    tic = time.monotonic()
    meta = read(args.real / p / code / "ready.json")
    inputs = camera(SimpleNamespace(data=args.data, guard=args.guard, out=args.real), code, p)
    raw, c, *_ = prepare_tracked(args.source, code, *inputs)
    assert meta["radius"] == c.radius and meta["focus"] == c.anchors.tolist() and not any(meta["active"])
    template = raw[SNAP][TRACK].copy()
    match = None
    if args.match:
        strength = read(args.match / "summary.json")[code][p]
        ratio = strength["ATB"]["fit_median"][0] / strength["ours"]["fit_median"][0]
        cfg, track, q = raw_maps(args.data, args.real, code)
        regions = []
        for j in range(len(raw)):
            fields = {k: coc_map(v[j], cfg[k]["focus"][j], cfg[k]["radius"]) for k, v in q.items()}
            regions.append(common_region(track[j], fields)[1])
        match = (ratio, regions)
    for i in args.frames:
        path = args.out / f"{i:02}" / f"{p}.json"
        if path.exists():
            saved = read(path)
            if ("scaled" in saved) != bool(match) or saved["frame"] != i:
                raise ValueError("Write each intervention into a separate directory")
            if match and saved["scaled"]["gain"] != ratio:
                raise ValueError("Existing run has a different aperture")
    if SNAP+1 in args.frames and not (args.out / f"{SNAP+1:02}" / f"{p}.json").exists():
        scene = LocalGS.load(args.real / p / code / "scene.npz")
        assert scene.blocker is None and scene.filtered
        assert not scene.front.texture[:, 300:, :350].any()
        run_frame(code, p, SNAP, raw[SNAP], c, scene, template, args, match)
    if set(args.frames) == {SNAP+1}:
        return
    nets = Models()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    raft = load_raft()
    with ThreadPoolExecutor(4) as pool:
        for j, _, flow in bidirectional_pairs(raw, *raft):
            if j == SNAP or j+1 not in args.frames:
                continue
            if (args.out / f"{j+1:02}" / f"{p}.json").exists():
                continue
            scenes = {}

            def record(key, scene, options, bank, sensor):
                if key == SELECTED:
                    assert scene.blocker is None and not options
                    # The moving rock ROI never reaches x=325. Do not test
                    # the unrelated fringe of the animal in the first frames.
                    assert not scene.alpha[:, :, 300:, :350].any()
                    scenes["scene"] = LocalGS.encode(scene, filtered=True)

            out = paired(nets, head, disk(32), raw, c, j, flow, pool, repairs=(SELECTED,), capture=record)
            frozen = read_frames(args.real / p / code / f"{j:05}.npz")
            np.testing.assert_array_equal(out[SELECTED], frozen["after"])
            np.testing.assert_array_equal(out["on"], frozen["before"])
            run_frame(code, p, j, raw[j], c, scenes["scene"], template, args, match)
    print("elapsed", round(time.monotonic()-tic, 1), flush=True)


@torch.inference_mode()
def card(args):
    """Constant opaque edge with known coverage. Focused step should stay exact at all radii."""
    h, w = 112, 224
    unit = 20.
    x = torch.arange(w, device="cuda").expand(h, w)
    left = (x < w//2).float()
    tag = np.repeat(left[None].cpu().numpy(), 3, axis=0)
    params = left.new_zeros(6, h, w)
    params[5] = -1
    roi = np.s_[:, :]
    results = {}
    for gap in (0, 4, 8, 12, 16):
        d = 1 - (1-left)*(gap/unit)
        xyz, _, _, density, cov = bounded_sheet(d, params)
        texture = (.085 + .52 * left).expand(3, h, w).contiguous()
        sheet = Sheet(xyz, cov, density, texture, d)
        for n in (32, 256):
            pics, fields = trace(sheet, unit, unit, disk(n), roi, tag, kernel_samples=n)
            ref = rgb(texture)
            key = f"{gap}-{n}"
            strip = np.s_[27:-27, w//2+3:w//2+7]
            inside = np.s_[27:-27, w//2-7:w//2-3]
            # A uniform RGBA foreground in focus over a complete constant rear has
            # a known solution. Also reproduce that solution with separated GS sheets.
            if n == 32:
                def layer(y, tex):
                    center, _, _, strength, covariance = bounded_sheet(y, params)
                    return Sheet(center, covariance, strength, tex, y)
                near = layer(torch.ones_like(left), torch.cat([texture*left, left[None]]))
                far = layer(torch.full_like(left, 1-gap/unit), torch.full_like(texture, .085))
                separate = LocalGS(near, far, filtered=True)
                answer = rgb(separate.render(disk(n)*unit, 1., radius=unit))
                np.testing.assert_array_equal(answer, ref)
                pics["separate"] = answer
            values = {k: luma(im)-luma(ref) for k, im in pics.items()}
            results[key] = {region: {k: float(v[band].mean()) for k, v in {**fields, **values}.items()}
                            for region, band in [("outer", strip), ("inner", inside)]}
            store_arrays(args.out / "card" / (key+".npz"), dict(ref=ref, **pics, **fields))
    dump(args.out / "card/summary.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", choices=(*PRIORS, "card"))
    for key in ("data", "archive", "source", "guard", "real", "out"):
        parser.add_argument("--"+key, type=Path, required=key=="out")
    parser.add_argument("--frames", type=int, nargs="+", choices=range(1, 26), default=list(range(1, 26)))
    parser.add_argument("--match", type=Path, help="Diagnostic only. Use halo_strength for a separate arm.")
    cfg = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if cfg.prior == "card":
        card(cfg)
    else:
        if not all((cfg.data, cfg.archive, cfg.source, cfg.guard, cfg.real)):
            parser.error("Real replay needs --data, --archive, --source, --guard, --real")
        real(cfg)
