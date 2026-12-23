"""Intervene on near-sheet inverse distance only. Preserve visibility, query and optics.

Three readouts of existing geometry are compared. Use only the chosen
camera's original signed input and foreground evidence. No direct edit
to a rendered image or to the assigned role of a pixel.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_disparity import RADIUS as CONTROL
from src.ff_query_flow import bidirectional_pairs
from src.ff_step_inference import StepRenderer
from src.ff_step_layers import integrate
from src.ff_video_io import dump

from .continuity_inputs import parser
from .continuity_render import frozen_step, overlays, posts
from .cover_eval import prepare_tracked
from .davis import rgb_only
from .extra_render import controls
from .motion_variants import PRIORS, frame_path
from .order_replay import save
from .overall_profile import components
from .signed_insert import replayed, source
from .stats import read
from .step_real import byte, original

ARMS = ("median", "bounded", "supported")
SHAPE = ("median", "thin", "narrow", "collar", "planar", "aligned", "aligned_thin")
CONTACT = ("axial", "instant", "consensus_z", "consensus")
SWITCH = ("strict", "area_z", "area")


def switch_cases(args, group, k):
    group = "dynamic" if args.dynamic else group
    if args.brief:
        from src.ff_switch_surface import flanked

        choices = read(args.out / f"area-choices/{group}/{k}.json")
        for value in choices.values():
            value["choices"] = flanked(value["tracks"], 25)
            value["hits"] = sum(bool(q) for q in value["choices"])
        return [choices]
    return [read(args.out / f"{m}-choices/{group}/{k}.json") for m in ("track", "area")]


def switch_test(scene, unit, plan, p, j):
    from src.ff_switch_surface import apply

    if len(plan) == 1:
        short = plan[0][p]["choices"][j]
        return {"brief": apply(scene, short, unit)}, [short], {}
    strict, area = [m[p]["choices"][j] for m in plan]
    lhs = apply(scene, strict, unit)
    rhs = lhs if area == strict else apply(scene, area, unit)
    return dict(strict=lhs, area_z=apply(scene, area, unit, thin=False), area=rhs), [strict, area], {}


def contact_test(scene, c, j, raw, ids, flow):
    from src.ff_contact_distance import adjust, evidence

    color, z = scene.blocker
    alpha = color[3].cpu().numpy()
    labels, stats = evidence(raw, c.guide, c.masks, c.anchors, j, ids, flow, alpha)
    units = 0.8 * CONTROL / c.radius

    def pair(**kw):
        return adjust(scene, labels, stats, units, **kw)

    result = dict(
        axial=pair(width_only=True),
        instant=pair(use_neighbors=False),
        consensus_z=pair(limit=False),
        consensus=pair(),
    )
    return result, list(stats.values()), {}


def limits(alpha, signed, lead, subject):
    """One component per connected area in the predicted near sheet.

    Test the raw camera median, cap the lead at the guide's 90th percentile
    plus half a sensor pixel, and require a coherent, distinguishable surface
    before applying a cap. A disconnected or uncertain region stays untouched.
    """
    if any(z.shape != alpha.shape for z in (signed, lead, subject)) or alpha.ndim != 2:
        raise ValueError("Use the near coverage grid")
    if not all(np.isfinite(z).all() for z in (signed, lead, alpha)):
        raise ValueError("Nonfinite geometry")
    count, labels, sizes, _ = cv2.connectedComponentsWithStats((alpha > 0).astype("uint8"))
    target = {k: lead.copy() for k in ARMS}
    details = []
    for idx in range(1, count):
        x, y, w, h, n = map(int, sizes[idx])
        if n < 12:
            continue
        win = np.s_[max(y - 12, 0) : y + h + 12, max(x - 12, 0) : x + w + 12]
        component = labels[win] == idx
        core = component & (alpha[win] >= 0.9)
        if core.sum() < 12:
            continue
        lo, mid, hi = np.quantile(signed[win][core], [0.1, 0.5, 0.9])
        span = cv2.dilate(core.astype("uint8"), np.ones((25, 25), "uint8")) > 0
        context = span & (alpha[win] == 0) & ~subject[win]
        outside = float(np.median(signed[win][context])) if context.sum() >= 12 else None
        old = float(np.median(lead[win][core]))
        value = max(float(mid), 0.0)
        cap = max(float(hi) + 0.5, 0.0)
        trust = bool(
            mid >= 0 and lo >= -0.5 and hi - lo <= 3.0 and outside is not None and mid - outside >= 1.0
        )
        target["median"][win][component] = value
        target["bounded"][win][component] = np.minimum(cap, lead[win][component])
        if trust:
            target["supported"][win][component] = target["bounded"][win][component]
        details.append(
            dict(
                box=[x, y, w, h],
                pixels=int(core.sum()),
                learned=old,
                guide=[float(lo), float(mid), float(hi)],
                outside=outside,
                cap=cap,
                supported=trust,
            )
        )
    return target, details


def edits(scene, c, j):
    color, z = scene.blocker
    alpha = color[3].detach().cpu().numpy()
    original = (z.reshape_as(color[3]) - 1) * c.radius
    raw = original.detach().cpu().numpy()
    signed = (c.guide[j] - float(c.anchors[j])) * (0.8 * CONTROL)
    updates, details = limits(alpha, signed, raw, c.masks[j])
    states = {}
    for k, d in updates.items():
        active = d != raw
        if not active.any():
            states[k] = scene
            continue
        value = 1 + torch.as_tensor(d, device=z.device, dtype=z.dtype) / c.radius
        projected = torch.where(torch.as_tensor(active, device=z.device), value, z.reshape_as(original))
        states[k] = replace(scene, blocker=(color, projected.reshape_as(z)))
    return (
        states,
        details,
        dict(
            opacity=np.rint(alpha * 255).astype("uint8"),
            learned=np.rint(raw * 256).astype("i2"),
            guide=np.rint(signed * 256).astype("i2"),
        ),
    )


def active(args, k, p):
    if args.extension:
        data = read(args.extension / f"render/{p}/{k}/record.json")
        if data["post"]["base"]:
            raise ValueError("Recheck post overlays")
        return data["motion"]
    if args.dynamic:
        return read(args.dev / f"replay/{k}/{p}.json")["active"]["base"]
    return read(args.line_cache / f"observations/{args.series}/{k}/ready.json")["activity"][p]["events"][1]


def shape_test(scene, c, j):
    """Hold the surface centers and the central color fixed across width tests."""
    alternatives, stats, payload = edits(scene, c, j)
    reference = alternatives["median"]
    axes = scene.blocker_axes
    color, z = reference.blocker
    local = axes.clone()
    local[-1] = -1.0

    def thin(s):
        return replace(s, blocker_axes=local)

    # Transparent samples remain transparent. Move only their centers so
    # that they have the same depth as the closest nontransparent sample.
    blank = (color[3] == 0).cpu().numpy().astype("uint8")
    if blank.all():
        raise ValueError("No exposed moving surface")
    dist, ids = cv2.distanceTransformWithLabels(blank, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(ids.max() + 1, dtype="f")
    lut[ids[blank == 0]] = z.cpu().numpy()[blank == 0]
    guide = torch.as_tensor(lut[ids], device=z.device)
    extended = torch.where(torch.as_tensor(dist <= 24, device=z.device), guide, z)
    collar = replace(reference, blocker=(color, extended))
    aligned = replace(reference, blocker=(color, torch.ones_like(z)))
    payload["thickness"] = (axes[-1] * 127).round().to(torch.int8).cpu().numpy()
    return (
        dict(
            median=reference,
            thin=thin(scene),
            narrow=thin(reference),
            collar=collar,
            planar=thin(collar),
            aligned=aligned,
            aligned_thin=thin(aligned),
        ),
        stats,
        payload,
    )


def inputs(args, k):
    if not args.extension:
        return source(args, k)
    home = args.extension / "source"
    decoded = rgb_only(k, source=home)
    cameras = {}
    for p in PRIORS:
        signals, _ = controls(args.extension, k, p)
        raw, cameras[p], *_ = prepare_tracked(home, k, *signals, decoded=decoded)
    return raw, cameras


def reference(args, k, p, j):
    if not args.extension:
        return replayed(args, k, p, j)
    with np.load(args.extension / f"render/{p}/{k}/{j:05}.npz") as x:
        return {"native": x["base"]}


def render(scene, c, j, unit, step, layout, keys):
    cache = {}
    images = {}
    for key in keys:
        t = 0.0 if key == "hold" else float(c.amount[j])
        if t not in cache:
            im = byte(integrate(scene, c.radius, t, unit))
            cache[t] = overlays(im, c.radius, t, unit, step, layout)
        images[key] = cache[t]
    return images


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    arms = SWITCH if args.switch else CONTACT if args.contact else SHAPE if args.shape else ARMS
    if args.brief:
        arms = ("brief",)
        args.switch = True
    torch.set_num_threads(2)
    t0 = time.monotonic()
    (models, head, raft, _, unit), _ = components(args)
    group = "extra" if args.extension else args.series
    root = args.out / ("native/" + args.name if args.dynamic else args.name + "/" + group)
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(2) as io:
        for k in args.clips:
            status = root / k / ("done.json" if args.dynamic else "ready.json")
            if status.exists():
                assert read(status)["arms"] == list(arms)
                continue
            count = {p: active(args, k, p) for p in PRIORS}
            plan = switch_cases(args, group, k) if args.switch else None
            used = [p for p in PRIORS if count[p] and (plan is None or any(x[p]["hits"] for x in plan))]
            results = {p: [] for p in PRIORS}
            changed = {p: dict.fromkeys(arms, 0) for p in PRIORS}
            checks = 0
            pending = []
            pin_max = ref_max = 0
            if used:
                raw, cams = inputs(args, k)
                steps = {
                    p: StepRenderer(args.steps, unit, 0.8 * CONTROL, c.radius, 1.5 * c.radius)
                    for p, c in cams.items()
                    if p in used
                }
                for j, ids, flow in bidirectional_pairs(raw, *raft):
                    for p, step in steps.items():
                        c = cams[p]
                        before = original(raw, c, j, flow, models, head, pool)
                        frozen_step(step, j, raw, c, before, flow)
                        if before.blocker_axes is None:
                            continue
                        base = reference(args, k, p, j)
                        post = None if args.extension else posts(args, k, p, c, raw, j)
                        if args.switch:
                            alt, stats, payload = switch_test(before, c.radius, plan, p, j)
                        elif args.contact:
                            alt, stats, payload = contact_test(before, c, j, raw, ids, flow)
                        else:
                            alt, stats, payload = (shape_test if args.shape else edits)(before, c, j)
                        old = render(before, c, j, unit, step, post, base)
                        for t in base:
                            err = cv2.absdiff(old[t], base[t])
                            if err.max() > 1 or err.mean() > 0.001:
                                raise ValueError(
                                    (k, p, j, t, "counterfactual baseline mismatch", err.max(), err.mean())
                                )
                            ref_max = max(ref_max, int(err.max()))
                        reused = {id(before): base}
                        for a, scene in alt.items():
                            if id(scene) not in reused:
                                center = byte(integrate(scene, 0.0, 0.0, unit[:1]))
                                e = cv2.absdiff(center, raw[j])
                                if e.max() > 1 or e.mean() > 0.001:
                                    raise ValueError((k, p, j, a, "center", e.max(), e.mean()))
                                checks += 1
                                pin_max = max(pin_max, int(e.max()))
                                reused[id(scene)] = render(scene, c, j, unit, step, post, base)
                            values = reused[id(scene)]
                            for t in base:
                                payload[a + "_" + t if args.dynamic else a] = values[t] - base[t]
                            changed[p][a] += int(any(not np.array_equal(values[t], base[t]) for t in base))
                        results[p].append(dict(j=j + 1, components=stats))
                        pending.append(io.submit(save, frame_path(root, k, p, j), payload))
                        if len(pending) >= 4:
                            pending.pop(0).result()
                for task in pending:
                    task.result()
            if any(len(results[p]) != count[p] for p in used):
                raise RuntimeError(("Trigger mismatch", k, count, [len(results[p]) for p in PRIORS]))
            dump(
                status,
                dict(
                    clip=k,
                    frames=25,
                    arms=arms,
                    priors=PRIORS,
                    changes=changed,
                    checks=checks,
                    pin_max=pin_max,
                    reference_max=ref_max,
                    motion=count,
                    info=results,
                    pupil=32,
                ),
            )
            print(group, k, count, changed, round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    cli = parser()
    for k in ("dev", "poles", "line-cache", "extension"):
        cli.add_argument("--" + k, type=Path)
    cli.add_argument("--dynamic", action="store_true")
    cli.add_argument("--name", default="distance")
    cli.add_argument("--shape", action="store_true")
    cli.add_argument("--contact", action="store_true")
    cli.add_argument("--switch", action="store_true")
    cli.add_argument("--brief", action="store_true", help="Only additional one- or two-frame events")
    args = cli.parse_args()
    if args.extension and args.series != "real":
        cli.error("Use a real sequence for the 40 additional clips")
    run(args)
