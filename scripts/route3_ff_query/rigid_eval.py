"""Does the motion of a rigid subject tell its relief? Clips of rigid_scenes with truth, and real clips without.

prepare  predict the depth prior, the current scenes and the distance of the scenery, once
run      relief from motion for five frames of every clip, against truth and against frames that took no part
real     the second part only, for official runs on real clips: --controls holds <clip>/controls.npz
report   merge the clips

Compared on the frames left out: a plane that moves freely (B), the single-frame relief moved
as one piece (C), and the relief found from the other frames (D). Errors are in pixels of blur
at 6.4 px between subject and scenery.
"""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from src.ff_alpha import distance as signed_distance
from src.ff_background_store import agreement, pixels
from src.ff_disparity import RADIUS as STRENGTH
from src.ff_layer_motion import around, plane_motion, residual
from src.ff_optical_gs import Layers
from src.ff_query_flow import raw_flow
from src.ff_query_inference import RADIUS, resize, restore
from src.ff_relief import MODEST, ReliefNet, measured, predict
from src.ff_rigid import adopted, depth, explained, scaled, solve
from src.ff_video_io import dump, read_clip
from src.ff_video_models import dp2_disparity, load_dp2, load_raft
from src.ff_video_priors import lens_profile

from .contour_data import FIELDS
from .update_paste import scenes

LENGTH, KEYS = 25, (4, 8, 12, 16, 20)


def cuda(v):
    return torch.as_tensor(np.ascontiguousarray(v), device="cuda")


def pictures(folder):
    return np.stack([cv2.imread(str(folder / f"input/{j:05}.png"))[:, :, ::-1] for j in range(LENGTH)])


def truths(folder):
    return [dict(np.load(folder / f"truth-{j:02}.npz")) for j in range(LENGTH)]


def ratio_of(inverse, subject):
    """Inverse depth of the scenery over that of the subject."""
    return float(np.median(inverse[~subject]) / inverse[subject].mean())


def prepare(args, name, net):
    out, rgb = args.out / "work" / name, pictures(args.clips / name)
    if (out / "ratio.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    large = np.stack([cv2.resize(v, (1280, 720), interpolation=cv2.INTER_CUBIC) for v in rgb])
    truth = truths(args.clips / name)
    masks = np.stack([t["subject"] for t in truth])
    if not (out / "q.npy").exists():
        torch.cuda.empty_cache()  # the video depth model needs 12 GB of its own
        with TemporaryDirectory(dir=out) as folder:
            np.save(f"{folder}/frames.npy", large)
            subprocess.run([str(args.vda_python), "-m", "route3_ff_query.sizes", "vda", "--video", folder, "--vda-repo", str(args.third_party / "Video-Depth-Anything")], check=True)
            np.save(out / "q.npy", np.load(f"{folder}/depth.npy"))
    q = np.stack([resize(v) for v in np.load(out / "q.npy")]).astype("f") / 255
    if any(not (out / f"now-{j:02}.pt").exists() for j in KEYS):
        for j, s in scenes(rgb, q, masks):
            if j in KEYS:
                torch.save({k: getattr(s, k).half().cpu() for k in FIELDS}, out / f"now-{j:02}.pt")
    inverse = [resize(v) for v in dp2_disparity(*net[:2], large)]
    dump(out / "ratio.json", dict(found=[ratio_of(v, m) for v, m in zip(inverse, masks)], true=[ratio_of(t["disparity"], t["subject"]) for t in truth]))
    print("prepared", name, flush=True)


def look(rgb, raft, j):
    """Flow and trust from frame j to the frames around it."""
    names, uv = around(j, len(rgb)), pixels(*rgb.shape[1:3], "cuda")
    show = lambda i: cuda(rgb[i]).permute(2, 0, 1).float() / 255
    flows, trust = {}, {}
    for i, (f, b) in zip(names, raw_flow(*raft, rgb[j], rgb[names]).double()):
        flows[i], trust[i] = f, agreement(show(j), show(i), f, b, uv)
    return names, uv, flows, trust


def attempt(rgb, raft, j, single, distance):
    """Relief from three quarters of the frames, and what all candidates leave unexplained on the rest."""
    names, uv, flows, trust = look(rgb, raft, j)
    test = set(names[2::8] + names[3::8])  # both directions, near and far
    part = lambda d, left: {i: v for i, v in d.items() if (i in test) == left}
    rigid = solve(single, part(flows, False), part(trust, False), distance, j)
    if rigid is None or abs(rigid.gain) < 1e-3:
        return None
    found = depth(rigid, part(flows, False), part(trust, False), (single - rigid.low) / rigid.gain, distance)
    inside, plane = (distance > 3).float(), {}
    for i in test:
        m = plane_motion(uv, flows[i], (trust[i] * inside).float())
        if m is not None:
            w = trust[i] * inside
            plane[i] = float((w * residual(uv, flows[i], m)[0].norm(dim=0).clamp(max=10)).sum() / w.sum())
    rest = lambda d, shared=None: explained(d, part(flows, True), part(trust, True), distance, j, shared)
    single_left, single_same, motion_left = rest(single), rest(single, rigid.shared), rest(found[0], rigid.shared)
    both = [i for i in plane if i in single_left and i in single_same and i in motion_left]
    if not both:
        return None
    mean = lambda d: float(np.mean([d[i] for i in both]))
    row = dict(frame=j, plane=mean(plane), single=min(mean(single_left), mean(single_same)), motion=mean(motion_left), doubt=float(rigid.doubt.median()), match=rigid.match)
    return rigid, found, row | dict(adopted=adopted(**{k: row[k] for k in ("plane", "single", "motion", "doubt", "match")}))


def cues(profile, near, masks, j):
    distance = cuda(signed_distance(masks[j]).clip(-120, 120)).float()
    signed = 0.8 * STRENGTH * (cuda(resize(profile[j].astype("f") / 255.0))[None, None].float() - float(near[j]))
    return distance, signed, measured(signed, distance[None, None], RADIUS)[2][0, 0]


def run(args, name, net, raft):
    path = args.out / args.tag / f"{name}.json"
    if path.exists():
        return
    work, rgb, truth = args.out / "work" / name, pictures(args.clips / name), truths(args.clips / name)
    masks, q = np.stack([t["subject"] for t in truth]), np.stack([resize(v) for v in np.load(work / "q.npy")])
    profile, near, _ = lens_profile(np.rint(q).astype("u1"), masks)
    far, ratio = json.loads((args.clips / name / "camera.json").read_text())["far"], json.loads((work / "ratio.json").read_text())
    rows, maps = [], {}
    for j in KEYS:
        s = torch.load(work / f"now-{j:02}.pt", map_location="cuda", weights_only=True)
        scene = Layers(*[s[k].float() for k in FIELDS])
        distance, signed, raw = cues(profile, near, masks, j)
        height = predict(net, scene, cuda(rgb[j]).permute(2, 0, 1)[None].float() / 255, signed, distance[None, None], RADIUS, RADIUS)[0][0, 0]
        d, zone = cuda(truth[j]["disparity"]), distance > 2
        centre = float(d[distance > 0].mean())
        true = (d - centre) / (centre - far)
        arms, row = dict(flat=0 * raw, now=MODEST * height, single=height, prior=raw), dict(frame=j)
        got = attempt(rgb, raft, j, 1 + raw, distance)
        if got:
            rigid, found, more = got
            row |= more | dict(ratio=ratio["found"][j], ratio_true=ratio["true"][j])
            arms["motion"] = scaled(rigid, found[0], zone, ratio["found"][j]) - 1
            arms["motion_prior_scale"] = rigid.gain * (found[0] - found[0][zone].mean())
            y, x = true[zone] - true[zone].mean(), found[0][zone] - found[0][zone].mean()
            arms["motion_best_scale"] = (x @ y) / (x @ x) * (found[0] - found[0][zone].mean())
        arms["final"] = arms["motion"] if row.get("adopted") else arms["now"]
        for n, v in arms.items():
            a, b = v[zone] - v[zone].mean(), true[zone] - true[zone].mean()
            row[f"error_{n}"] = RADIUS * float((a - b).square().mean().sqrt())
            row[f"alike_{n}"] = float(torch.corrcoef(torch.stack([a, b]))[0, 1]) if a.std() > 1e-6 else 0.0
        rows.append(row)
        if j == 12:
            maps = {n: v.half().cpu().numpy() for n, v in arms.items()} | dict(true=true.half().cpu().numpy())
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), **maps)
    dump(path, rows)
    print(line(name, rows), flush=True)


def real(args, name, raft):
    path = args.out / args.tag / f"{name}.json"
    if path.exists():
        return
    with np.load(next(p for p in args.controls if (p / args.within.format(name) / "controls.npz").exists()) / args.within.format(name) / "controls.npz") as z:
        q = np.stack([resize(v) for v in z["q"]])
        masks = np.stack([cv2.resize(v.astype("u1"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) for v in z["masks"]]) > 0
    rgb = np.stack([resize(v) for v in read_clip(args.videos / name, len(q))[0]])
    profile, near, _ = lens_profile(np.rint(q).astype("u1"), masks)
    rows, maps = [], {}
    for j in np.linspace(0, len(rgb) - 1, 7).round().astype(int)[1:-1].tolist():
        distance, _, raw = cues(profile, near, masks, j)
        got = attempt(rgb, raft, j, 1 + raw, distance)
        if got:
            rows.append(got[2])
            maps |= {f"motion-{j:02}": got[1][0].half().cpu().numpy(), f"single-{j:02}": raw.half().cpu().numpy(), f"distance-{j:02}": distance.half().cpu().numpy()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), **maps)
    dump(path, rows)
    print(line(name, rows), flush=True)


def line(name, rows):
    mean = lambda k: float(np.mean([r[k] for r in rows if k in r])) if any(k in r for r in rows) else float("nan")
    keys = [k for k in ("error_flat", "error_now", "error_prior", "error_motion", "error_final", "plane", "single", "motion", "doubt", "match") if any(k in r for r in rows)]
    return "%-44s adopted %d/%d " % (name, sum(r.get("adopted", False) for r in rows), len(rows)) + " ".join("%s %.2f" % (k.replace("error_", "e:"), mean(k)) for k in keys)


def report(args):
    groups = {}
    for f in sorted((args.out / args.tag).glob("*.json")):
        rows = json.loads(f.read_text())
        for r in rows:  # by the present rule
            if "motion" in r:
                r["adopted"] = adopted(**{k: r[k] for k in ("plane", "single", "motion", "doubt", "match")})
                for k in ("error", "alike") if args.clips else ():
                    r[f"{k}_final"] = r[f"{k}_{'motion' if r['adopted'] else 'now'}"]
        print(line(f.stem, rows))
        groups.setdefault(f.stem.rsplit("-", 1)[1] if args.clips else "real", {})[f.stem] = rows
    out = {}
    for kind, clips in groups.items():
        keys = sorted({k for rows in clips.values() for r in rows for k in r if k not in ("frame",)})
        per = {k: [np.mean([float(r[k]) for r in rows if k in r]) for rows in clips.values() if any(k in r for r in rows)] for k in keys}
        out[kind] = dict(clips=len(clips), **{k: dict(mean=round(float(np.mean(v)), 3), worst=round(float(np.max(v)), 3)) for k, v in per.items()})
        print(kind, len(clips), {k: v["mean"] for k, v in out[kind].items() if k != "clips"})
    if args.summary:
        dump(args.summary, dict(groups=out, clips={n: dict(adopted=sum(r.get("adopted", False) for r in rows), frames=len(rows), **{k: round(float(np.mean([r[k] for r in rows if k in r])), 3) for k in ("plane", "single", "motion", "doubt", "match") if any(k in r for r in rows)}) for clips in groups.values() for n, rows in clips.items()}))


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c.add_argument("action", choices=("prepare", "run", "real", "report"))
    c.add_argument("names", nargs="*")
    c.add_argument("--clips", type=Path, help="Output of rigid_scenes")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--tag", default="result")
    c.add_argument("--relief", type=Path, default=Path("models/ours/relief/soft17-20261224/relief.pt"))
    c.add_argument("--third-party", type=Path, default=Path("../third_party"))
    c.add_argument("--vda-python", type=Path)
    c.add_argument("--controls", type=Path, nargs="+")
    c.add_argument("--within", default="{}", help="Folder of a clip below --controls, {} is its name")
    c.add_argument("--videos", type=Path)
    c.add_argument("--summary", type=Path)
    options = c.parse_args()
    torch.set_grad_enabled(False)
    if options.action == "report":
        report(options)
    elif options.action == "prepare":
        model = load_dp2("dpL", dp_root=(options.third_party / "ext-depthpro2").resolve(), dp_weights=None)
        options.third_party = options.third_party.resolve()
        for item in options.names:
            prepare(options, item, model)
    elif options.action == "run":
        model, flow = restore(ReliefNet(), options.relief), load_raft()
        for item in options.names:
            run(options, item, model, flow)
    else:
        flow = load_raft()
        for item in options.names:
            real(options, item, flow)
