"""Real scenes with a real large aperture, from light fields photographed on a camera grid.

A slow walk over the grid is the video. The mean of the photographs inside a disc around
each place of the walk, moved so that the subject or the scenery stays put, is what a
large lens shows there. Photographs of the video never enter that mean. Our picture uses
the very same places on the lens, so both have the same sampling pattern.

prepare  track the subject and predict depth with the official code
run      render the clip as it is and with depth corrected from the neighbouring frames.
         Finished frames are kept. Run --frames 12 first when several processes share a clip,
         it measures the lens. --carry afterwards fills the frames that had too few close neighbours
report   merge the frames

The measured disparities set only the focus and one lens strength per scene.
Archive: lightfield.stanford.edu, unpacked as <data>/<scene>/**/out_RR_CC_y_x.png
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

import src.ff_query_inference as inference
from src.aperture_renderer import srgb_to_linear
from src.ff_alpha import distance as signed_distance
from src.ff_background_store import agreement, pixels
from src.ff_joint_motion import correct_frame
from src.ff_optical_gs import display
from src.ff_parallax import carry, rectify
from src.ff_query_flow import raw_flow
from src.ff_relief_shape import render
from src.ff_video_io import dump, read_clip
from src.ff_video_models import load_raft
from src.ff_video_priors import lens_profile

from .assets import DEFAULT

STEPS = [(0, 1), (-1, 1), (-2, 1), (-2, 0), (-3, 0), (-3, 1), (-3, 2), (-2, 3), (-1, 4), (0, 4), (0, 5), (1, 6)]
WALK = [(8 - r, 8 - c) for r, c in STEPS[::-1]] + [(8, 8)] + [(8 + r, 8 + c) for r, c in STEPS]  # a hand held turn about the middle
MIDDLE = 12
PROBES = [(8, 5), (8, 11), (5, 8), (11, 8), (6, 6), (10, 10), (6, 10), (10, 6)]
FOCUS = {"near": 1.0, "far": 0.0}


def photographs(root):
    """Grid place -> file and camera position."""
    found = {}
    for f in sorted(root.rglob("out_*.png")):
        m = re.match(r"out_(\d+)_(\d+)_(-?[\d.]+)_(-?[\d.]+)_?\.png", f.name)
        found[int(m[1]), int(m[2])] = f, np.array([float(m[3]), float(m[4])])
    return found


def crop(file, box):
    x, y, w = box
    im, h = cv2.imread(str(file)), round(w * 9 / 16)
    if im is None or y + h > im.shape[0] or x + w > im.shape[1]:
        raise ValueError(f"The crop leaves the photograph: {file}")
    return cv2.resize(im[y : y + h, x : x + w], (1280, 720), interpolation=cv2.INTER_AREA if w > 1280 else cv2.INTER_CUBIC)


def cuda(picture):
    return torch.as_tensor(picture.copy(), device="cuda").permute(2, 0, 1).float() / 255


def shifted(picture, move):
    return rectify(picture, np.array([[1, 0, move[0]], [0, 1, move[1]], [0, 0, 1.0]]))[0]


def prepare(args, name, case):
    from . import infer

    out = args.out / name
    (out / "input").mkdir(parents=True, exist_ok=True)
    grid = photographs(args.data / case["scene"])
    for i, place in enumerate(WALK):
        cv2.imwrite(str(out / f"input/{i:05}.png"), crop(grid[place][0], case["box"]))
    rgb, _, _, roi = read_clip(out / "input", len(WALK))
    options = SimpleNamespace(prepared=None, prior="vda", dest=out, vda_repo=None, third_party=args.third_party, vda_python=args.vda_python, vda_checkpoint=None, point=(0.5, 0.5), subject="linked", dinov2_repo=None, dinov2_checkpoint=None, sam2_root=None, sam2_checkpoint=None, open_gaps=True, fallback_vda=False, sweep=None, hold="near", align_windows=False)
    x, y, w = case["box"]
    clicks = [[round((a - x) / w * 1280), round((b - y) / w * 1280)] for a, b in case["clicks"]]
    import src.ff_video_subjects as subjects

    subjects.select_point = lambda *a, **k: clicks if len(clicks) > 1 else clicks[0]
    controls = infer.controls(options, rgb, roi)
    print(name, "subject %.1f %%" % (100 * controls.masks[MIDDLE].mean()), flush=True)


class Clip:
    def __init__(self, args, name, case):
        self.dir, self.span = args.out / name, case["span"]
        with np.load(self.dir / "controls.npz") as z:
            self.q, self.masks = z["q"], z["masks"]
        self.grid = photographs(args.data / case["scene"])
        with ThreadPoolExecutor(8) as pool:
            load = lambda place: inference.resize(crop(self.grid[place][0], case["box"])[:, :, ::-1])
            self.photo = dict(zip(self.grid, pool.map(load, self.grid)))
        self.rgb = np.stack([self.photo[p] for p in WALK])
        self.raft, self.uv = load_raft(), pixels(576, 1024, "cuda")

    def at(self, place, frame):
        return self.grid[place][1] - self.grid[WALK[frame]][1]

    def flow(self, a, b):
        f, g = raw_flow(*self.raft, a, b[None], pairs=1)[0].double()
        return f, agreement(cuda(a), cuda(b), f, g, self.uv)

    def scenes(self):
        profile, near, _ = lens_profile(self.q, self.masks)
        scenes = inference.motion_scenes(self.rgb, self.q, self.masks, profile, near, motion_weights=DEFAULT / "motion.pt", plate_weights=DEFAULT / "plate.pt", near_weights=None, raft_checkpoint=None, reuse=True, refine=True)
        while True:
            with torch.no_grad():  # the caller may need gradients for its own fit
                j, s = next(scenes, (None, None))
            if s is None:
                return
            mask = cv2.resize(self.masks[j].astype("u1"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
            yield j, replace(s, **{k: getattr(s, k).detach().clone().float() for k in ("fg", "bg", "alpha", "d", "gs")}), torch.as_tensor(signed_distance(mask), device="cuda").float()

    def measure(self, scene, distance):
        """Picture motion per camera step of the subject and of the plane d=0, from flow over the grid."""
        d = torch.where(scene.alpha > 0.5, scene.d[:, :1], scene.d[:, 1:])[0, 0].double()
        flows = [self.flow(self.rgb[MIDDLE], self.photo[p]) for p in PROBES]
        steps = np.array([self.at(p, MIDDLE) for p in PROBES])
        motion = lambda area: np.linalg.lstsq(steps, np.array([f[area & (w > 0.3)].median(0).values.cpu().numpy() for f, w in flows]), rcond=None)[0].T
        sure = (sum(w for _, w in flows) > 2) & (distance.abs() > 4)
        side = 1.0 if (d[sure] > 1).double().mean() > 0.5 else -1.0
        far = sure & ((d - 1) * side >= torch.quantile(((d - 1) * side)[sure].float()[::7], 0.75))
        subject = motion(distance > 4)
        unit, top, bottom = (subject - motion(far)) * -side, 0, 0
        for (f, w), a in zip(flows, steps):
            v = torch.as_tensor(unit @ a, device="cuda")
            top, bottom = top + w * ((f - torch.as_tensor(subject @ a, device="cuda")) @ v), bottom + w * (v @ v)
        real, x = (top / bottom.clamp_min(1e-9))[sure], (d - 1)[sure]
        k = (x @ real) / (x @ x)
        for _ in range(30):  # one strength for the whole picture, large depth errors do not count
            e = real - k * x
            w = 1 / (1 + (e / (1.5 * e.abs().median() + 1e-6)) ** 2)
            k = (w * x * real).sum() / (w * x * x).sum()
        return dict(subject=subject.tolist(), scenery=(subject - float(k) * unit).tolist(), strength=float(k), depth_match=float(np.corrcoef(x.cpu(), real.cpu())[0, 1]))

    def lens(self, motion, frame):
        """Real pictures focused on the subject and on the plane d=0, and the same lens for our scenes."""
        move = {"near": np.array(motion["subject"]), "far": np.array(motion["scenery"])}
        inside = {p: (move["near"] - move["far"]) @ self.at(p, frame) for p in self.grid if p not in WALK}
        inside = {p: v for p, v in inside.items() if np.linalg.norm(v) <= self.span + 1e-6}
        if not inside:
            raise ValueError(f"No photograph inside the lens at frame {frame}. Use a larger span")
        truth = {n: display(torch.stack([shifted(srgb_to_linear(cuda(self.photo[p])), m @ self.at(p, frame)) for p in inside]).mean(0)) for n, m in move.items()}
        rays = torch.as_tensor(-np.array(list(inside.values())) / self.span, device="cuda", dtype=torch.float32)

        def shoot(scene, n):
            command = torch.tensor([[FOCUS[n], self.span]], device="cuda")
            return display(sum(render(scene, command, r, fill=True)[0] * len(r) for r in rays.split(32)) / len(rays)).clamp(0, 1)

        return truth, shoot


def tally(picture, truth, distance):
    e = (picture - truth).square().mean(0)
    zones = dict(full=torch.ones_like(distance), edge=(distance.abs() <= 12).float(), inside=(distance > 0).float())
    return {k: [float(w.sum()), float((e * w).sum())] for k, w in zones.items()}


def run(args, name, case):
    clip = Clip(args, name, case)
    out = clip.dir / "frames"
    out.mkdir(exist_ok=True)
    ready = sorted(int(f.stem[7:]) for f in out.glob("change-*.npz"))
    done = ready if args.carry else [int(f.stem) for f in out.glob("[0-9][0-9].json")]
    todo = [j for j in list(args.frames or range(len(WALK)))[args.start :: args.step] if j not in done]
    if not todo:
        return
    if args.carry and not ready:
        raise ValueError("No corrected frame to carry from")
    motion_file = out / "motion.json"
    motion = json.loads(motion_file.read_text()) if motion_file.exists() else None
    if motion is None:
        with torch.no_grad():
            motion = next(clip.measure(s, d) for j, s, d in clip.scenes() if j == MIDDLE)
        motion_file.write_text(json.dumps(motion))
    for j, scene, distance in clip.scenes():
        if j not in todo:
            continue
        arms, row = {"now": scene}, dict(frame=j)
        with torch.no_grad():
            truth, shoot = clip.lens(motion, j)
            if args.carry:
                source = min(ready, key=lambda i: abs(i - j))
                with np.load(out / f"change-{source:02}.npz") as z:
                    change = torch.as_tensor(z["change"], device="cuda").float()
                arms["corrected"] = carry(scene, change, clip.flow(clip.rgb[j], clip.rgb[source])[0].float())
                row |= json.loads((out / f"{j:02}.json").read_text()) | dict(carried=source)
            else:
                pairs = {i: clip.flow(clip.rgb[j], clip.rgb[i]) for i in range(len(WALK)) if i != j}
        if not args.carry:
            pictures = {i: cuda(v) for i, v in enumerate(clip.rgb)}
            fixed, report = correct_frame(scene, distance, j, pictures, {i: v[0] for i, v in pairs.items()}, {i: v[1] for i, v in pairs.items()}, clip.span)
            change = report.pop("change", None)
            if change is not None:
                arms["corrected"] = fixed
                np.savez_compressed(out / f"change-{j:02}.npz", change=change.half().cpu().numpy())
            step = np.array(motion["scenery"]) - np.array(motion["subject"])
            real = [step @ clip.at(WALK[i], j) for i in report["frames"]]
            row |= report | dict(parallax_over_real=float(np.median([np.dot(p, t) / (t @ t) for p, t in zip(report.pop("positions", []), real)])) if real else None)
        pictures = {}
        with torch.no_grad():
            for n in FOCUS:
                pictures[f"{n}-truth"] = truth[n]
                for a, v in arms.items():
                    pictures[f"{n}-{a}"] = shoot(v, n)
                    row[f"{n}-{a}"] = tally(pictures[f"{n}-{a}"], truth[n], distance)
        np.savez_compressed(out / f"{j:02}.npz", input=clip.rgb[j], **{k: (v * 255).round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy() for k, v in pictures.items()})
        (out / f"{j:02}.json").write_text(json.dumps(row))
        print(name, j, {k: row[k] for k in ("doubt", "held_out", "accepted", "parallax_over_real")}, flush=True)


def report(args, cases):
    db = lambda v: -10 * np.log10(v[1] / v[0])
    result = {}
    for name in cases:
        rows = [json.loads(f.read_text()) for f in sorted((args.out / name / "frames").glob("[0-9][0-9].json"))]
        if not rows:
            continue
        doubts = [r["doubt"] if r["doubt"] is not None else np.inf for r in rows]
        scores = {f"{n}_{z}_{a}": float(np.mean([db(r.get(f"{n}-{a}", r[f"{n}-now"])[z]) for r in rows])) for n in FOCUS for z in ("full", "edge", "inside") for a in ("now", "corrected")}
        result[name] = dict(frames=len(rows), doubt=float(np.median(doubts)), accepted_frames=sum(r["accepted"] for r in rows), carried=sum("carried" in r for r in rows), unseen=cases[name]["unseen"], **scores)
        print("%-14s doubt %.2f accepted %2d carried %2d of %2d |" % (name, result[name]["doubt"], result[name]["accepted_frames"], result[name]["carried"], len(rows)), " ".join("%s %.1f>%.1f" % (k[:-4], scores[k], scores[k[:-3] + "corrected"]) for k in scores if k.endswith("_now")))
    if args.summary:
        dump(args.summary, result)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c.add_argument("action", choices=("prepare", "run", "report"))
    c.add_argument("names", nargs="*", help="Default: every case that is not excluded")
    c.add_argument("--cases", type=Path, default=Path("configs/route3-real-aperture.json"))
    c.add_argument("--data", type=Path, default=Path("data/raw/stanford-lightfield-20261225"))
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--third-party", type=Path)
    c.add_argument("--vda-python", type=Path)
    c.add_argument("--frames", type=int, nargs="+")
    c.add_argument("--start", type=int, default=0)
    c.add_argument("--step", type=int, default=1)
    c.add_argument("--carry", action="store_true")
    c.add_argument("--summary", type=Path)
    options = c.parse_args()
    table = json.loads(options.cases.read_text())["cases"]
    chosen = {k: table[k] for k in options.names or [k for k, v in table.items() if "excluded" not in v]}
    if options.action == "report":
        report(options, chosen)
    else:
        for key, value in chosen.items():
            {"prepare": prepare, "run": run}[options.action](options, key, value)
