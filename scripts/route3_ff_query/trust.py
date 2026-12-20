"""Post-hoc B test of geometric versus colour supervision of value weights.

Crop features from the same eight slots assembled with the background plane.
No truth is consumed by the readers at inference. Training uses labelled
boundaries from the 265 training scenes; validation is a separate action.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
from route3_ff_optics.data import OUT, dump, split

from src.ff_query_surfaces import ValueConfidence

from .identity import label_checks, sensors, target
from .inputs import DEST
from .stats import read

ROOT = DEST / "trust"
SAMPLES = 2048
SEED = 1220


def prepare(args):
    k, name, training = args
    path = ROOT / ("fit" if training else "dev") / (name + ".npz")
    if path.exists():
        with np.load(path) as z:
            return len(z["sensor"])
    x, packet, positions, _ = sensors(name, plane=True, cache=False)
    index, tests, allowed, *_ = label_checks(name, x, packet, positions, True, audit=False)
    n = len(index[0])
    if training and n > SAMPLES:
        ids = np.random.default_rng(SEED + k).choice(n, size=SAMPLES, replace=False)
    else:
        ids = np.arange(n)
    select = tuple(v[ids] for v in index)
    active = allowed[ids]
    if not np.all(tests["two"][ids] <= active) or not np.all(tests["color"][ids] <= active):
        raise ValueError(name)
    with path.open("xb") as f:
        np.savez(
            f,
            sensor=x[select],
            bank=packet[select],
            valid=active,
            color=tests["color"][ids],
            two=tests["two"][ids],
            both=tests["color_and_two"][ids],
            n=n,
        )
    return len(ids)


def generate(workers, train):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    (ROOT / ("fit" if train else "dev")).mkdir(parents=True, exist_ok=True)
    names = split()[0 if train else 1]
    start = time.monotonic()
    size = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [(i, name, train) for i, name in enumerate(names)]
        for i, n in enumerate(pool.map(prepare, tasks), 1):
            size += n
            if i == len(names) or i % 10 == 0:
                print(i, len(names), size, round(time.monotonic() - start, 2), flush=True)


def dataset(training):
    names = split()[0 if training else 1]
    groups = []
    for name in names:
        file = ROOT / ("fit" if training else "dev") / (name + ".npz")
        with np.load(file) as d:
            n = len(d["sensor"])
            if n != (min(int(d["n"]), SAMPLES) if training else int(d["n"])):
                raise ValueError(name)
            groups.append({k: d[k] for k in ("sensor", "bank", "valid", "color", "two", "both")})
    return {k: torch.from_numpy(np.concatenate([batch[k] for batch in groups])) for k in groups[0]}


def train(target, steps=1800, batch=1024):
    path = ROOT / target
    path.mkdir()
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    start = time.monotonic()
    data = dataset(True)
    net = ValueConfidence()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=1.0e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    losses = []
    for step in range(steps):
        ids = torch.randint(len(data["sensor"]), (batch,))
        active = data["valid"][ids]
        pred = net(data["sensor"][ids], data["bank"][ids])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            pred[active], data[target][ids][active].float()
        )
        if not torch.isfinite(loss):
            raise ValueError("non-finite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()
        losses.append(loss.item())
        if (step + 1) % 300 == 0:
            print(
                target,
                step + 1,
                round(float(np.mean(losses[-300:])), 5),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    info = {
        "supervision": target,
        "seed": SEED,
        "scenes": len(split()[0]),
        "max_samples_per_scene": SAMPLES,
        "steps": steps,
        "batch": batch,
        "params": sum(p.numel() for p in net.parameters()),
        "positive": int(data[target].sum()),
        "slots": int(data["valid"].sum()),
        "pixels": len(data["sensor"]),
        "bce_start": float(np.mean(losses[:100])),
        "bce_end": float(np.mean(losses[-100:])),
        "train_seconds": time.monotonic() - start,
        "device": "cpu",
    }
    with (path / "final.pt").open("xb") as f:
        torch.save(net.state_dict(), f)
    dump(path / "train.json", info)


def trained(target, device="cpu"):
    net = ValueConfidence()
    net.load_state_dict(torch.load(ROOT / target / "final.pt", map_location="cpu", weights_only=True))
    return net.eval().to(device)


@torch.inference_mode()
def evaluate():
    from .identity import networks, replay

    torch.set_num_threads(4)
    models = dict(networks())
    calibrators = {k: trained(k) for k in ["two", "color"]}
    start = time.monotonic()
    dest = ROOT / "measurements"
    dest.mkdir(exist_ok=True)
    rows = []
    for name in split()[1]:
        p = dest / (name + ".json")
        if p.is_file():
            rows.append(read(p))
            continue
        # Original reader decisions without looking at the source labels.
        x = np.load(OUT / "batch" / name / "x.npy")[:, :, :5].copy()
        store = np.load(DEST / "identity-plane" / "bank" / (name + ".npy"), mmap_mode="r")
        packet = store[:, :, :, 1:].transpose(1, 2, 0, 3, 4).reshape(512, 512, 8, 10).copy()
        base = replay(x, packet, models)
        index, *_ = target(name)
        v = x[index]
        z = packet[index]
        a, b = torch.from_numpy(v), torch.from_numpy(z)
        prediction = {k: net(a, b) for k, net in calibrators.items()}
        with np.load(ROOT / "dev" / (name + ".npz")) as data:
            np.testing.assert_array_equal(v, data["sensor"])
            np.testing.assert_array_equal(z, data["bank"])
            valid = torch.from_numpy(data["valid"])
            y = {k: torch.from_numpy(data[k]) for k in ["color", "two", "both"]}
        result = {"name": name, "pixels": len(v), "scores": {}}
        counts = read(DEST / "identity-plane" / (name + ".json"))
        for model, (prob, choice, amount) in base.items():
            sel = torch.from_numpy(choice[index] < 8)
            mass = torch.from_numpy(amount[index]).double()
            original = torch.from_numpy(prob[index])
            for subject, logits in [("off", None), *prediction.items()]:
                score = original if subject == "off" else ValueConfidence.redistribute(original, logits)
                torch.testing.assert_close(original.sum(1), score.sum(1), atol=1e-6, rtol=1e-6)
                q = score / score.sum(1, keepdim=True).clamp_min(1.0e-7)
                assert not q[~valid].any()
                one = {"selected": int(sel.sum()), "amount": float(mass.sum())}
                for measure, truth in y.items():
                    hit = truth.gather(1, q.argmax(1, keepdim=True)).squeeze(1)
                    win = int((sel & hit).sum())
                    if subject == "off":
                        check = "color_and_two" if measure == "both" else measure
                        ref = counts["selection"][model]["checks"][check]
                        if abs(win - ref["won_and_hit"]) > 2:
                            raise ValueError((name, model, win, ref))
                    one[measure + "_won"] = win
                    one[measure + "_mass"] = float((mass * (q * truth).sum(1)).sum())
                result["scores"][model + "_" + subject] = one
        dump(p, result)
        rows.append(result)
        if len(rows) % 5 == 0:
            print(name, round(time.monotonic() - start, 1), flush=True)
    out = {}
    for key in rows[0]["scores"]:
        numbers = {k: sum(r["scores"][key][k] for r in rows) for k in rows[0]["scores"][key]}
        out[key] = numbers
        print(key, *(round(numbers[k + "_won"] / numbers["selected"], 5) for k in ("two", "color", "both")))
    dump(DEST / "statistics/trust.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train-data", "dev-data", "train", "measure"])
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.stage == "train":
        for key in ["two", "color"]:
            train(key)
    elif args.stage == "measure":
        evaluate()
    else:
        generate(args.workers, args.stage == "train-data")
