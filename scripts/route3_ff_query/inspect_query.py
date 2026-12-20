"""Offline, pixel-addressable inspection of the actual eight competing samples.

This is a developer view on the predefined three B scenes. The network sees
only the cached observations. The evaluation region, reference and examples
are chosen after inference. Rendered PSNR does not enter sample selection.
"""

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_optics.data import OUT, split
from route3_ff_optics.hidden import label

from src.ff_optical_gs import display

from .data import load_bank, load_base, load_trained
from .inputs import DEST, SOURCES
from .replay import SCENES, rgb


def points(x, bank, base, source, target, rows, cols):
    """Uint16 row layout for a browser. Encode probabilities in parts per ten thousand."""

    def sample(a):
        return a[..., rows, cols].reshape(-1, len(rows)).T.cpu().numpy()

    pairs = sample(bank[0, :, :3]).reshape(-1, 8, 3)
    valid = sample(bank[0, :, 5]) > 0
    valid &= (pairs != sample(x[0, :3])[:, None]).any(-1)
    probability = sample(source.weights[0, :, 0])
    prior = sample(base.alpha[0])
    final = sample(source.base.alpha[0])
    blend = sample(source.opacity[0])
    abstain = 1 - probability.sum(1, keepdims=True)
    probs = np.column_stack((prior, final, blend, abstain, probability))
    assert np.isfinite(probs).all() and probs.min() >= -1e-5 and probs.max() <= 1 + 1e-5
    assert (probability[~valid] == 0).all()
    ref = sample(display(target[0]))
    original = sample(display(base.bg[0]))
    revised = sample(display(source.background()[0]))
    ref_error = np.sqrt(np.square(pairs / 255.0 - ref[:, None]).mean(-1))
    hit = valid & (ref_error < 0.05)

    def err(a):
        return np.sqrt(np.square(a - ref).mean(1))

    before, after = err(original), err(revised)
    codes = np.column_stack(
        (
            cols,
            rows,
            sample(x[0, :3]),
            np.rint(255 * np.column_stack((original, revised, ref)).clip(0, 1)),
            np.rint(10000 * probs.clip(0, 1)),
            pairs.reshape(-1, 24),
            valid.astype(int) + hit.astype(int),
            np.rint(10000 * before),
            np.rint(10000 * after),
        )
    ).astype("<u2")
    assert codes.shape == (len(rows), 60)
    found = hit.any(1)
    examples = {}
    for name, condition, key in (
        ("gain", found & (before > after), before - after),
        ("reject", found & (before < after), after - before),
        ("missing", ~found, after),
    ):
        if condition.any():
            # Choose a clearly visible example near the 90th percentile,
            # not a claim about the frequency or average effect.
            ind = np.nonzero(condition)[0]
            examples[name] = int(ind[np.argsort(key[ind])[int(0.9 * len(ind))]])
    return {
        "count": len(rows),
        "hits": int(found.sum()),
        "examples": examples,
        "bytes": base64.b64encode(codes.tobytes()).decode("ascii"),
    }


def image_url(a):
    ok, payload = cv2.imencode(".webp", a[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 101])
    if not ok:
        raise OSError("Could not encode plate")
    np.testing.assert_array_equal(cv2.imdecode(payload, cv2.IMREAD_COLOR)[:, :, ::-1], a)
    return "data:image/webp;base64," + base64.b64encode(payload).decode("ascii")


@torch.inference_mode()
def export():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    encoder = load_base()
    reader = load_trained("coherent")[0]
    root = DEST / "lens"
    assert [SOURCES[i] for i in [0, 1, 4, 5]] == [1, 11, 50, 60]
    for code, title in SCENES.items():
        folder = root / str(code)
        dest = folder / "inspector.json"
        if dest.is_file():
            continue
        name = next(k for k in split()[1] if k.startswith(f"training-{code:03}-"))
        src = OUT / "batch" / name
        inputs = np.load(src / "x.npy")[:, :, :5]
        signal = torch.as_tensor(inputs.copy(), device="cuda").permute(2, 0, 1)[None].contiguous()
        observed = load_bank(name, (0, 0, 512, 0), signal, "long")
        original = encoder(signal)
        predicted = reader(original, signal, observed)
        with np.load(folder / "query.npz") as stored:
            np.testing.assert_allclose(
                predicted.background()[0].cpu().numpy(), stored["rear_texture"], atol=1e-5, rtol=1e-5
            )
        target, _ = label(name)
        a, z, b, e = np.load(src / "labels.npy").astype("f").transpose(2, 0, 1)
        area = (a > 0.98) & (b > 0) & (b < 0.97 * z) & (e > 0)
        data = points(signal, observed, original, predicted, target, *np.nonzero(area))
        stats = json.loads((DEST / "retrieval" / (name + ".json")).read_text())["coherent"]["edge"]
        assert data["count"] == stats["n"] and data["hits"] == stats["usable"], stats
        data.update(title=title, code=code)
        print(name, data["count"], data["hits"], data["examples"], flush=True)
        data["images"] = [
            image_url(x)
            for x in (
                inputs[:, :, :3].copy(),
                rgb(original.bg[0]),
                rgb(predicted.background()[0]),
                rgb(target[0]),
            )
        ]
        with dest.open("x") as f:
            json.dump(data, f, ensure_ascii=False)


def package(path):
    data = []
    for i in SCENES:
        source = DEST / "lens" / str(i) / "inspector.json"
        data.append(json.loads(source.read_text()))
    template = Path(__file__).with_name("inspect_query.html").read_text()
    assert template.count("__READERS__") == 1
    html = template.replace("__READERS__", json.dumps(data, ensure_ascii=False))
    with path.open("x") as f:
        f.write(html)
    print(path, path.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["export", "package"])
    p.add_argument("--out", type=Path, default=DEST / "lens" / "readout.html")
    args = p.parse_args()
    if args.task == "export":
        export()
    else:
        package(args.out)
