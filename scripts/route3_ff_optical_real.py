"""Render aligned RGB review frames from the same v3 representation and focus."""

import json
from time import monotonic

import torch
from PIL import Image
from route3_ff_optical_cache import FF, OUT, setup
from route3_ff_video import from_cache

from src.aperture_renderer import linear_to_srgb
from src.ff_radiance import center_policy, load_center, use_center
from src.ff_splat import build_frame, integrate


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def run():
    setup(7)
    models = {
        name: load_center(OUT / sub / (name + ".pt"))
        for name, sub in [("conditional", "sharp"), ("global", "center")]
    }
    started = monotonic()
    for code, root, previous in [
        ("dog", OUT / "dog", OUT / "dog"),
        ("swan", FF / "auto-near", FF / "auto-near"),
        ("bank", FF / "auto-near", FF / "auto-far"),
    ]:
        clip = read(root / "clip.json")
        old = read(previous / "render.json")
        x, y, w, h = clip["roi"]
        for i, rgb, pack in from_cache(root, clip["count"]):
            folder = OUT / "real" / code / f"{i:02d}"
            if (folder / "conditional.png").exists():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            tensors = [
                torch.as_tensor(v, device="cuda") for v in (rgb, pack["K"], pack["z"], pack["z2"], pack["rear"])
            ]
            frame = build_frame(*tensors, pack["tears"])
            focus = old["frames"][i]["focus"]
            stop = old["aperture"]
            result = integrate(frame, focus, stop, old["samples"], diagnostics=True, focus_visibility=True)
            photos = {"input": frame.rgb, "v3": result["layers"]}
            prob = frame.K.new_tensor(pack["prob"])
            for key, net in models.items():
                image, weight = use_center(net, frame, result, prob, focus, stop)
                if key == "global":
                    photos["center"], _ = center_policy(frame, result, weight, "center")
                    photos["common"], _ = center_policy(frame, result, weight, "common")
                else:
                    photos["confident"], _ = center_policy(frame, result, weight, "confident")
                photos[key] = image
            for label, photo in photos.items():
                pixels = (linear_to_srgb(photo).clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()
                Image.fromarray(pixels[y : y + h, x : x + w]).save(folder / (label + ".png"), compress_level=2)
            del frame, photos, result
            print(code, i, round(monotonic() - started, 1), flush=True)


if __name__ == "__main__":
    run()
