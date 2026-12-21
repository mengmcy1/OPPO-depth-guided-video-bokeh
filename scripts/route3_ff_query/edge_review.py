"""Export just the aligned real-image crops for a local read-only comparison."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CODES = ("blackswan", "goat")
REGIONS = {
    "water": ("blackswan", 621, 294), "head": ("blackswan", 557, 78),
    "horn": ("goat", 666, 150),
}
PICTURES = ("raw", "v0", "v1", "v2", "v3", "v12", "v14", "v15", "v17", "v18")
MASKS = ("sharp", "alpha0", "alpha1", "alpha18")


def open_trace(root, code, index):
    out = {}
    for branch in ("crops", "guard"):
        with np.load(root / branch / code / f"{index:02}.npz", allow_pickle=False) as f:
            out.update(f)
    return out


def samples(code, a):
    """Hand-picked after inspection for explanatory purposes, never for evaluation."""
    _, _, l, t = a["box"]
    result = {}
    for name, (which, u, v) in REGIONS.items():
        if code != which:
            continue
        i = (v - t, u - l)
        colors = {k: a[k][i].tolist() for k in PICTURES}
        gray = {k: float(np.dot(value, [.299, .587, .114])) for k, value in colors.items()}
        fields = {k: float(a[k][i]) for k in (*MASKS, "learned", "fit", "blend", "dist")}
        result[name] = dict(name=code, x=u, y=v, l=int(l), t=int(t), rgb=colors, gray=gray, **fields)
    return result


def save_webp(f, img):
    ok, b = cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, 101])
    if not ok:
        raise ValueError("Lossless WebP unavailable")
    result = cv2.imdecode(b, cv2.IMREAD_COLOR if img.ndim == 3 else cv2.IMREAD_GRAYSCALE)
    np.testing.assert_array_equal(result, img)
    if f.is_file():
        if f.read_bytes() != b.tobytes():
            raise FileExistsError(f)
    else:
        f.write_bytes(b.tobytes())


def export(root, folder, thin=False, data=None, repair=None):
    cv2.setNumThreads(1)
    folder.mkdir(parents=True, exist_ok=True)
    entries = {}
    for code in CODES:
        dst = folder / "edge" / code
        dst.mkdir(parents=True, exist_ok=True)
        for j in range(1, 26):
            a = open_trace(root, code, j)
            extra = []
            if thin:
                _, _, left, top = a["box"]
                h, w = a["dist"].shape
                with np.load(root / "thin" / code / f"{j-1:05}.npz") as changes:
                    for k in ("depth", "witness"):
                        a[k] = a["v15"] + changes[k][top:top+h, left:left+w]
                        extra.append(k)
                if code == "goat" and j in (12, 13):
                    tag = "close2" if j == 12 else "cut1"
                    with np.load(root / "opening" / f"{j}-{tag}.npz") as variant:
                        save_webp(dst / f"{j}-edited.webp", variant["track"].astype("uint8") * 255)
                        save_webp(dst / f"{j}-opening.webp", variant["rgb"][:, :, ::-1])
            if data is not None:
                atb = data / "davis/renders/autoATB" / code
                info = json.loads((atb / "complete.json").read_text())
                if info["camera"] != "rgb-vda" or info["k"] != 16 or info["track"] != "cluster":
                    raise ValueError("Expected the VDA automatic K16 comparison")
                bgr = cv2.imread(str(atb / f"{j-1:05}.png"))
                if bgr is None or bgr.shape != (576, 1024, 3):
                    raise ValueError(code)
                _, _, left, top = a["box"]
                h, w = a["dist"].shape
                a["atb"] = bgr[top:top+h, left:left+w, ::-1]
                extra.append("atb")
            if repair is not None:
                from src.ff_edge_repair import SELECTED

                with np.load(repair / code / f"{j-1:05}.npz") as changes:
                    a["repaired"] = a["v15"] + changes[SELECTED][top:top+h, left:left+w]
                extra.append("repaired")
            if j == 13:
                entries.update(samples(code, a))
                for v in entries.values():
                    if v["name"] != code:
                        continue
                    for k in extra:
                        pixel = a[k][v["y"] - v["t"], v["x"] - v["l"]]
                        v["gray"][k] = float(np.dot(pixel, [.299, .587, .114]))
            for k in (*PICTURES, *MASKS):
                if thin and (dst / f"{j}-{k}.webp").is_file():
                    continue
                img = a[k][:, :, ::-1] if k in PICTURES else np.rint(a[k] * 255).astype("uint8")
                save_webp(dst / f"{j}-{k}.webp", img)
            for k in extra:
                save_webp(dst / f"{j}-{k}.webp", a[k][:, :, ::-1])
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__SAMPLES__") == 1
    page = "atb-edge.html" if data is not None else ("horn.html" if thin else "edges.html")
    if repair is not None:
        page = "repair.html"
    with (folder / page).open("x") as f:
        f.write(template.replace("__SAMPLES__", json.dumps(entries, allow_nan=False))
                .replace("__THIN__", str(thin).lower()).replace("__ATB__", str(data is not None).lower())
                .replace("__REPAIR__", str(repair is not None).lower()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--thin", action="store_true")
    p.add_argument("--data", type=Path, help="With --thin, add the archived same-control ATB frames")
    p.add_argument("--repair", type=Path, help="Add the selected repair to the same-control ATB comparison")
    args = p.parse_args()
    if args.data and not args.thin:
        p.error("The ATB contrast includes the thin-structure comparison")
    if args.repair and not args.data:
        p.error("--repair requires --thin and --data")
    export(args.root, args.folder, args.thin, args.data, args.repair)
