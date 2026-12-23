"""Review whole-frame and local near-layer choices at 49 consecutive instants."""

import numpy as np

from .continuity_review import difference
from .edge_cross_time import parser, run
from .local_occlusion_clip import ARMS


def read_frame(args, j, raw):
    with np.load(args.root / f"{j + 1:03}.npz") as f:
        base = f["base"]
        im = {k: base + f[k] if k != "base" else base for k in ARMS}
        mask = f["active"].astype("uint8") * 255
        extra = dict(
            effect=difference(base, im["union"]),
            delta=difference(base, im["general"]),
            events=np.repeat(mask[:, :, None], 3, 2),
        )
        return dict(images=im, raw=raw, z=f["z"].astype("f") / 512.0), extra


if __name__ == "__main__":
    args = parser().parse_args()
    args.title = "近层来源 · 整帧与局部"
    args.intro = "基准为原版。通用近层始终开启时可以观察未受运动杆处理的效果。局部接管只替换运动杆附近的三维点。列头可选接管位置或关闭备用近层。"
    run(args, read_frame, ("raw", "base", "general", "union"))
