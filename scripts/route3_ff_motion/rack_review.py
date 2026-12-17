"""Make the rack-focus review load frame by frame with no browser video-codec dependency."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from route3_ff_motion.rack_atb import REAL
from route3_ff_motion.rack_real import DEST, FILM
from route3_ff_motion.reel import TITLES

NOTES = {
    "swan": "看天鹅颈部和叶丛。背景有多个距离，焦点移动后并非每一片叶子都该清晰。",
    "goat": "右下把岩石、山羊之外的画面都放在同一个距离。比较两块近处石头和山坡的清晰顺序。",
    "dog": "注意小腿、身侧和地面。原片有运动模糊，换焦无法补回原本没有拍清的纹理。",
    "libby": "第 27 帧可看绿柱。这次在拉焦末段，和此前固定对焦的第 27 帧不能直接比。",
}
VIEW = DEST.parent / "review"


def media(code):
    stats = json.loads((DEST / f"{code}.json").read_text())["optics"]
    movie = DEST / f"{code}.mp4"
    os.link(movie, VIEW / movie.name)
    cap = cv2.VideoCapture(str(movie))
    try:
        for j in range(1, 1 + stats["n"]):
            ok, frame = cap.read()
            if not ok or frame.shape != (960, 1536, 3):
                raise ValueError("Unexpected review frame")
            if not cv2.imwrite(str(VIEW / f"{code}-{j:02d}.webp"), frame, [cv2.IMWRITE_WEBP_QUALITY, 87]):
                raise OSError("WebP encode failed")
        assert not cap.read()[0]
    finally:
        cap.release()
    stills = []
    for img in sorted(DEST.glob(f"{code}-*.png")):
        os.link(img, VIEW / img.name)
        stills.append(int(img.stem.rsplit("-", 1)[1]))
    assert len(stills) == 3 + int(code == "libby")
    start, end = stats["path"]["first"], stats["path"]["last"]

    def amount(index):
        t = min(1.0, max(0.0, (index - start) / (end - start)))
        return round(t * t * (3 - 2 * t), 6)

    return dict(
        id=code,
        name=TITLES[code],
        n=stats["n"],
        note=NOTES[code],
        stills=stills,
        first=start,
        last=end,
        t=[amount(i) for i in range(1, stats["n"] + 1)],
    )


def main():
    assert FILM.exists()
    VIEW.mkdir()
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        entries = list(pool.map(media, REAL))
    count = sum(v["n"] for v in entries)
    assert count == len(list(VIEW.glob("*.webp")))
    os.link(FILM, VIEW / FILM.name)
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__DATA__") == 1
    with (VIEW / "index.html").open("x", encoding="utf-8") as file:
        file.write(template.replace("__DATA__", json.dumps(entries, ensure_ascii=False)))
    print("Review frames, selected native crops", count, sum(len(v["stills"]) for v in entries))


if __name__ == "__main__":
    main()
