"""Read only the additional DAVIS 2017 TrainVal sequences over HTTPS ranges.

Read the ZIP index and use the standard library decompressor and CRC checks.
Never extract unselected paths or change the existing 50-sequence store.
The first 25 RGB frames and corresponding indexed annotations are retained.
"""

import argparse
import io
import json
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from PIL import Image

URL = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-Full-Resolution.zip"
WIDTH = 25
MODES = ("JPEGImages", "Annotations")


def fetch(start, stop, total, version):
    if start < 0 or stop > total or start >= stop:
        raise ValueError("Invalid segment")
    target = f"bytes {start}-{stop - 1}/{total}"
    headers = {"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"}
    if version:
        headers["If-Match"] = version
    for attempt in range(4):
        try:
            with build_opener(ProxyHandler({})).open(Request(URL, headers=headers), timeout=80) as response:
                if response.status != 206 or response.headers["Content-Range"] != target:
                    raise OSError(f"Expected {target}")
                result = response.read(stop - start + 1)
                if len(result) != stop - start:
                    raise OSError(f"Incomplete {target}")
                return start, result
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


class Ranges(io.RawIOBase):
    def __init__(self):
        super().__init__()
        req = Request(URL, method="HEAD", headers={"Accept-Encoding": "identity"})
        with build_opener(ProxyHandler({})).open(req, timeout=30) as r:
            self.size = int(r.headers["Content-Length"])
            self.etag = r.headers.get("ETag")
        if not 100000000 < self.size < 6000000000:
            raise ValueError("Unexpected archive length")
        self.i = 0
        self.loaded = None
        self.end = self.part(max(0, self.size - 4 * 2**20), self.size)

    def part(self, start, stop):
        return fetch(start, stop, self.size, self.etag)

    def seek(self, n, whence=0):
        self.i = (0, self.i, self.size)[whence] + n
        return self.i

    def tell(self):
        return self.i

    def readable(self):
        return True

    def seekable(self):
        return True

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.i
        n = min(n, self.size - self.i)
        if n <= 0:
            return b""
        for region in (self.end, self.loaded):
            if region is None:
                continue
            start, data = region
            off = self.i - start
            if off >= 0 and off + n <= len(data):
                self.i += n
                return data[off : off + n]
        raise OSError(f"Read outside the selected byte ranges at {self.i} for {n} bytes")


def groups(files, all_files, trailer):
    ends = {a.header_offset: b.header_offset for a, b in zip(all_files, all_files[1:])}
    ends[all_files[-1].header_offset] = trailer
    out = []
    for entry in sorted(files, key=lambda x: x.header_offset):
        start = entry.header_offset
        stop = ends[start]
        if stop - start > 20 * 2**20:
            raise ValueError("Unexpected member size")
        if not out or start > out[-1][1] + 64 * 1024 or stop - out[-1][0] > 20 * 2**20:
            out.append([start, stop, [entry]])
        else:
            out[-1][1] = stop
            out[-1][2].append(entry)
    return out


def run(args):
    source = args.davis / "ImageSets/2017"
    previous = set(json.loads(args.guard.read_text()))
    split = {code: s for s in ("train", "val") for code in (source / (s + ".txt")).read_text().splitlines()}
    if len(split) != 90 or len(previous) != 50 or not previous.issubset(split):
        raise ValueError("Unexpected sources")
    chosen = sorted(set(split) - previous)
    if not all(re.fullmatch(r"[a-zA-Z0-9-]+", v) for v in chosen):
        raise ValueError("Invalid sequence")
    files = {}
    for code in chosen:
        for layer, suffix in zip(MODES, (".jpg", ".png"), strict=True):
            for i in range(WIDTH):
                path = f"{layer}/Full-Resolution/{code}/{i:05}{suffix}"
                files["DAVIS/" + path] = args.out / path
    start = time.monotonic()
    channel = Ranges()
    with zipfile.ZipFile(channel) as z:
        all_files = sorted(z.infolist(), key=lambda entry: entry.header_offset)
        remaining = []
        size = 0
        for key, out in files.items():
            entry = z.getinfo(key)
            if entry.file_size > 20 * 2**20:
                raise ValueError("Unexpected member length")
            if out.exists():
                import zlib

                if out.stat().st_size != entry.file_size or zlib.crc32(out.read_bytes()) != entry.CRC:
                    raise FileExistsError(out)
            else:
                remaining.append(entry)
            size += entry.file_size
        bundles = groups(remaining, all_files, z.start_dir)
        print(
            "sequences",
            len(chosen),
            "members",
            len(remaining),
            "requests",
            len(bundles),
            "archive",
            channel.size,
            "ranges",
            sum(b - a for a, b, _ in bundles),
            "output",
            size,
            flush=True,
        )
        if args.index:
            return
        with ThreadPoolExecutor(3) as executor:
            cache = {}
            total = 0
            for i, (a, b, entries) in enumerate(bundles):
                for j in range(i, min(len(bundles), i + 4)):
                    if j not in cache:
                        cache[j] = executor.submit(channel.part, *bundles[j][:2])
                channel.loaded = cache.pop(i).result()
                for entry in entries:
                    data = z.read(entry)
                    with Image.open(io.BytesIO(data)) as im:
                        if im.width < 100 or im.height < 100:
                            raise ValueError("Bad dimensions")
                        im.verify()
                    dest = files[entry.filename]
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    with dest.open("xb") as f:
                        f.write(data)
                total += len(entries)
                print(i + 1, total, round(time.monotonic() - start, 1), flush=True)
    data = dict(
        source=URL,
        version=channel.etag,
        size=channel.size,
        extracted=size,
        frames=WIDTH,
        procedure="First 25 per additional 2017 sequence. No member from the previous 50 is retained.",
        clips=[dict(clip=k, split=split[k]) for k in chosen],
    )
    path = args.out / "manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == data
    else:
        with path.open("x") as stream:
            json.dump(data, stream, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("davis", "guard", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--index", action="store_true")
    run(parser.parse_args())
