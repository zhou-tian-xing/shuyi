#!/usr/bin/env python3
"""Fetch a large wheel over several HTTP ranges.

Why this exists: on the rented boxes the wheel indexes are fine but a single
connection to them is not.  Measured from the 3080 box (2026-12-01, mainland
China): `download.pytorch.org/whl/cu124` answered at 17.6 KB/s, pip through the
aliyun PyPI mirror at 235 KB/s, and one plain range request against the same
aliyun mirror at 1.6 MB/s.  The torch + cuDNN + NCCL wheels are ~1.6 GB, so the
difference is a 2-hour setup versus a 12-minute one.

  python3 training/fetch_wheel.py URL OUT [PARTS]

It only downloads: nothing in the training pipeline imports it.  setup_ubuntu.sh
uses it when TORCH_WHEEL_URL / EXTRA_WHEELS are given.
"""
import os
import sys
import threading
import time
import urllib.request
import zipfile

CHUNK = 8 * 1024 * 1024
RETRIES = 6


def size_of(url):
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=30) as response:
        return int(response.headers["Content-Length"])


def fetch_range(url, start, stop, path, report):
    have = 0
    if os.path.exists(path):
        have = os.path.getsize(path)
        if have == stop - start + 1:
            report(start, have)
            return
        if have > stop - start + 1:
            os.remove(path)
            have = 0
    pos = start + have
    attempt = 0
    with open(path, "ab") as handle:
        while pos <= stop:
            want = min(CHUNK, stop - pos + 1)
            try:
                request = urllib.request.Request(
                    url, headers={"Range": f"bytes={pos}-{pos + want - 1}"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    data = response.read()
                if len(data) != want:
                    raise IOError(f"short read {len(data)} != {want} at {pos}")
                handle.write(data)
                handle.flush()
                pos += want
                attempt = 0
            except Exception as error:  # noqa: BLE001 - retry every transport error
                attempt += 1
                if attempt > RETRIES:
                    raise
                print(f"  retry {attempt} at {pos}: {error}", flush=True)
                time.sleep(2 * attempt)
            report(start, pos - start)


def fetch(url, out, parts=4):
    total = size_of(url)
    print(f"{out}: {total} bytes, {parts} parts", flush=True)
    bounds = []
    step = total // parts
    for index in range(parts):
        start = index * step
        stop = total - 1 if index == parts - 1 else start + step - 1
        bounds.append((start, stop))
    progress = {}

    def report(start, done):
        progress[start] = done
        if sum(progress.values()) % (64 * 1024 * 1024) < CHUNK:
            print(f"  {sum(progress.values()) // (1024 * 1024)} MiB", flush=True)

    threads = []
    for index, (start, stop) in enumerate(bounds):
        thread = threading.Thread(target=fetch_range,
                                  args=(url, start, stop, f"{out}.part{index}", report))
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()
    with open(out, "wb") as handle:
        for index in range(parts):
            with open(f"{out}.part{index}", "rb") as part:
                while True:
                    block = part.read(CHUNK)
                    if not block:
                        break
                    handle.write(block)
            os.remove(f"{out}.part{index}")
    actual = os.path.getsize(out)
    print(f"wrote {out}: {actual} bytes (expected {total})", flush=True)
    if actual != total:
        print("SIZE MISMATCH", flush=True)
        return 1
    bad = zipfile.ZipFile(out).testzip()
    print("zip ok" if bad is None else f"zip corrupt at {bad}", flush=True)
    return 0 if bad is None else 1


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    return fetch(argv[0], argv[1], int(argv[2]) if len(argv) > 2 else 4)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
