#!/usr/bin/env python3
"""Pull older selfplay generations off the training server and turn them into corpora.

The local tree only had gen_018..020 (~1.6 M positions).  The server keeps one
1.6 GB shard per generation and the shards compress ~38x, so a generation is a
41 MB download: cheap enough to widen the training set by millions of positions
without touching the server's running job (the only remote command is
`zstd -1 -c <file>`, one core for half a minute).

Each generation goes through the same two steps as before:

    shard_000.bin (1.6 GB, on the server)
      -> genNNN.bin.zst (41 MB, pulled)  -> genNNN_shard_000.bin (local)
      -> corpus_genNNN.npz (24 MB, sparse targets from shards_to_corpus.py)

The decompression uses Python 3.14's `compression.zstd`, which avoids shipping a
zstd binary; `shards_to_corpus.py` stays the single definition of the targets.

    python shuyi_nnue/python/tools/pull_gens.py --gens 12-17
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RUNS = REPO / "runs/nnue"
SHARDS = RUNS / "shards"
CORPORA = RUNS / "corpora"
REMOTE = "/root/shuyi/runs/training/tf2-b12c336nbt2-nopass-20261208"


def parse_gens(text: str) -> list[int]:
    out: list[int] = []
    for piece in text.split(","):
        piece = piece.strip()
        if not piece:
            continue
        if "-" in piece:
            lo, hi = piece.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(piece))
    return out


def decompress(src: Path, dst: Path) -> None:
    import compression.zstd as zstd  # Python 3.14
    started = time.time()
    with zstd.open(src, "rb") as fin, open(dst, "wb") as fout:
        while True:
            chunk = fin.read(1 << 22)
            if not chunk:
                break
            fout.write(chunk)
    if dst.stat().st_size == 0:
        raise EOFError(f"{src.name}: decompressed to nothing")
    print(f"  {dst.name}: {dst.stat().st_size / 1e9:.2f} GB in {time.time() - started:.0f}s",
          flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gens", default="12-17", help="e.g. 12-17 or 9,12,14")
    parser.add_argument("--keep-shards", action="store_true",
                        help="keep the 1.6 GB decompressed shard after conversion")
    args = parser.parse_args()

    SHARDS.mkdir(parents=True, exist_ok=True)
    CORPORA.mkdir(parents=True, exist_ok=True)
    for gen in parse_gens(args.gens):
        tag = f"gen{gen:03d}"
        corpus = CORPORA / f"corpus_{tag}.npz"
        if corpus.exists():
            print(f"{tag}: corpus already present", flush=True)
            continue
        zst = SHARDS / f"{tag}.bin.zst"
        shard = SHARDS / f"{tag}_shard_000.bin"
        if not shard.exists():
            if not zst.exists():
                print(f"{tag}: pulling", flush=True)
                subprocess.run([sys.executable, str(HERE / "server.py"), "pullz",
                                f"{REMOTE}/gen_{gen:03d}/selfplay/shard_000.bin", str(zst)],
                               check=True)
            print(f"{tag}: decompressing", flush=True)
            try:
                decompress(zst, shard)
            except EOFError:
                # An interrupted pull leaves a short .zst behind; it is the only
                # thing that can truncate a stream, so drop it and pull again.
                print(f"{tag}: truncated download, pulling again", flush=True)
                zst.unlink(missing_ok=True)
                shard.unlink(missing_ok=True)
                subprocess.run([sys.executable, str(HERE / "server.py"), "pullz",
                                f"{REMOTE}/gen_{gen:03d}/selfplay/shard_000.bin", str(zst)],
                               check=True)
                decompress(zst, shard)
            zst.unlink()
        print(f"{tag}: converting", flush=True)
        subprocess.run([sys.executable, str(HERE / "shards_to_corpus.py"), "--out",
                        str(corpus), str(shard)], check=True)
        if not args.keep_shards:
            shard.unlink()
        print(f"{tag}: {corpus.name} {corpus.stat().st_size / 1e6:.0f} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
