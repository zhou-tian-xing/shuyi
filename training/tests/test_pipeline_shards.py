#!/usr/bin/env python3
"""The shard header reader must accept every magic the writer can emit.

Regression: `shard_stats` matched a fixed list of magics that stopped at
SYSELF4, so the moment self-play started writing SYSELF5 every generation read
back as zero samples and the pipeline aborted after it had already paid for the
self-play.  That failure is invisible until a real run reaches its first shard,
which is exactly the wrong place to find it.
"""
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pipeline  # noqa: E402


def write_header(path, magic, version, count, ruleset=2):
    with open(path, "wb") as handle:
        handle.write(magic)
        handle.write(struct.pack("<II", version, count))
        handle.write(struct.pack("<B", ruleset) + b"\x00\x00\x00")


def test_current_versions_are_read(tmp_path):
    for version in (4, 5):
        path = tmp_path / f"v{version}.bin"
        write_header(path, f"SYSELF{version}\x00".encode(), version, 1234)
        assert pipeline.shard_stats(path) == 1234


def test_future_version_is_read(tmp_path):
    """A format bump must not need this function edited again."""
    path = tmp_path / "v6.bin"
    write_header(path, b"SYSELF6\x00", 6, 77)
    assert pipeline.shard_stats(path) == 77


def test_rejects_other_files(tmp_path):
    path = tmp_path / "notes.bin"
    path.write_bytes(b"not a shard at all")
    assert pipeline.shard_stats(path) == 0
    # A truncated header is a read error, not a crash.
    path.write_bytes(b"SYSELF5\x00")
    assert pipeline.shard_stats(path) == 0
    # Missing files read as empty rather than raising, which is what the caller
    # wants when it probes an optional shard.
    assert pipeline.shard_stats(tmp_path / "absent.bin") == 0


def test_writer_magic_matches():
    """The C++ writer's magic is the one this reader must accept.

    The writer spells the magic as a char array, so it is reconstructed here
    rather than grepped as a string literal.
    """
    import re

    source = (Path(__file__).resolve().parents[2] / "tools" / "selfplay"
              / "selfplay_gpu.cpp").read_text(encoding="utf-8", errors="replace")
    match = re.search(r"kMagic\[8\] = \{([^}]*)\}", source)
    assert match, "kMagic definition moved; update this test"
    tokens = re.findall(r"'(\\?.)'|\\(0)", match.group(1))
    magic = "".join(token.replace("\\0", "\x00")
                    for pair in tokens for token in pair if token).encode("latin-1")
    version = int(re.search(r"kVersion = (\d+);", source).group(1))
    assert magic == f"SYSELF{version}\x00".encode(), magic
    assert pipeline.SHARD_MAGIC.fullmatch(magic), magic
