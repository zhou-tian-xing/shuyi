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


def test_v6_row_layout_matches_the_cpp_writer(tmp_path):
    """Pin the v6 row layout to the bytes the C++ writer emits.

    The writer is a hand-written sequence of `out.write` calls and the reader is
    a numpy dtype; the only thing keeping them in step is that someone wrote
    both.  This test builds a row byte by byte in the writer's order and reads it
    back through the trainer, so a field added or reordered on either side fails
    here instead of after a whole self-play generation has been paid for.
    """
    import struct

    import numpy as np

    import train_resnet

    row = struct.pack("<B", 0)                       # side
    row += bytes(range(81))                          # board (values 0..80, just distinct)
    row += bytes([2] * 18)                           # hand
    row += np.arange(729, dtype="<f4").tobytes()     # policy
    row += struct.pack("<f", 0.75)                   # value
    row += struct.pack("<I", 7)                      # game
    row += struct.pack("<B", 33)                     # ply
    row += struct.pack("<b", -12)                    # score
    row += struct.pack("<f", 0.5)                    # rootValue
    row += bytes([3] * 40 + [0] * 41)                # finalBoard
    row += b"\x00"                                   # spare
    assert len(row) == train_resnet.V6_DTYPE.itemsize == 3112, len(row)

    path = tmp_path / "v6.bin"
    with open(path, "wb") as handle:
        handle.write(b"SYSELF6\x00")
        handle.write(struct.pack("<I", 6))
        handle.write(struct.pack("<I", 1))
        handle.write(struct.pack("<B", 2))            # ruleset
        handle.write(b"\x00\x00\x00")
        handle.write(row)

    data, version, ruleset = train_resnet._read_shard(path)
    assert version == 6 and ruleset == 2 and len(data) == 1
    row_read = data[0]
    assert row_read["ply"] == 33 and row_read["score"] == -12
    assert abs(float(row_read["rootValue"]) - 0.5) < 1e-6
    assert row_read["finalBoard"][0] == 3 and row_read["finalBoard"][-1] == 0
    assert float(row_read["policy"][728]) == 728.0
    # The ownership target must survive the same trip.
    classes = train_resnet.ownership_targets(data)
    assert tuple(classes.shape) == (1, 81)
    assert int(classes[0, 0]) == 3        # Red to move keeps the sign
    assert int(classes[0, 39]) == 3
    assert int(classes[0, 40]) == 0       # the second half of the final board is empty


def test_v7_row_carries_the_a_the_game_was_played_at(tmp_path):
    """v7 keeps v6's row size and fills the reserved byte with A in half points.

    The point of the field is that the trainer stops relabelling a game played at
    A=0.5 into the other two A values.  If the byte is read from the wrong place
    the trainer silently goes back to that, so the offset is pinned here.
    """
    import struct

    import numpy as np

    import train_resnet

    row = struct.pack("<B", 1)                       # side: Black to move
    row += bytes([0] * 81)                           # board
    row += bytes([2] * 18)                           # hand
    row += np.zeros(729, dtype="<f4").tobytes()      # policy
    row += struct.pack("<f", 0.25)                   # value
    row += struct.pack("<I", 9)                      # game
    row += struct.pack("<B", 4)                      # ply
    row += struct.pack("<b", 3)                      # score
    row += struct.pack("<f", 0.6)                    # rootValue
    row += bytes([0] * 81)                           # finalBoard
    row += struct.pack("<b", 3)                      # aHalf: +1.5
    assert len(row) == train_resnet.V7_DTYPE.itemsize == train_resnet.V6_DTYPE.itemsize

    path = tmp_path / "v7.bin"
    with open(path, "wb") as handle:
        handle.write(b"SYSELF7\x00")
        handle.write(struct.pack("<I", 7))
        handle.write(struct.pack("<I", 2))
        handle.write(struct.pack("<B", 2))
        handle.write(b"\x00\x00\x00")
        handle.write(row)
        handle.write(row)

    data, version, ruleset = train_resnet._read_shard(path)
    assert version == 7 and ruleset == 2 and len(data) == 2
    assert list(data["aHalf"]) == [3, 3]
    assert float(data["value"][0]) == 0.25
