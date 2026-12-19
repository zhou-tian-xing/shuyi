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


def test_absolute_balance_is_distinct_from_unknown_control(tmp_path):
    import numpy as np
    import torch
    import train_model as trainer

    data = np.zeros(2, dtype=trainer.V7_DTYPE)
    data["board"][:, [10, 12]] = [9, -9]
    data["hand"][0] = 3
    data["hand"][0, [8, 17]] = 2
    x, g, _ = trainer.make_inputs(data, 42, [0.5, 0.5], 25, packed=True)
    assert x[:, 41, 1, 2].tolist() == [1, 1]
    assert x[:, 41, 8, 8].tolist() == [0, 1]
    assert x[:, 41, 1, 1].tolist() == [0, 0]
    assert torch.equal(trainer.input_batch(x, torch.arange(2), "cpu", g.shape[1])[:, 41],
                       x[:, 41].float())
    (tmp_path / "absolute_balance_from").write_text("gen_008\n")
    assert trainer.absolute_balance_enabled(tmp_path / "gen_008" / "train_summary.json")
    assert not trainer.absolute_balance_enabled(tmp_path / "gen_007" / "train_summary.json")


def test_selfplay_continuation_keeps_batches_and_relabels_new_game_ids(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    import continue_selfplay
    from train_model import MAGIC7, V7_DTYPE, _read_shard

    def write_rows(path, game_ids):
        rows = np.zeros(len(game_ids), dtype=V7_DTYPE)
        rows['game'] = game_ids
        with path.open('wb') as handle:
            handle.write(MAGIC7 + struct.pack('<II', 7, len(rows)) + b'\x02\0\0\0')
            rows.tofile(handle)

    old = tmp_path / 'shard_000.part001.bin'
    write_rows(old, [2, 2, 3])
    old_bytes = old.read_bytes()
    (tmp_path / 'shard_000.part002.bin').write_bytes(b'SYSELF7\0')
    attempt = tmp_path / 'continuation' / 'attempt-0001'
    attempt.mkdir(parents=True)
    (attempt / 'games.txt').write_text('4')
    write_rows(attempt / 'shard_000.part001.bin', [2, 3])
    (attempt / 'shard_000.bin').write_bytes(b'SYSELF7\0')

    def run(command, check):
        assert command[command.index('--games') + 1] == '2'
        assert command[command.index('--seed') + 1] != '17'
        assert command[command.index('--rebound-visits') + 1] == '512'
        write_rows(Path(command[command.index('--out') + 1]), [0, 1])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(continue_selfplay.subprocess, 'run', run)
    output = tmp_path / 'shard_000.bin'
    assert continue_selfplay.main(['selfplay', '--games', '6', '--batch-games', '2',
                                  '--seed', '17', '--out', str(output), '--rebound-visits', '512']) == 0
    merged, version, rules = _read_shard(output)
    assert version == 7 and rules == 2
    assert merged['game'].tolist() == [2, 2, 3, 6, 7, 8, 9]
    assert old.read_bytes() == old_bytes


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

    import train_model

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
    assert len(row) == train_model.V6_DTYPE.itemsize == 3112, len(row)

    path = tmp_path / "v6.bin"
    with open(path, "wb") as handle:
        handle.write(b"SYSELF6\x00")
        handle.write(struct.pack("<I", 6))
        handle.write(struct.pack("<I", 1))
        handle.write(struct.pack("<B", 2))            # ruleset
        handle.write(b"\x00\x00\x00")
        handle.write(row)

    data, version, ruleset = train_model._read_shard(path)
    assert version == 6 and ruleset == 2 and len(data) == 1
    row_read = data[0]
    assert row_read["ply"] == 33 and row_read["score"] == -12
    assert abs(float(row_read["rootValue"]) - 0.5) < 1e-6
    assert row_read["finalBoard"][0] == 3 and row_read["finalBoard"][-1] == 0
    assert float(row_read["policy"][728]) == 728.0
    # The ownership target must survive the same trip.
    classes = train_model.ownership_targets(data)
    assert tuple(classes.shape) == (1, 81)
    assert int(classes[0, 0]) == 2        # Red controls this occupied cell.
    assert int(classes[0, 40]) == 2       # The empty cell is next to a red stone.
    assert int(classes[0, 80]) == 1       # The far corner is neutral.


def test_ownership_control_sums_to_the_mover_score():
    import numpy as np

    import train_model

    rows = np.zeros(2, dtype=train_model.V7_DTYPE)
    rows["side"] = [0, 1]
    rows["finalBoard"][:, [0, 2, 40, 41]] = [6, -6, 4, -8]
    labels = train_model.ownership_targets(rows).numpy().astype(int)
    assert labels[0, :4].tolist() == [2, 1, 0, 0]
    assert labels[0, 40] == 0                  # A red stone can sit in black control.
    assert labels[0, 80] == 1
    assert np.array_equal(labels[1], 2 - labels[0])
    assert (labels - 1).sum(axis=1).tolist() == [-3, 3]


def test_v7_row_carries_the_a_the_game_was_played_at(tmp_path):
    """v7 keeps v6's row size and fills the reserved byte with A in half points.

    The point of the field is that the trainer stops relabelling a game played at
    A=0.5 into the other two A values.  If the byte is read from the wrong place
    the trainer silently goes back to that, so the offset is pinned here.
    """
    import struct

    import numpy as np

    import train_model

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
    assert len(row) == train_model.V7_DTYPE.itemsize == train_model.V6_DTYPE.itemsize

    path = tmp_path / "v7.bin"
    with open(path, "wb") as handle:
        handle.write(b"SYSELF7\x00")
        handle.write(struct.pack("<I", 7))
        handle.write(struct.pack("<I", 2))
        handle.write(struct.pack("<B", 2))
        handle.write(b"\x00\x00\x00")
        handle.write(row)
        handle.write(row)

    data, version, ruleset = train_model._read_shard(path)
    assert version == 7 and ruleset == 2 and len(data) == 2
    assert list(data["aHalf"]) == [3, 3]
    assert float(data["value"][0]) == 0.25


def test_control_inputs_and_packed_cache():
    import numpy as np
    import torch
    import train_model as trainer

    data = np.zeros(2, dtype=trainer.V7_DTYPE)
    data["side"] = [0, 1]
    data["hand"] = np.arange(18) % 4
    data["board"][:, [0, 2, 8, 40, 41]] = [6, -6, -9, 4, -8]
    data["finalBoard"] = data["board"]
    for planes in (19, 37, 40, 42):
        x, g, raw = trainer.make_inputs(data, planes, [0.5, 0.5])
        packed, packed_g, packed_raw = trainer.make_inputs(data, planes, [0.5, 0.5], packed=True)
        assert packed.dtype == torch.int8
        assert torch.equal(x, trainer.input_batch(packed, torch.arange(2), "cpu"))
        assert torch.equal(g, packed_g)
        assert np.array_equal(raw, packed_raw)
    assert torch.equal(x[0, 37:], x[1, 37:])
    assert x[0, 39, 0, 1] == 0  # tie
    assert x[0, 39, 1, 0] == 1  # empty cell controlled by Red, no row wrap
    assert x[0, 39, 4, 4] == -1  # occupied by Red, controlled by Black
    assert x[0, 37, 4, 4] == 4 / 9
    assert x[0, 38, 4, 4] == 8 / 9
    assert np.array_equal(x[:, 39].sum((1, 2)).numpy(), raw)
    assert torch.equal(x[:, 41, 0, 0], x[:, 40].sum((1, 2)) / 81)
    spatial, global_features, _ = trainer.make_inputs(data, 41, [0.5, 0.5], 25, packed=True)
    torch.testing.assert_close(trainer.input_batch(spatial, torch.arange(2), "cpu"), x[:, :41])
    torch.testing.assert_close(global_features[:, :24], g)
    torch.testing.assert_close(global_features[:, 24], x[:, 41, 0, 0])
    assert torch.all((x[:, 40] == 0) | (x[:, 40] == x[:, 39]))
    targets = trainer.ownership_targets(data).long() - 1
    assert torch.equal(x[0, 39].flatten(), targets[0])
    assert torch.equal(x[1, 39].flatten(), -targets[1])


def test_board_symmetries_keep_final_board_targets_aligned(monkeypatch):
    import torch

    import train_model

    x = torch.zeros(2, 1, 9, 9)
    policy = torch.zeros(2, 9, 9, 9)
    mask = torch.zeros_like(policy, dtype=torch.bool)
    ownership = torch.zeros(2, 9, 9, dtype=torch.long)
    markers = [(1, 2, 3, 5), (6, 4, 8, 17)]
    for batch, (row, col, number, label) in enumerate(markers):
        x[batch, 0, row, col] = label
        policy[batch, row, col, number] = 1
        mask[batch, row, col, number] = True
        ownership[batch, row, col] = label

    for rotations in range(4):
        for flip in (False, True):
            choices = iter((rotations, int(flip)))
            monkeypatch.setattr(torch, "randint", lambda *args, **kwargs: torch.tensor([next(choices)]))
            bx, bp, bm, bo = train_model.augment_batch(
                x, policy.flatten(1), mask.flatten(1), ownership=ownership.flatten(1),
            )
            assert torch.equal(bx[:, 0].flatten(1), bo)
            assert torch.equal(bp.bool(), bm)
            for batch, (row, col, number, label) in enumerate(markers):
                for _ in range(rotations):
                    row, col = 8 - col, row
                if flip:
                    col = 8 - col
                cell = row * 9 + col
                assert bo[batch, cell].item() == label
                assert bp[batch, cell * 9 + number].item() == 1.0
                assert torch.count_nonzero(bo[batch]).item() == 1
                assert torch.count_nonzero(bm[batch]).item() == 1

    choices = iter((0, 0))
    _, _, _, no_ownership = train_model.augment_batch(x, policy.flatten(1), mask.flatten(1))
    assert no_ownership is None
