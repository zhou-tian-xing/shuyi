#!/usr/bin/env python3
"""Tests for the vendored-KataGo port (numerith game constants).

Run with `python training/tests/test_katago_port.py` or pytest.  The checks are:

1. The policy head really emits one logit per (cell, number) and its flat index
   is cell*9 + number-1 - the same convention the C++ engine and the data use.
2. The per-cell mask reaches all 9 actions of a masked cell.
3. `apply_symmetry_policy` rotates cells and leaves the number alone, for all
   eight symmetries.
4. Feature planes/globals: plane 0 is the all-ones mask the trainer needs.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KATAGO_ROOT = os.path.join(os.path.dirname(HERE), "katago")
if KATAGO_ROOT not in sys.path:
    sys.path.insert(0, KATAGO_ROOT)

import torch  # noqa: E402

from katago.train import modelconfigs  # noqa: E402
from katago.train import data_processing_pytorch as dp  # noqa: E402
from katago.train.model_pytorch import Model  # noqa: E402
from numerith import features as nf  # noqa: E402
from numerith import spec  # noqa: E402


def _config(name="b6c96"):
    return modelconfigs.numerith_config(name)


def _batch(n=3, seed=0):
    gen = torch.Generator().manual_seed(seed)
    planes = (torch.rand(n, spec.NUM_BIN_FEATURES, spec.POS_LEN, spec.POS_LEN,
                         generator=gen) > 0.6).float()
    planes[:, nf.PLANE_ON_BOARD, :, :] = 1.0          # on-board mask, always 1
    globals_ = torch.randn(n, spec.NUM_GLOBAL_FEATURES, generator=gen)
    return planes, globals_


def test_policy_flat_index_convention():
    """The reshape in PolicyHead.forward must give index cell*ppc + number-1."""
    ppc = spec.POLICY_PER_CELL
    c, h, w, n = 2, 9, 9, 1
    # channel-and-action tagged tensor: value = c*10000 + action*100 + cell
    outp = torch.zeros(n, c * ppc, h, w)
    for ch in range(c):
        for k in range(ppc):
            for cell in range(h * w):
                outp[0, ch * ppc + k, cell // w, cell % w] = ch * 10000 + k * 100 + cell
    flat = (outp.view(n, c, ppc, h * w).transpose(2, 3).reshape(n, c, h * w * ppc))
    for ch in range(c):
        for cell in range(h * w):
            for k in range(ppc):
                idx = cell * ppc + k
                assert flat[0, ch, idx].item() == ch * 10000 + k * 100 + cell, (ch, cell, k)


def test_model_heads_have_expected_shapes():
    torch.manual_seed(0)
    config = _config()
    model = Model(config, spec.POS_LEN)
    model.eval()
    planes, globals_ = _batch(3)
    with torch.no_grad():
        out = model(planes, globals_)
    # postprocess returns one entry per head group (a single group for this model)
    post = model.postprocess_output(out)[0]
    policy, value, td_value, td_score, ownership, scoring, futurepos, seki, \
        scoremean, scorestdev, lead, vartime, stderr_value, stderr_score, belief = post

    n = planes.shape[0]
    assert policy.shape == (n, 6, spec.POLICY_LEN), policy.shape
    assert value.shape == (n, 3), value.shape
    assert td_value.shape == (n, 3, 3), td_value.shape
    assert td_score.shape == (n, 3), td_score.shape
    assert ownership.shape == (n, 1, 9, 9), ownership.shape
    assert scoring.shape == (n, 1, 9, 9), scoring.shape
    assert futurepos.shape == (n, 2, 9, 9), futurepos.shape
    assert seki.shape == (n, 4, 9, 9), seki.shape
    for name, t in (("scoremean", scoremean), ("scorestdev", scorestdev),
                    ("lead", lead), ("vartime", vartime),
                    ("stderr_value", stderr_value), ("stderr_score", stderr_score)):
        assert t.shape == (n,), (name, t.shape)
    assert belief.shape == (n, spec.SCOREBELIEF_LEN), belief.shape
    assert torch.isfinite(policy).all() and torch.isfinite(belief).all()


def test_per_cell_mask_masks_all_actions_of_that_cell():
    torch.manual_seed(0)
    model = Model(_config(), spec.POS_LEN)
    model.eval()
    planes, globals_ = _batch(1)
    # take one cell off the board; the head must push all 9 of its logits down
    dead = 40
    planes[:, nf.PLANE_ON_BOARD, dead // 9, dead % 9] = 0.0
    with torch.no_grad():
        out = model(planes, globals_)
    policy = model.postprocess_output(out)[0][0][0, 0]
    per_cell = policy[:spec.NUM_CELLS * spec.POLICY_PER_CELL].view(spec.NUM_CELLS, spec.POLICY_PER_CELL)
    assert (per_cell[dead] < -1000).all(), per_cell[dead]
    alive = [c for c in range(spec.NUM_CELLS) if c != dead]
    assert (per_cell[alive] > -1000).all()


def _symmetry_source(symm, y, x, pos_len=spec.POS_LEN):
    """Where apply_symmetry reads from for output cell (y, x).

    Mirrors the formulas in data_processing_pytorch.apply_symmetry, which are
    written as output-index transforms (out[y,x] = tensor[src]).
    """
    n = pos_len - 1
    return {
        0: (y, x),
        1: (x, n - y),
        2: (n - y, n - x),
        3: (n - x, y),
        4: (x, y),
        5: (y, n - x),
        6: (n - x, n - y),
        7: (n - y, x),
    }[symm]


def test_symmetry_policy_rotates_cells_keeps_number():
    ppc = spec.POLICY_PER_CELL
    marks = ((13, 3), (70, 9), (0, 1))
    for symm in range(8):
        target = torch.zeros(1, 2, spec.POLICY_LEN)
        for cell, number in marks:
            target[0, 0, cell * ppc + number - 1] = 1.0
            target[0, 1, cell * ppc + number - 1] = 0.5
        target[0, 0, -1] = 2.0      # pass slot must survive untouched
        out = dp.apply_symmetry_policy(target, symm, spec.POS_LEN, ppc)
        assert torch.allclose(out[:, :, -1], target[:, :, -1])

        src = target[0, 0, :-1].view(spec.NUM_CELLS, ppc)     # [cell, number]
        dst = out[0, 0, :-1].view(spec.NUM_CELLS, ppc)
        for cell in range(spec.NUM_CELLS):
            y, x = divmod(cell, spec.POS_LEN)
            sy, sx = _symmetry_source(symm, y, x)
            assert torch.equal(dst[cell], src[sy * spec.POS_LEN + sx]), (symm, cell)
        assert dst.sum().item() == 3.0


def test_features_plane_zero_is_the_mask():
    side = np.array([0, 1])
    board = np.zeros((2, spec.NUM_CELLS), dtype=np.int64)
    board[0, 0] = 3      # Red 3 at a1
    board[1, 0] = 3      # Red 3 at a1, Black to move
    board[1, 1] = -5     # Black 5 at b1
    hand = np.zeros((2, 18), dtype=np.int64)
    hand[:, 0] = 2       # Red has two 1s left
    hand[1, 9 + 4] = 1   # Black has one 5 left
    planes, g = nf.encode(side, board, hand, 0.5)

    assert planes.shape == (2, spec.NUM_BIN_FEATURES, spec.NUM_CELLS)
    assert g.shape == (2, spec.NUM_GLOBAL_FEATURES)
    assert (planes[:, nf.PLANE_ON_BOARD] == 1.0).all()
    # Red to move: its own stone is on the mover plane, Black's is not
    assert planes[0, nf.PLANE_MOVER_BASE + 2, 0] == 1.0
    assert planes[0, nf.PLANE_OPPONENT_BASE + 2, 0] == 0.0
    # Black to move: same stone is now an opponent stone, and its own 5 is the mover's
    assert planes[1, nf.PLANE_MOVER_BASE + 2, 0] == 0.0
    assert planes[1, nf.PLANE_OPPONENT_BASE + 2, 0] == 1.0
    assert planes[1, nf.PLANE_MOVER_BASE + 4, 1] == 1.0
    assert planes[0, nf.PLANE_EMPTY, 0] == 0.0
    assert planes[0, nf.PLANE_EMPTY, 2] == 1.0
    assert g[0, 0] == np.float32(0.05)          # A/10
    assert g[0, 1] == np.float32(2.0 / 3.0)     # mover's remaining 1s /3
    assert g[1, 10 + 4] == np.float32(1.0 / 3.0)

    # packing round-trip (this is the on-disk form the trainer unpacks)
    packed = nf.pack_planes(planes)
    assert packed.shape == (2, spec.NUM_BIN_FEATURES, (spec.NUM_CELLS + 7) // 8)
    back = nf.unpack_planes(packed)
    assert np.array_equal(back, planes.reshape(2, spec.NUM_BIN_FEATURES, 9, 9))


def test_upstream_go_model_is_unchanged():
    """Regression guard: the vendored edits must not touch a Go-shaped config."""
    torch.manual_seed(0)
    config = dict(modelconfigs.base_config_of_name["b6c96"])
    assert modelconfigs.get_policy_per_cell(config) == 1
    assert modelconfigs.get_policy_len(config, 19) == 19 * 19 + 1
    model = Model(config, 19)
    model.eval()
    planes = torch.zeros(1, spec.NUM_BIN_FEATURES, 19, 19)
    planes[:, 0] = 1.0
    with torch.no_grad():
        out = model(planes, torch.zeros(1, spec.NUM_GLOBAL_FEATURES))
    post = model.postprocess_output(out)[0]
    assert post[0].shape == (1, 6, 19 * 19 + 1), post[0].shape
    assert post[14].shape == (1, 2 * (19 * 19 + spec.EXTRA_SCORE_DISTR_RADIUS))

    # policy symmetry with the default per-cell count keeps the upstream behaviour
    target = torch.randn(2, 6, 19 * 19 + 1)
    for symm in range(8):
        ours = dp.apply_symmetry_policy(target, symm, 19, 1)
        upstream = torch.cat((
            dp.apply_symmetry(target[:, :, :-1].view(2, 6, 19, 19), symm).reshape(2, 6, 19 * 19),
            target[:, :, -1:],
        ), dim=2)
        assert torch.allclose(ours, upstream)


def _train_resnet():
    training_dir = os.path.dirname(HERE)
    if training_dir not in sys.path:
        sys.path.insert(0, training_dir)
    import train_resnet
    return train_resnet


def _synthetic_shard(n=2):
    """A SYSELF4-shaped structured array, same dtype train_resnet reads."""
    dtype = _train_resnet().V4_DTYPE
    data = np.zeros(n, dtype=dtype)
    rng = np.random.default_rng(7)
    for i in range(n):
        data["side"][i] = i % 2
        # a couple of stones each, no overlap
        data["board"][i, 0] = 3 if i % 2 == 0 else -3
        data["board"][i, 40] = -7 if i % 2 == 0 else 7
        data["hand"][i, :9] = 2
        data["hand"][i, 9:] = 3
        target = rng.random(spec.NUM_CELLS * spec.POLICY_PER_CELL).astype(np.float32)
        target[5 * spec.POLICY_PER_CELL + 2] = 9.0        # clear argmax at cell 5, number 3
        data["policy"][i] = target / target.sum()
        data["value"][i] = 1.0 if i % 2 == 0 else 0.5
        data["ply"][i] = 10 + i
        data["score"][i] = 4 if i % 2 == 0 else -2
        data["game"][i] = i
    return data


def test_shard_to_npz_and_loader_roundtrip():
    import tempfile

    from katago.train import data_processing_pytorch as dp
    from numerith import to_npz

    data = _synthetic_shard(2)
    arrays = to_npz.build_arrays(data, a=0.5)

    assert arrays["binaryInputNCHWPacked"].dtype == np.uint8
    assert arrays["binaryInputNCHWPacked"].shape == (2, spec.NUM_BIN_FEATURES, (spec.NUM_CELLS + 7) // 8)
    assert arrays["globalInputNC"].shape == (2, spec.NUM_GLOBAL_FEATURES)
    assert arrays["policyTargetsNCMove"].shape == (2, 2, spec.POLICY_LEN)
    assert arrays["globalTargetsNC"].shape == (2, spec.NUM_GLOBAL_TARGETS)
    assert arrays["scoreDistrN"].shape == (2, spec.SCOREBELIEF_LEN)
    assert arrays["valueTargetsNCHW"].shape == (2, spec.NUM_VALUE_TARGET_CHANNELS, spec.POS_LEN, spec.POS_LEN)

    # policy target survives with the flat index convention
    flat = arrays["policyTargetsNCMove"][0, 0, :-1]
    assert int(np.argmax(flat)) == 5 * spec.POLICY_PER_CELL + 2
    assert abs(float(flat.sum()) - 1.0) < 1e-5
    # score belief is one-hot at score + mid
    assert arrays["scoreDistrN"][0, 4 + spec.SCOREBELIEF_MID] == spec.SCORE_DISTR_SCALE
    # main value target is the final result, and its weight is 1
    assert arrays["globalTargetsNC"][0, spec.GT_VALUE_MAIN] == 1.0
    assert arrays["globalTargetsNC"][0, spec.GT_VALUE_MAIN + 1] == 0.0
    assert arrays["globalTargetsNC"][0, spec.GT_WEIGHT_VALUE] == 0.0
    assert arrays["globalTargetsNC"][1, spec.GT_VALUE_MAIN] == 0.5    # a draw

    with tempfile.TemporaryDirectory() as tmp:
        path = to_npz.write_npz(os.path.join(tmp, "shard.npz"), arrays)
        config = _config()
        batch_size = 2
        batches = list(dp.read_npz_training_data(
            [path], batch_size=batch_size, world_size=1, rank=0, pos_len=spec.POS_LEN,
            device=torch.device("cpu"), randomize_symmetries=False, include_meta=False,
            model_config=config, prefetch_depth=1,
        ))
        assert len(batches) == 1, len(batches)
        batch = batches[0]

    assert batch["binaryInputNCHW"].shape == (batch_size, spec.NUM_BIN_FEATURES, spec.POS_LEN, spec.POS_LEN)
    assert float(batch["binaryInputNCHW"][:, nf.PLANE_ON_BOARD].min()) == 1.0

    model = Model(config, spec.POS_LEN)
    model.eval()
    with torch.no_grad():
        out = model(batch["binaryInputNCHW"], batch["globalInputNC"])
        policy_logits = model.postprocess_output(out)[0][0]

    # the policy loss is a plain masked cross entropy over the 730-wide axis
    mask = batch["binaryInputNCHW"][:, 0, :, :].reshape(batch_size, -1)
    mask = mask.repeat_interleave(spec.POLICY_PER_CELL, dim=1)
    mask = torch.cat((mask, torch.ones(batch_size, 1)), dim=1)
    logits = policy_logits[:, 0, :].masked_fill(mask == 0, -1e4)
    logp = torch.log_softmax(logits, dim=1)
    target = batch["policyTargetsNCMove"][:, 0, :].float()
    target = target / target.sum(dim=1, keepdim=True)
    loss = -(target * logp).sum(dim=1).mean()
    assert torch.isfinite(loss) and float(loss) > 0.0
    # the target lives on the same 730-wide axis as the logits: zero logits give
    # exactly ln(730), and all of the mass must be inside it
    row_sums = target[:, :spec.NUM_CELLS * spec.POLICY_PER_CELL].sum(dim=1)
    assert float((row_sums - 1.0).abs().max()) < 1e-5, row_sums
    assert float(target[:, -1].abs().sum()) == 0.0
    uniform = -(target * torch.log_softmax(torch.zeros_like(logits), dim=1)).sum(dim=1).mean()
    assert abs(float(uniform) - float(np.log(spec.POLICY_LEN))) < 1e-4


def _write_syself4(path, data, ruleset=2, version=4):
    """Write the on-disk SYSELF4 layout that train_resnet._read_shard parses."""
    import struct
    with open(path, "wb") as f:
        f.write(b"SYSELF4\x00")
        f.write(struct.pack("<II", version, len(data)))
        f.write(struct.pack("<B", ruleset))
        f.write(b"\x00\x00\x00")
        f.write(data.tobytes())


def test_cli_converts_a_real_shard_to_npz():
    """The CLI path: .dat on disk -> npz -> upstream loader -> model."""
    import tempfile

    from katago.train import data_processing_pytorch as dp
    from numerith import to_npz

    data = _synthetic_shard(4)
    with tempfile.TemporaryDirectory() as tmp:
        shard = os.path.join(tmp, "gen_000.dat")
        _write_syself4(shard, data, ruleset=2)
        out = os.path.join(tmp, "shard.npz")
        manifest = os.path.join(tmp, "train.json")
        assert to_npz.main(["--data", shard, "--out", out, "--a", "0.5",
                            "--manifest", manifest]) == 0
        assert os.path.exists(out)
        # train.py reads the row count next to every shard and the window from train.json
        with open(os.path.splitext(out)[0] + ".json", encoding="utf-8") as f:
            assert json.load(f) == {"num_rows": 4}
        with open(manifest, encoding="utf-8") as f:
            assert json.load(f) == {"range": [0, 4]}

        batches = list(dp.read_npz_training_data(
            [out], batch_size=4, world_size=1, rank=0, pos_len=spec.POS_LEN,
            device=torch.device("cpu"), randomize_symmetries=True, include_meta=False,
            model_config=_config(), prefetch_depth=1,
        ))
        assert len(batches) == 1
        batch = batches[0]
        # symmetries are on here, so only invariants may be asserted
        assert batch["policyTargetsNCMove"].shape == (4, 2, spec.POLICY_LEN)
        row_sums = batch["policyTargetsNCMove"][:, 0, :].sum(dim=1)
        assert float((row_sums - 1.0).abs().max()) < 1e-5


def test_onnx_export_matches_pytorch():
    """The inference contract: ONNX Runtime must reproduce all 15 heads."""
    import tempfile

    from numerith import export_onnx

    model, _config = export_onnx.build_model("b4c32-9num")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "model.onnx")
        export_onnx.export(model, path)
        assert os.path.getsize(path) > 0
        # batch 2 on a graph traced at batch 1: the batch axis must be dynamic
        worst = export_onnx.check_parity(model, path, batch=2)
    assert worst < 1e-4, worst


def test_dataset_dir_layout_and_game_level_split():
    """--dataset-dir must produce exactly what train.py -datadir expects."""
    import tempfile

    from katago.train import data_processing_pytorch as dp
    from numerith import to_npz

    # 40 rows, 40 games: one row per game, so a 25% split must move exactly 10 rows
    data = _synthetic_shard(40)
    with tempfile.TemporaryDirectory() as tmp:
        shard = os.path.join(tmp, "gen.dat")
        _write_syself4(shard, data)
        dataset = os.path.join(tmp, "dataset")
        assert to_npz.main(["--data", shard, "--dataset-dir", dataset,
                            "--rows-per-file", "16", "--val-fraction", "0.25"]) == 0
        with open(os.path.join(dataset, "train.json"), encoding="utf-8") as f:
            assert json.load(f) == {"range": [0, 30]}
        counts = {}
        for split in ("train", "val"):
            with open(os.path.join(dataset, split, "index.json"), encoding="utf-8") as f:
                files = json.load(f)["files"]
            counts[split] = sum(f["num_rows"] for f in files)
        assert counts == {"train": 30, "val": 10}, counts

        # the trainer's own loader must accept the val directory
        batches = list(dp.read_npz_training_data(
            [os.path.join(dataset, "val", "data_00000.npz")], batch_size=2, world_size=1, rank=0,
            pos_len=spec.POS_LEN, device=torch.device("cpu"), randomize_symmetries=False,
            include_meta=False, model_config=_config(), prefetch_depth=1,
        ))
        assert batches


def _synthetic_shard_v5(root_values, outcome, score, game=0, start_ply=0):
    """A v5 shard with one game whose per-turn search values are known."""
    base = _synthetic_shard(len(root_values))
    dtype = np.dtype(base.dtype.descr + [("rootValue", "<f4")])
    data = np.zeros(len(root_values), dtype=dtype)
    for name in base.dtype.names:
        data[name] = base[name]
    data["rootValue"] = np.asarray(root_values, dtype=np.float32)
    data["value"] = np.float32(outcome)
    data["score"] = np.int8(score)
    data["game"] = np.uint32(game)
    data["ply"] = (start_ply + np.arange(len(root_values))).astype(np.uint8)
    return data


def test_horizon_targets_follow_the_kata_go_recursion():
    """v5 root values must produce KataGo's short-horizon value targets."""
    from numerith import spec, to_npz

    root = [0.8, 0.65, 0.3]
    outcome = 1.0
    data = _synthetic_shard_v5(root, outcome, score=7)
    arrays = to_npz.build_arrays(data, a=0.5)
    gt = arrays["globalTargetsNC"]

    # the three horizon heads are on (weight 1) once root values exist
    assert np.allclose(gt[:, spec.GT_WEIGHT_TD], 0.0)

    for slot, lam in enumerate(to_npz.HORIZON_LAMBDAS):
        acc = outcome
        for row in reversed(range(len(root))):
            acc = lam * root[row] + (1.0 - lam) * acc
            base = spec.GT_TD_START + 4 * slot
            assert abs(float(gt[row, base + 0]) - acc) < 1e-5, (slot, row)
            assert abs(float(gt[row, base + 1]) - (1.0 - acc)) < 1e-5
            assert float(gt[row, base + 2]) == 0.0          # no draws in this game
            assert abs(float(gt[row, base + 3]) - 7.0) < 1e-6  # score channel
    # the main value target is still the final outcome
    assert np.allclose(gt[:, spec.GT_VALUE_MAIN], outcome)
    assert np.allclose(gt[:, spec.GT_WEIGHT_VALUE], 0.0)


def test_v4_shard_keeps_horizon_heads_off():
    """Without root values the horizon heads must stay at weight 0, not learn noise."""
    from numerith import spec, to_npz

    data = _synthetic_shard(4)
    gt = to_npz.build_arrays(data, a=0.5)["globalTargetsNC"]
    assert np.allclose(gt[:, spec.GT_WEIGHT_TD], 1.0)
    assert np.allclose(gt[:, spec.GT_TD_START:spec.GT_TD_START + 12], 0.0)



def test_duplicate_rows_share_one_horizon_target():
    """Surprise weighting can write a position twice; the horizon target belongs
    to the position, so both copies must come out identical and must not fold the
    same value into the recursion twice."""
    from numerith import spec, to_npz

    root = [0.8, 0.65, 0.3]
    data = _synthetic_shard_v5(root, outcome=1.0, score=7)
    single = to_npz.build_arrays(data, a=0.5)["globalTargetsNC"]

    # duplicate the middle position, as the surprise pass would
    dup = np.concatenate([data[:2], data[1:2], data[2:]])
    doubled = to_npz.build_arrays(dup, a=0.5)["globalTargetsNC"]

    span = slice(spec.GT_TD_START, spec.GT_TD_START + 12)
    assert np.allclose(doubled[0, span], single[0, span])      # first turn
    assert np.allclose(doubled[1, span], single[1, span])      # the duplicate
    assert np.allclose(doubled[2, span], single[1, span])      # its twin
    assert np.allclose(doubled[3, span], single[2, span])      # last turn


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
