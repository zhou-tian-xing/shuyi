#!/usr/bin/env python3
"""The v5 trunk must keep the shape the cost model was computed for.

The architecture was chosen against a measured number: a layer costs about 5%
of self-play throughput, so 60 layers is ~2.6x the shipping trunk's 21.  A
block added here or a head widened there silently moves that ratio, and the
first place it would show up is a paid window that produces half the
generations it was budgeted for.  These tests pin the count, the parameter
budget and the output contract.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import arch_nbtft as arch  # noqa: E402


def small():
    """One block of each kind: the same code path at a test-sized cost."""
    return arch.NbtftNet(channels=32, mid=16, trunk=("nbt", "tf", "nbt"), heads=4)


def test_move_ownership_difference_to_global_input(tmp_path):
    shape = dict(channels=32, mid=16, trunk=("nbt", "tf"), heads=4, wide_heads=True)
    legacy = arch.NbtftNet(**shape, input_planes=42).eval()
    old_path = tmp_path / "broadcast.bin"
    arch.save_v5(legacy, old_path)
    model = arch.NbtftNet(**shape, input_planes=41, globals_=25)
    arch.load_v5(old_path, model)
    spatial = torch.randn(2, 41, 9, 9)
    globals_ = torch.randn(2, 25)
    old_spatial = torch.cat((spatial, torch.zeros_like(spatial[:, :1])), dim=1)
    with torch.no_grad():
        expected = legacy(old_spatial, globals_[:, :24])
        for actual, target in zip(model(spatial, globals_), expected):
            torch.testing.assert_close(actual, target, atol=1e-5, rtol=1e-5)
        model.value_head.fc1.weight[:, -1].fill_(0.1)
    path = tmp_path / "global.bin"
    arch.save_v5(model, path)
    loaded = arch.load_v5(path)
    with torch.no_grad():
        for actual, target in zip(loaded(spatial, globals_), model(spatial, globals_)):
            torch.testing.assert_close(actual, target)


def test_nested_transformer_format_and_gradients(tmp_path):
    net = arch.fixed_scale_init(arch.NbtftNet(channels=768, mid=256,
                                trunk=arch.NESTED_TF_TRUNK, heads=8,
                                input_planes=40, wide_heads=True)).eval()
    assert len(net.blocks) == 8
    assert sum(len(b.layers) for b in net.blocks) == 24
    assert net.value_head.fc1.in_features == 1048
    x, g = torch.randn(1, 40, 9, 9), torch.randn(1, 24)
    outputs = net(x, g)
    assert [tuple(y.shape) for y in outputs] == [(1, 729), (1,), (1,), (1, 3, 9, 9)]
    sum(y.square().mean() for y in outputs).backward()
    for name, parameter in net.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        assert torch.any(parameter.grad != 0), name
    path = tmp_path / "nested.bin"
    arch.save_v5(net, path)
    with torch.no_grad():
        for actual, expected in zip(arch.load_v5(path)(x, g), outputs):
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_wide_heads_round_trip_and_warm_start(tmp_path):
    net = arch.NbtftNet(channels=512, mid=256, trunk=arch.WIDE_TRUNK,
                       input_planes=40, wide_heads=True).eval()
    assert net.trunk.count("nbt2") == 12
    assert [i for i, block in enumerate(net.trunk, 1) if block == "tf"] == [5, 10, 14]
    assert net.policy_head.cell.out_channels == 128
    assert net.value_head.fc1.in_features == net.value_head.score_fc1.in_features == 792
    assert net.value_head.fc1.out_features == net.value_head.score_fc1.out_features == 512
    assert 25_200_000 <= sum(p.numel() for p in net.parameters()) < 25_300_000
    x, g = torch.randn(1, 40, 9, 9), torch.randn(1, 24)
    expected = net(x, g)
    assert [tuple(t.shape) for t in expected] == [(1, 729), (1,), (1,), (1, 3, 9, 9)]
    sum(t.square().mean() for t in expected).backward()
    for name, p in net.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and torch.any(p.grad != 0), name
    model = tmp_path / "wide.bin"
    arch.save_v5(net, model)
    warmed = arch.NbtftNet(channels=512, mid=256, trunk=arch.WIDE_TRUNK,
                          input_planes=40, wide_heads=True)
    with torch.no_grad():
        for loaded in (arch.load_v5(model), arch.load_v5(model, warmed)):
            for a, b in zip(loaded(x, g), expected):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_wide_search_heads_round_trip_with_absolute_balance(tmp_path):
    net = arch.NbtftNet(channels=32, mid=16, trunk=("nbt2", "tf", "nbt2"), heads=4,
                        input_planes=42, globals_=25, wide_heads=True).eval()
    net.value_head.enable_search_value(with_error=True)
    x, g = torch.randn(2, 42, 9, 9), torch.randn(2, 25)
    with torch.no_grad():
        expected = net(x, g)
    assert len(expected) == 6
    path = tmp_path / "wide-search.bin"
    arch.save_v5(net, path)
    assert int.from_bytes(path.read_bytes()[8:12], "little") == arch.WIDE_SEARCH_ERROR_VERSION
    loaded = arch.load_v5(path)
    assert not loaded.nested_transformer
    assert loaded.value_head.search_value_head is not None
    assert loaded.value_head.search_error_head is not None
    with torch.no_grad():
        for actual, target in zip(loaded(x, g), expected):
            torch.testing.assert_close(actual, target, atol=1e-5, rtol=1e-5)


def test_production_shape_costs_what_was_budgeted():
    net = arch.NbtftNet()
    params = sum(p.numel() for p in net.parameters())
    assert 2.7e6 < params < 3.1e6, f"{params} parameters, the shape was sized at 2.90M"
    # 49 against 21 for the shipping trunk, which is the ~2.4x throughput
    # assumption.  The budget is 52; a block added without re-running the bench
    # is how a window quietly halves its generations.
    assert arch.layer_count(net) <= 52, arch.layer_count(net)
    macs = arch.macs_per_eval(net)
    assert 200e6 < macs < 280e6, f"{macs} MAC per evaluation"


def test_wide_a_and_nested_b_mac_estimates_include_fused_attention():
    a = arch.NbtftNet(channels=512, mid=256, trunk=arch.WIDE_TRUNK, heads=8,
                      input_planes=42, globals_=25, wide_heads=True).eval()
    b = arch.NbtftNet(channels=768, mid=256, trunk=arch.NESTED_TF_TRUNK, heads=8,
                      input_planes=41, globals_=25, wide_heads=True).eval()
    a_macs = arch.macs_per_eval(a)
    b_macs = arch.macs_per_eval(b)
    assert 1.98e9 < a_macs < 2.01e9, a_macs
    assert 2.07e9 < b_macs < 2.10e9, b_macs
    assert b_macs > a_macs


def test_forward_matches_the_trainer_contract():
    net = small().eval()
    with torch.no_grad():
        logits, value, score, ownership = net(torch.zeros(3, arch.PLANES, 9, 9),
                                              torch.zeros(3, arch.GLOBALS))
    assert logits.shape == (3, arch.POLICY)
    assert value.shape == (3,) and score.shape == (3,)
    assert torch.all((value > 0) & (value < 1))
    assert torch.all(score.abs() <= 1.0)
    # One distribution over OWN_CLASSES per cell: the per-cell dense target.
    assert ownership.shape == (3, arch.OWN_CLASSES, 9, 9)


def test_the_score_head_rides_on_the_shared_value_hidden_layer():
    net = small()
    assert net.value_head.out.in_features == net.value_head.score.in_features
    # One mean-pooled number per value channel, then the globals: the head is
    # KataGo's shape, and a second pool would be a different architecture.
    assert not hasattr(net.value_head, "zn")
    assert net.value_head.fc1.in_features == \
        arch.VALUE_CHANNELS + arch.GLOBALS


def test_relative_bias_indexes_row_and_column_offsets():
    index_r, index_c = arch.relative_bias_index(9, 9)
    # Token i is (i // 9, i % 9); entry [i * 81 + j] is the offset for pair (i, j).
    assert int(index_r[0]) == 8                   # (0,0): dr = 0 -> offset h-1
    assert int(index_c[8 * 81 + 0]) == 16         # col 8 vs col 0: dc = +8
    assert int(index_c[0 * 81 + 8]) == 0          # col 0 vs col 8: dc = -8
    assert int(index_r[80 * 81 + 0]) == 16        # row 8 vs row 0: dr = +8
    assert index_r.numel() == index_c.numel() == 81 * 81


def test_attention_block_gathers_a_bias_of_the_right_shape():
    block = arch.AttentionBlock(32, heads=4).eval()
    with torch.no_grad():
        out = block(torch.zeros(2, 32, 9, 9))
    assert out.shape == (2, 32, 9, 9)
    assert block.bias.shape == (4, 17, 17)
    assert block.index_r.numel() == 81 * 81


def test_every_parameter_gets_a_gradient():
    """A head that is built but never called is the classic silent dud."""
    net = small()
    logits, value, score, ownership = net(torch.randn(2, arch.PLANES, 9, 9),
                                          torch.randn(2, arch.GLOBALS))
    (logits.sum() + value.sum() + score.sum() + ownership.sum()).backward()
    missing = [name for name, p in net.named_parameters() if p.grad is None]
    assert not missing, f"no gradient: {missing}"


def test_globals_reach_the_trunk_and_not_only_the_heads():
    net = small().eval()
    x = torch.zeros(2, arch.PLANES, 9, 9)
    with torch.no_grad():
        first = net.trunk_features(x, torch.zeros(2, arch.GLOBALS))
        second = net.trunk_features(x, torch.ones(2, arch.GLOBALS) * 3)
    assert not torch.allclose(first, second)


def test_fixed_scale_init_keeps_the_trunk_off_the_rails():
    """Without BatchNorm this is the only thing holding the activation scale.

    Too small and the residual branches sum to noise; too large and Mish
    saturates.  A factor-of-ten band is loose enough not to be a tuning knob
    and tight enough to catch an init that was silently skipped.

    Train mode on purpose: the two head BNs start with running_mean=0,
    running_var=1, so in eval mode they are the identity on a vector whose
    real scale is whatever the trunk produced.  What has to be right at step 0
    is the state the trainer starts in, and that is the batch-statistic path.
    """
    net = arch.fixed_scale_init(arch.NbtftNet())
    x = torch.randn(8, arch.PLANES, 9, 9)
    g = torch.randn(8, arch.GLOBALS)
    h = net.trunk_features(x, g)
    with torch.no_grad():
        logits, value, score, _ownership = net(x, g)
    assert torch.isfinite(h).all() and torch.isfinite(logits).all()
    std = float(h.detach().std())
    # Measured across seeds: 1.5 after the stem (the globals add most of it),
    # then ~+0.2 per block, ending near 2.8.  The invariant is that depth does
    # not compound, so the ratio matters more than the absolute band.
    assert 0.5 < std < 4.0, f"trunk activation std {std}"
    with torch.no_grad():
        stem = torch.nn.functional.mish(net.stem_bn(net.stem_conv(x)))
        start = float((stem + net.stem_global(g)[:, :, None, None]).std())
    assert std < 3.0 * start, f"activation grew {std / start:.1f}x over 6 blocks"
    # A fresh net knows nothing: value near 0.5, policy near uniform, no score.
    assert torch.all((value > 0.35) & (value < 0.65)), value
    assert float(logits.std()) < 1.0, "fresh policy is not near uniform"
    assert float(score.abs().mean()) < 0.3, score


def test_the_file_round_trips_through_save_and_load(tmp_path):
    """The engine reads this file, so a lossy writer is a silent behaviour change.

    BatchNorm is the interesting part: the file stores the folded affine, so the
    loader has to rebuild running stats that reproduce it exactly.  Anything
    other than bit-equality here means the engine and the trainer are playing
    different networks.
    """
    torch.manual_seed(11)
    net = arch.fixed_scale_init(arch.NbtftNet()).eval()
    path = tmp_path / "v5.bin"
    arch.save_v5(net, path)
    assert path.stat().st_size > 1_000_000
    back = arch.load_v5(path)
    assert back.channels == net.channels and back.mid == net.mid
    assert tuple(back.trunk) == tuple(net.trunk)
    x = torch.randn(2, arch.PLANES, 9, 9)
    g = torch.randn(2, arch.GLOBALS)
    with torch.no_grad():
        before = net(x, g)
        after = back(x, g)
    for expected, actual in zip(before, after):
        assert torch.equal(expected, actual), float((expected - actual).abs().max())


def test_the_file_records_the_head_count(tmp_path):
    """Heads are not derivable from the rest of the header, so they are stored."""
    net = small()   # 4 heads at 32 channels
    path = tmp_path / "v5.bin"
    arch.save_v5(net, path)
    assert arch.load_v5(path).heads == 4


def test_legacy_weights_warm_start_the_control_model(tmp_path):
    model = arch.NbtftNet(channels=32, mid=16, trunk=("nbt", "tf", "nbt"), heads=4,
                         input_planes=40).eval()
    legacy = arch.NbtftNet(channels=model.channels, mid=model.mid, trunk=model.trunk,
                           heads=model.heads, ownership_classes=arch.LEGACY_OWN_CLASSES).eval()
    path = arch.save_v5(legacy, tmp_path / "legacy.bin")
    original = {name: param.clone() for name, param in model.ownership_head.state_dict().items()}
    arch.load_v5(path, model)
    assert arch.load_v5(path).ownership_head.conv.out_channels == 19
    for name, param in model.ownership_head.state_dict().items():
        assert torch.equal(param, original[name])
    assert torch.count_nonzero(model.stem_conv.weight[:, 37:]) == 0
    x = torch.randn(2, 40, 9, 9)
    g = torch.randn(2, arch.GLOBALS)
    with torch.inference_mode():
        for before, after in zip(legacy(x[:, :37], g)[:3], model(x, g)[:3]):
            torch.testing.assert_close(before, after)
        model.stem_conv.weight[:, 37:].normal_(0, 0.01)
    new_path = arch.save_v5(model, tmp_path / "control.bin")
    assert new_path.stat().st_size - path.stat().st_size == 3 * 25 * model.channels * 4
    restored = arch.load_v5(new_path)
    assert restored.ownership_head.conv.out_channels == 3
    assert torch.equal(restored.stem_conv.weight, model.stem_conv.weight)
