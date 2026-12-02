"""A warm start must not destroy the BatchNorm fold it was loaded from.

save_v5 folds BatchNorm into (weight, bias) and resets the running stats to
(0, 1-eps); load_v5 restores exactly that.  In eval mode the fold is reproduced
and nothing else happens.  model.train() is what breaks it: the layer then
normalises by the *batch* statistics while weight already carries 1/sigma, and
it overwrites the running stats with the statistics of that broken forward.

These tests pin both halves of the story: the training loop's fix keeps the fold,
and without the fix a single step visibly moves the stats that define it.
"""

import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import arch_nbtft  # noqa: E402
from train_resnet import keep_bn_folded  # noqa: E402


def _model():
    torch.manual_seed(7)
    return arch_nbtft.NbtftNet(
        channels=32, mid=32, trunk=["nbt", "tf", "nbt"], heads=2
    )


def _folded_bn(model):
    return [
        m
        for m in model.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
    ]


def _dirty_stats(model):
    """Make the running stats non-trivial, so folding is not the identity."""
    with torch.no_grad():
        for index, module in enumerate(_folded_bn(model)):
            module.running_mean.fill_(0.1 * (index + 1))
            module.running_var.fill_(1.0 + index)


def _one_step(model, step_lr=0.1, freeze=False):
    """Run one optimizer step in train mode, as the training loop does.

    The loop calls model.train() first and then puts BatchNorm back, so the
    order here has to match: freezing before model.train() would be undone by it.
    """
    model.train()
    if freeze:
        keep_bn_folded(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=step_lr)
    batch = torch.randn(4, arch_nbtft.PLANES, 9, 9)
    globals_batch = torch.zeros(4, arch_nbtft.GLOBALS)
    policy, value, score, ownership = model(batch, globals_batch)[:4]
    loss = policy.sum() + value.sum() + score.sum() + ownership.sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def test_a_train_step_moves_the_stats_that_encode_the_fold():
    model = _model()
    _dirty_stats(model)
    before = [m.running_mean.clone() for m in _folded_bn(model)]
    _one_step(model)
    after = [m.running_mean for m in _folded_bn(model)]
    moved = max(float((a - b).abs().max()) for a, b in zip(before, after))
    assert moved > 0, "expected plain model.train() to rewrite the running stats"


def test_keep_bn_folded_holds_the_affine_through_a_step():
    model = _model()
    _dirty_stats(model)
    arch_nbtft.save_v5(model, "/tmp/_freeze_bn_roundtrip.bin")
    loaded = arch_nbtft.load_v5("/tmp/_freeze_bn_roundtrip.bin")
    # load_v5 unfolded the file: weight/bias carry the affine, stats are neutral.
    assert all(bool((m.running_mean == 0).all()) for m in _folded_bn(loaded))
    assert all(
        bool((m.running_var == 1.0 - m.eps).all()) for m in _folded_bn(loaded)
    )

    keep_bn_folded(loaded)
    assert all(not m.training for m in _folded_bn(loaded))

    _one_step(loaded, freeze=True)

    # The stats are the fold: if they move, the deployed model is no longer the
    # one that was trained.
    for module in _folded_bn(loaded):
        assert bool((module.running_mean == 0).all())
        assert bool((module.running_var == 1.0 - module.eps).all())
