#!/usr/bin/env python3
"""Regression tests for the trainable global modulation and v7 value options."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shuyi_nnue.model import ShuyiNnue  # noqa: E402


def make_model(**kw):
    torch.manual_seed(3)
    return ShuyiNnue(codebook="mapping", trunk_blocks=1, trunk_film="post", **kw)


def sample_batch(n=4):
    rng = torch.Generator().manual_seed(7)
    idx = torch.randint(0, 177100, (n, 81), generator=rng)
    g = torch.randn(n, 24, generator=rng)
    return idx, g


def test_modulation_gradients() -> None:
    """The two factors of tanh(mod_h(ctx)) @ mod_w must both leave zero."""
    model = make_model()
    idx, g = sample_batch()
    out = model(idx, g)
    # A policy-only loss is enough: this is the branch that used to be dead.
    loss = out["num"].square().mean()
    loss.backward()
    assert model.mod_h.weight.grad is not None and model.mod_h.weight.grad.abs().max() > 0
    assert model.mod_w.grad is not None and model.mod_w.grad.abs().max() > 0
    before_h = model.mod_h.weight.detach().abs().max().item()
    before_w = model.mod_w.detach().abs().max().item()
    assert before_h > 0 and before_w > 0
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt.step()
    assert model.mod_h.weight.detach().abs().max().item() > 0
    assert model.mod_w.detach().abs().max().item() > 0


def test_value_film_none_ignores_film_but_still_reads_hands() -> None:
    model = make_model(value_film="none")
    idx, g = sample_batch()
    model.eval()
    with torch.no_grad():
        a = model(idx, g)
        # Changing only the policy film must not move the value path when the
        # value is reading the raw trunk features.
        model.film.weight.normal_(std=1.0)
        model.film.bias.normal_(std=1.0)
        b = model(idx, g)
        assert torch.equal(a["score"], b["score"])
        assert torch.equal(a["win"], b["win"])
        assert not torch.allclose(a["cell"], b["cell"])
        # The 18 hand globals stay in the value MLP input, unlike the failed
        # legacy value_no_hands ablation.
        g2 = g.clone()
        g2[:, :18] = 1.0 - g2[:, :18]
        c = model(idx, g2)
        assert not torch.allclose(a["score"], c["score"])
    assert model.value_inputs == 376


def test_value_pool_width_and_finite_output() -> None:
    for value_film in ("shared", "none"):
        model = make_model(value_film=value_film, value_pool=4)
        idx, g = sample_batch()
        out = model(idx, g)
        assert model.policy_inputs == 376
        assert model.value_inputs == 376 + 4 * 32
        assert model.value_pool_q.shape == (4, 32)
        for key in ("score", "win", "cell", "num"):
            assert torch.isfinite(out[key]).all(), key
        assert out["num"].shape == (4, 81, 9)


def test_old_config_does_not_need_new_fields() -> None:
    model = ShuyiNnue(channels=32, trunk_blocks=1, trunk_film="post", codebook="mapping")
    assert model.value_film == "shared" and model.value_pool == 0
    assert model.value_inputs == model.policy_inputs == 376
    assert not hasattr(model, "value_pool_q")


def test_v7_rejects_missing_policy_film() -> None:
    try:
        ShuyiNnue(channels=32, trunk_blocks=1, trunk_film="none", codebook="mapping", value_film="none")
    except ValueError:
        pass
    else:
        raise AssertionError("value_film=none with no policy film should be refused")


def main() -> int:
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print(f"{name:56s} ok")
        except Exception as exc:  # noqa: BLE001 - a standalone test script
            failures += 1
            print(f"{name:56s} FAILED: {exc!r}")
    print(f"\n{failures} failures")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())