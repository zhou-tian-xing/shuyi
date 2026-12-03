"""策略目标剪枝：把"只被访问过一两次"的动作清掉再归一化。

自对弈存的 policy 目标就是访问数分布。256 visits 摊在 32 个根孩子上，大多数
孩子只有一两次访问——那是噪声底，不是"这步也行"。学这种目标，先验就会又平又噪：
实测 gen_008 的 top-1 概率 0.166、等效动作数 77.6，而 b6c96 是 0.538 / 9.9；
先验一平，下一代搜索摊得更散，于是每代更平（0.260 → 0.166）。
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from train_resnet import prune_policy  # noqa: E402


def _target(visits):
    visits = np.asarray(visits, dtype=np.float32)
    return visits / visits.sum()


def test_noise_floor_is_removed_and_the_target_still_sums_to_one():
    visits = [30, 20, 12, 8, 5, 2, 1, 1, 1, 1]
    policy = _target(visits)[None, :]
    pruned = prune_policy(policy, 0.1)   # 30 * 0.1 = 3 visits 的门槛
    keep = np.array(visits) >= 3
    assert np.allclose(pruned[0][~keep], 0.0)
    assert np.allclose(pruned[0].sum(), 1.0)
    assert np.allclose(pruned[0][keep], np.array(visits)[keep] / np.array(visits)[keep].sum())


def test_top1_probability_rises_and_the_order_is_kept():
    rng = np.random.default_rng(3)
    visits = rng.integers(0, 40, size=(256, 729)).astype(np.float32)
    policy = visits / visits.sum(axis=1, keepdims=True)
    pruned = prune_policy(policy, 0.1)
    assert (pruned.max(axis=1) >= policy.max(axis=1) - 1e-6).all()
    assert np.allclose(pruned.sum(axis=1), 1.0)
    # argmax 不变：剪枝只清掉尾部，不能改变首选着法。
    assert (pruned.argmax(axis=1) == policy.argmax(axis=1)).all()


def test_ratio_zero_is_a_no_op():
    policy = _target([9, 3, 1])[None, :]
    assert np.array_equal(prune_policy(policy, 0.0), policy)


def test_a_flat_target_with_no_visits_is_left_alone():
    flat = np.full((1, 4), 0.25, dtype=np.float32)
    out = prune_policy(flat, 0.1)     # 全部等于最大值，谁都不该被剪
    assert np.allclose(out, flat)
