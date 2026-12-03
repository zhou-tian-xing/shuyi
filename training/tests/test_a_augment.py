"""A 增广：真实 A 的样本保留，其余重抽，value 用终局分数重算。

只在三个点（现在自对弈用的 {-0.5, +0.5, +1.5}）上训过的 A 响应，点与点之间
是插值、点之外是外推，实测是乱的（gen_008：0→+0.5 有 49.5% 的局面不单调）。
这里钉住增广的三个性质：保留比例对得上、重抽的值真的铺开、重算的标签跟
sign(终局分数 + A) 一致。
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from train_resnet import augment_a_values, value_from_score  # noqa: E402


def test_kept_samples_keep_their_played_a():
    played = np.array([-0.5, 0.5, 1.5] * 4000, dtype=np.float32)
    rng = np.random.default_rng(7)
    draw, keep = augment_a_values(played, 0.7, 4.0, rng)
    assert abs(float(keep.mean()) - 0.7) < 0.02
    assert np.array_equal(draw[keep], played[keep])
    # 重抽的那部分必须真的离开那三个点，否则等于什么都没做。
    redrawn = draw[~keep]
    assert (np.abs(redrawn) > 2.0).mean() > 0.2
    assert len(np.unique(np.round(redrawn, 3))) > 100


def test_relabelled_target_follows_the_final_score():
    # 一个终局分数为 +2（红方视角，先手是红）的局面：
    #   A > -2  -> 红胜；A = -2 -> 和；A < -2 -> 红负。
    dtype = np.dtype([("score", "<f4"), ("side", "i1")])
    data = np.zeros(4, dtype=dtype)
    data["score"] = 2.0
    data["side"] = 0
    win, tie = value_from_score(data, np.array([-3.0, -2.0, 0.0, 3.0], np.float32))
    assert win.tolist() == [0.0, 0.0, 1.0, 1.0]
    assert tie.tolist() == [0.0, 1.0, 0.0, 0.0]
    # 换手：total = score - A，红方 +2 的终局对黑方来说是 2 - A，A < 2 才赢。
    data["side"] = 1
    win, _ = value_from_score(data, np.array([-3.0, -2.0, 0.0, 3.0], np.float32))
    assert win.tolist() == [1.0, 1.0, 1.0, 0.0]
