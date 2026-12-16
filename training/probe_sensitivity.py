#!/usr/bin/env python3
"""A 值到底是怎么进模型的？以及"走一步前后分数为什么会跳"。

用户报了三件事：一步棋之前和之后估值大幅波动；同一步内随搜索量变化胜率抖动、
首选着法来回换；改 A（贴目）之后策略形状完全变了。前两条是搜索稳定性的问题，
第三条是 A 条件化的问题——而它们可能是同一个根因：价值头在某片区域上不可信。

这个脚本不跑搜索，只把网络本身摊开看三个数：

  A 响应    固定局面、扫一串 A，看 P(红胜) 是否随 A 单调。A 是加给红方的，
            所以对红方来说这个概率必须随 A 不降——任何一处下降都说明模型没有
            把 A 当成"红方多几分"，而是当成了别的什么（比如"这批棋是谁下的"）。

  策略随 A  TV 距离（softmax 之后，最大 1）。贴目对策略的影响应当远小于对
            胜率的影响：中盘一着棋的价值变化通常远达不到 1 分。

  逐手连续性 同一局里相邻两手换了手，所以 V(t+1) ≈ 1 - V(t)；这个差的分布就是
            "走一步前后跳一下"的量化版本。一着棋本身会改变胜率，但可信的价值头
            上这个差应当小、且没有系统性偏向。

b*c 老网（globals=22）不接受 A，扫 A 时它的输出必然完全不变——它既是"稳定"的
对照组，也说明它的稳定不是本事，是 A 根本没进网络。

    python training/probe_sensitivity.py --shard runs/analysis/selfplay_sample/shard.bin \
        --model runs/training/b6c96-nopass-20261126a/models/b6c96-s305983-d3226791.bin \
        --model runs/training/.../gen_008/models/tf2-b4c128nbt-s549279-d8858527.bin
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import arch_nbtft  # noqa: E402
import train_model as T  # noqa: E402


def model_shape(path: Path):
    """(planes, globals) 从文件头读，决定要不要重建输入。"""
    with path.open("rb") as handle:
        magic = handle.read(8)
        handle.seek(0)
        if magic == b"SHUYINN5":
            handle.seek(12)
            return struct.unpack("<II", handle.read(8))
        head = handle.read(28)
    _, _channels, _blocks, planes, globals_width = struct.unpack("<IIIII", head[8:])
    return planes, globals_width


def load_net(path: Path, device: str):
    """SHUYINN5 走 arch_nbtft，其余（老的 b*c 网）走 train_model.ResNet。"""
    with path.open("rb") as handle:
        magic = handle.read(8)
    if magic == b"SHUYINN5":
        model = arch_nbtft.load_v5(path)
    else:
        with path.open("rb") as handle:
            head = handle.read(28)
        _, channels, blocks, planes, globals_width = struct.unpack("<IIIII", head[8:])
        model = T.ResNet(channels, blocks, planes, 2, globals_width)
        model.use_score_head = True
        T.load_bin(model, path)
    return model.eval().to(device)


def forward(model, x, g, device, batch=256):
    """返回 (value, 归一化后的 policy)。policy 头输出的是 logits。"""
    values = np.empty(len(x), dtype=np.float32)
    policies = None
    with torch.no_grad():
        for start in range(0, len(x), batch):
            stop = min(start + batch, len(x))
            out = model(x[start:stop].to(device), g[start:stop].to(device))
            values[start:stop] = out[1].detach().cpu().numpy().reshape(-1)
            logits = out[0].detach().cpu().numpy().reshape(stop - start, -1)
            logits = logits - logits.max(axis=1, keepdims=True)
            prob = np.exp(logits)
            prob /= prob.sum(axis=1, keepdims=True)
            if policies is None:
                policies = np.empty((len(x), prob.shape[1]), dtype=np.float32)
            policies[start:stop] = prob
    return values, policies


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--model", type=Path, action="append", required=True)
    parser.add_argument("--a", default="-2,-1,-0.5,0,0.5,1,1.5,2,4,8",
                        help="扫的 A 值（逗号分隔）")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    data, version, ruleset = T._read_shard(args.shard)
    if args.limit:
        data = data[: args.limit]
    sides = data["side"].astype(np.int64)
    a_values = [float(item) for item in args.a.split(",") if item.strip()]
    print(f"{args.shard.name}: {len(data)} positions, {len(np.unique(data['game']))} games, "
          f"v{version} {ruleset}")

    for path in args.model:
        planes, globals_width = model_shape(path)
        x, g_base, _ = T.make_inputs(data, planes, np.zeros(len(data), np.float32),
                                     globals_width)
        g_base = g_base.numpy()
        model = load_net(path, args.device)
        has_a = globals_width >= 24
        print(f"\n{path.name}  ({planes} planes, {globals_width} globals, "
              f"{'A is an input' if has_a else 'no A input'})")

        table = {}
        for a in (a_values if has_a else [0.0]):
            g = g_base.copy()
            if has_a:
                T.apply_a_features(g, np.full(len(g), a, dtype=np.float32))
            table[a] = forward(model, x, torch.from_numpy(g), args.device)

        if has_a:
            # A 加给红方，"红方胜率"才是随 A 单调的量；黑方先手时用 1 - V 折回。
            red = {a: np.where(sides == 0, table[a][0], 1.0 - table[a][0]) for a in a_values}
            stack = np.stack([red[a] for a in a_values])
            spread = stack.max(axis=0) - stack.min(axis=0)
            print("  P(red wins) at A   "
                  + ", ".join(f"{a:+g}:{red[a].mean():.2f}" for a in a_values))
            print(f"  spread over grid   mean {spread.mean():.3f}  p90 {np.percentile(spread, 90):.3f}")
            bad = []
            for lo, hi in zip(a_values, a_values[1:]):
                bad.append(f"{lo:+g}->{hi:+g}:{100 * float(np.mean(red[hi] - red[lo] < -0.05)):.1f}%")
            print("  non-monotone       " + ", ".join(bad))
            base = table[0.5][1] if 0.5 in table else table[a_values[0]][1]
            tv = {a: 0.5 * np.abs(table[a][1] - base).sum(axis=1) for a in a_values}
            print("  policy TV vs +0.5  " + ", ".join(f"{a:+g}:{tv[a].mean():.3f}" for a in a_values))
            top_base = base.argmax(axis=1)
            agree = {a: 100 * float((table[a][1].argmax(axis=1) == top_base).mean())
                     for a in a_values}
            print("  top-1 agreement    " + ", ".join(f"{a:+g}:{agree[a]:.1f}%" for a in a_values))
            v = table[0.5][0]
        else:
            v = table[0.0][0]

        jumps = []
        for game in np.unique(data["game"]):
            idx = np.flatnonzero(data["game"] == game)
            idx = idx[np.argsort(data["ply"][idx])]
            if len(idx) >= 2:
                jumps.append(np.abs(v[idx[1:]] - (1.0 - v[idx[:-1]])))
        if jumps:
            j = np.concatenate(jumps)
            print(f"  |V(t+1)-(1-V(t))|  mean {j.mean():.3f}  p50 {np.percentile(j, 50):.3f}"
                  f"  p90 {np.percentile(j, 90):.3f}  max {j.max():.3f}")

        # --- 价值本身可不可信 ----------------------------------------------
        # 排序能力（AUC）是搜索真正需要的东西：如果 V 分不开"最终赢的"和"最终输的"
        # 局面，那么每个叶子返回的东西都近似噪声，访次数一变排名就会翻。
        print(f"  V spread           mean {v.mean():.3f}  std {v.std():.3f}  "
              f"share in [0.45,0.55] {100 * float(np.mean(np.abs(v - 0.5) < 0.05)):.0f}%")
        if "score" in data.dtype.names:
            score = data["score"].astype(np.float32)
            side_sign = np.where(sides == 0, 1.0, -1.0).astype(np.float32)
            won = (score + side_sign * (0.5 if has_a else 0.0)) > 0
            order = np.argsort(v)
            ranks = np.empty(len(v), dtype=np.float64)
            ranks[order] = np.arange(1, len(v) + 1)
            pos = ranks[won]
            auc = (pos.sum() - won.sum() * (won.sum() + 1) / 2) / (won.sum() * (~won).sum())
            print(f"  AUC vs final result {auc:.3f}   ({int(won.sum())} won / "
                  f"{int((~won).sum())} lost)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
