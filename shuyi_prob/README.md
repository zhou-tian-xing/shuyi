# shuyi_prob — 概率领地估值的传统剪枝引擎

这是一套**独立于主线**的数弈（Shuyi）CPU 引擎：Negamax + Alpha-Beta、迭代加深、
Top-K 选择性宽度、棋盘对称性剪枝、可选置换表、可选的精确残局求解，估值函数用
"终局领地归属概率"而不是当前实际分差。

它不链接 MCTS 引擎、神经网络推理或 UI；只复用仓库里已经用 `shuyi::Position`
逐着法验证过的规则板（`shuyi_nnue/src/board.cpp`）和 `core` 的规则/计分。
唯一的例外是开发者工具 `prob_match`：它额外编译 `engine/src/nn.cpp` 里的
**纯策略 argmax 基线**，用来做"引擎 vs 网络策略"的对抗测试；不编译这个工具时，
引擎和测试仍然完整可用。

## 构建

独立构建（不经过主线 CMake）：

```bash
cmake -S shuyi_prob -B build/shuyi_prob -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/shuyi_prob -j 8
ctest --test-dir build/shuyi_prob --output-on-failure
```

主线会把本目录作为 `SHUYI_BUILD_PROB`（默认 ON）加入：

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
```

产物都在 `build/shuyi_prob/`（或独立构建时 `-B` 指定的目录）：

| 可执行文件 | 用途 |
| --- | --- |
| `shuyi_prob_tests` | 估值、搜索、残局求解的单元测试（27 个测试） |
| `prob_bench` | 估值吞吐 / 搜索吞吐 / 与参考实现的一致性 |
| `prob_move` | 给定着一串着法，输出最佳着法与搜索统计 |
| `prob_match` | 可复现的对抗测试（引擎 vs 引擎、引擎 vs 纯策略 argmax） |

## 快速使用

```bash
# 单个局面（a1..i9，冒号后是数字）
./build/shuyi_prob/prob_move --moves "e5:5" --time-ms 300

# 估值与搜索吞吐
./build/shuyi_prob/prob_bench --mode both --positions 40 --plies 30 --reps 20

# 300 ms/步，20 局，固定随机种子，交换红黑
./build/shuyi_prob/prob_match \
  --model "runs/training/b4c32-blocking-20261123/models/b4c32-s42012-d595499.bin" \
  --red probability --black policy \
  --games 20 --time-ms 300 --opening-plies 4 --seed 20261214 \
  --out build/shuyi_prob/match.jsonl
```

`prob_match` 的 `--red` / `--black` 接受：

```
static | hand | matched | pure | probability   # 本引擎的五种估值
policy                                        # 网络策略 argmax，一次前向/步
random                                        # 均匀随机（基准）
```

每轮的随机开局只生成一次，然后用同一开局下两局、交换红黑，所以先后手偏差在
比分里抵消。`--seed` 固定后，开局、随机玩家、搜索（置换表按 `generation` 隔离）
全部可复现。

## 文档

- 设计与偏离说明：[`docs/DESIGN.zh-CN.md`](docs/DESIGN.zh-CN.md)
- 规则与 A 值：[`../docs/RULES.zh-CN.md`](../docs/RULES.zh-CN.md)、
  [`../docs/A_VALUE_ANALYSIS.zh-CN.md`](../docs/A_VALUE_ANALYSIS.zh-CN.md)
