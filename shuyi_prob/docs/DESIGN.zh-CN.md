# shuyi_prob 设计说明（V4）

本文记录 V0 -> V4 的实现、默认参数、与任务书的偏离，以及在本机实际跑出的
正确性、性能和对抗结果。所有对局与性能数字都来自本仓库命令；日志和完整棋谱
在 `build/prob_direct/`（构建目录）以及 `shuyi_prob/results/v4/`（随代码提交的
关键棋谱）。

## 1. 目标与边界

- 规则：NoPass（阻挡落子，无 pass；行棋方无合法落点时立即按真实控制区结算）。
- 引擎：纯 CPU、传统深搜、不依赖神经网络。
- V0：`E0 = P + 0.55 H + A`，概率领地为 `P`，手牌期权为 `H`。
- V4：`E4 = P + 0.55 H + gamma J + A`，严格高/低数字阵型协同为 `J`。
- 默认：`q=0.8, lambda=0.55, gamma=6.0, A=1.0`。
- V4-E：独立配置，`gamma(t) = 6 * (1 - clamp((t-14)/8, 0, 1))`。
- 搜索、规则、终局处理保持 V0；V4 只替换静态估值中的阵型项。
- 性能目标：节点吞吐达到 300k nodes/s 量级；V4 的额外估值开销要可测量、可解释。

## 2. 代码结构

```
shuyi_prob/
  include/shuyi_prob/
    eval.h      概率模型、V4 协同 API、参考实现
    state.h     棋盘 + 十字最大影响力 + 对称性掩码（增量）
    search.h    Negamax/Alpha-Beta/迭代加深/Top-K/TT/时间与预算
    endgame.h   精确残局求解（单调上界/下界）
  src/
    eval.cpp    概率参考实现与热点实现
    synergy.cpp V4 严格协同（81 位集合）
    state.cpp   增量缓存与 undo
    search.cpp  搜索
    endgame.cpp 残局求解
  tools/
    prob_bench.cpp  吞吐与参考一致性
    prob_move.cpp   单局面 CLI（输出 P/H/J/gammaJ）
    prob_match.cpp  可复现对抗测试（含完整棋谱）
  tests/
    test_eval.cpp / test_synergy.cpp / test_search.cpp / test_endgame.cpp
```

规则实现没有复制：`State` 拥有 `shuyi::nnue::Board`，后者已经与
`shuyi::Position` 逐着法对拍。本模块只把 `shuyi_nnue/src/board.cpp` 这一个
翻译单元编进来，不依赖 `shuyi_nnue` 的 CMake 工程、网络或训练产物。

## 3. 估值

### 3.1 概率领地模型（V0 原样保留）

对每个格子 `i`：

```
r_i, b_i   当前十字（自身+上下左右）内红/黑的最大数字
h(s,n)     s 方手中数字 n 的枚数
L(s,n)     s 方数字 n 当前全盘合法落点数
C(s,i,n)   其中落在 i 的十字内的数量
p(s,i,n) = q * C(s,i,n) / L(s,n)        （L=0 时 p=0）

F(s,i,k) = P(X(s,i) <= k)
         = 0                                     若 r_s(i) > k
         = ∏_{n=k+1..9} (1-p(s,i,n))^h(s,n)      否则
F(s,i,-1)=0, F(s,i,9)=1
D(s,i,k) = F(s,i,k) - F(s,i,k-1)

P_red(i)   = Σ_k D(red,i,k)   * F(black,i,k-1)
P_black(i) = Σ_k D(black,i,k) * F(red,i,k-1)
E_i        = P_red(i) - P_black(i)
P          = Σ_i E_i
```

V0：

```
E0 = P + lambda (H_red - H_black) + A
```

V4：

```
E4 = P + lambda H + gamma * J + A
J  = J_red - J_black
J_side = J_realized + 0.75 * J_potential
```

`gamma=0` 时 V4 的代码路径与 V0 完全相同；`J` 只在
`EvalMode::Probability` 下加入，`Static/Hand/Matched/PureProbability` 保持
V0/V0 对照组的定义。

### 3.2 热点实现

- `State` 增量维护 `crossMax[2][81]`：落子在 `c` 只改变 `c` 的十字内最多 5 个
  格子的最大值；undo 恢复这 5 个旧值。
- 对称性掩码也增量维护：一条新石子只可能破坏对称，检查它的 8 个像即可。
- 每次估值先算 `L(s,n)`（10 桶直方图 + 前缀），再算一张
  `factor[s][n][c] = (1 - q c / L(s,n))^h(s,n)`（2×9×6 项）。指数只可能是 0..3，
  全部用乘法，热路径没有 `pow`。
- 单格循环里用计数数组得到 `C(s,i,n)`，`F` 从 k=9 向下递推，`D` 与点积共用一次
  10 步循环。
- 参考实现（`probabilityScoreReference` / `probabilityScoreView`）严格按公式用
  `std::pow` 重算，单元测试逐格比较；实测最大差 `9.4e-6`，来自热点路径的
  `float` 累积，测试容差 `2e-4`。

### 3.3 V4 严格阵型协同

这一节逐条对应任务书第 4–6 节；实现文件是 `src/synergy.cpp`。

#### 3.3.1 可复用的集合

对己方 `s`，`Cov(s,n)` 定义为"己方当前影响力不低于 `n` 的所有格子"：

```
Cov(s,n) = { c | crossMax[s][c] >= n }
```

`crossMax[s][c]` 是 `c` 的十字内己方最大数字；它已经由概率估值增量维护，
所以 V4 不需要重新扫描石子或调用 `play()/undo()`。

`Empty` 是当前空格集合。敌方最大剩余数字：

```
M = max { d | 敌方手中仍有数字 d }
```

若 `M <= 1`、或己方棋盘上没有 7–9，则该方 `J_side = 0`。

#### 3.3.2 真实与反事实合法落点

敌方数字 `M` 的真实合法落点：

```
realLegal = Empty \ Cov(s,M)
```

因为敌方 `M` 只能落在"十字内没有己方 >= M 石子"的空格。

反事实局面只取消己方 7–9 的封锁，不改变棋盘、空格、手牌或真实得分：

```
Cov_nohigh(s,M) = cross(己方数字在 [M,6] 的棋子)
cfLegal = M > 6 ? Empty : Empty \ Cov_nohigh(s,M)
```

`M > 6` 时 `[M,6]` 为空，所以 `cfLegal = Empty`。

#### 3.3.3 高数字骨架外围与稳定候选

```
High     = Cov(s,7)
Possible = adj(High) \ High
Stable   = adj(cfLegal) \ adj(realLegal)
Candidate = Possible ∩ Stable
```

`adj(X)` 是 `X` 中所有格子的上下左右四邻格并集，不含自身。
`Possible` 只看高数字影响区外围一圈；`High` 内部的低数字不额外创造该格自身的
控制权，因此不奖励。`Stable` 的含义是：取消己方高数字封锁后，敌方 `M` 至少能
在某个相邻空格落子；真实局面中则不能。也就是说，该格相邻位置的安全性确实来自
己方高数字骨架。

注意：`Candidate` 中的空格仍可能被敌方直接抢占；它只证明低数字落下后的局部
保护，不证明未来一定实现该阵型。

#### 3.3.4 `J_realized`

对 `n ∈ {1,2,3}`，仅当 `n < M`：

遍历己方数字 `n` 的棋子 `x`，同时满足以下三条记 1 个已实现协同：

1. `x ∈ Candidate`；
2. `I_e(x) < n`，其中 `I_e(x) = crossMax[enemy][x]`；
3. `x` 的四邻格中不存在数字 `> I_e(x)` 的己方棋子（否则该格控制权不依赖这枚
   低数字棋子，属于冗余控制）。

每个棋子贡献 1，不把整个十字覆盖面积计入。

#### 3.3.5 `J_potential`

对 `n ∈ {1,2,3}`，仅当 `n < M` 且己方仍持有数字 `n`：

遍历 `Empty ∩ Candidate` 中的 `x`，满足：

1. `I_e(x) < n`（该数字当前能合法落下）；
2. `I_s(x) <= I_e(x)`（该位置尚未被己方控制，避免重复奖励）。

得到 `available[n]` 后做贪心匹配：

- 按 `n=1,2,3` 顺序；
- 每个位置最多用一次；
- 每个数字最多用其当前剩余枚数；
- 每成功分配一枚，`J_potential += 1`。

先分配限制更多的小数字，避免大数字占用小数字唯一能利用的位置。第一版不做
最大流/匈牙利算法，符合任务书"贪心匹配"的要求。

#### 3.3.6 实现细节

- 81 位集合用两个 `uint64_t` 表示；左/右移一位时用列掩码 `~col0` / `~col8`
  防止跨行；上下移九位；所有补集都重新掩到 81 位。
- `Cov`、`I_s`、`I_e` 直接读 `crossMax`；没有为每个候选实际模拟多手落子。
- 真实局面不会被修改；反事实只是位集合运算。
- 终局在 `evaluateRedCross()` 开头直接返回 `raw + A`，不计算 `P/H/J`。搜索在
  深度截断前判终局，所以终局不会被协同项"美化"。
- `evaluateSynergyView()` 是给颜色交换测试用的 `PositionView` 入口；它重算
  `crossMax`，不参与搜索热路径。

#### 3.3.7 V4-E

```
w_early(t) = 1 - clamp((t - 14) / 8, 0, 1)
E4E = P + 0.55 H + 6 * w_early(t) * J + A
```

`t = board.ply()`（NoPass 下即已落子数）。权重：

| 手数 | gamma(t) |
| --- | ---: |
| 0–14 | 6.0 |
| 16 | 4.5 |
| 18 | 3.0 |
| 20 | 1.5 |
| 22+ | 0 |

V4-E 是独立配置（`v4e` / `--early-only 1`），不改变 V4 的默认行为。

## 4. 搜索

- Negamax + Alpha-Beta，迭代加深；上一层的最佳着法排到最前。
- 每个非终局节点生成全部合法着法，按 `OrderMode` 打分排序，只递归前 `topK`
  （默认 12，`0` = 全宽）。根节点同样处理。
- 对称性剪枝：当前布局的等距变换下同一 orbit 的 (cell, number) 只保留 orbit 的
  最小格，其余跳过并计数。
- 置换表：Zobrist key + 配置哈希，存 depth/value/flag/best move。配置哈希覆盖
  估值模式、q、lambda、A、**gamma、synergyEarlyOnly**、topK、order、
  fullWidthPieces、fullWidthDepthOne、synergyOrderPlies；每次 `search()` 递增
  `generation`，旧一代条目视为未命中。
- 时间控制：`steady_clock`，每 32 个节点检查一次；超时的那一层迭代整体丢弃。
  进入迭代前先把排序后的第一个合法着法设为兜底，所以 1 ms 预算也返回合法着法。
- 深度截断之前先判终局；`fullWidthPieces`（默认 6）以内取消 Top-K。
- 可选精确残局：根节点剩余棋子 ≤ `exactPieces`（默认 8）时用单调上下界求解；
  预算一半时间、15 万节点，解不出就回退普通搜索。
- `maxNodes` / `maxEvals`：固定节点/估值预算。`maxEvals` 统计叶节点估值和
  V4 排序时的子节点估值；到上限后停止当前迭代，返回上一层完整迭代的着法。
  测试验证 `evals <= maxEvals` 且仍返回合法着法。

### 4.1 V4 的排序

任务书要求 V4 估值用于叶节点、非叶节点候选排序和根节点筛选。实现是：

- **根节点**：默认对每个候选做一次完整的子局面 V4 估值再排序（`ply=0`）。
- **更深节点**：`synergyOrderPlies` 控制精确 V4 排序的层数；默认 1，即只在根
  节点做完整 V4 排序。`--order-plies 2` 会把根的子节点也纳入；更大更慢。
- 更深节点仍以 V4 做叶节点估值；它们的着法排序用 V0 的 `Static`
  （`rawScoreAfter - lambda * n`）。

这是一个**明确的性能取舍/偏离**：对每个节点都做完整子估值等价于
`OrderMode::ChildEval`，V0 文档中只有 8.1k nodes/s（对 `static` 249k）。在当前
V4 构建的 depth 5、20 局面基准上：`--order-plies 1`（根节点完整排序）为
174,589 nodes/s，`--order-plies 2`（根 + 其子节点）降到 59,502 nodes/s。V4 的
根节点完整排序保证有价值的骨架着法不会在根 Top-K 被 V0 排序淘汰；更深层用廉价
排序换取深度。`--order-plies` 让这个取舍可复现、可切换，而不是隐藏起来。

### 4.2 其他偏离/取舍

| 项 | 任务书 | 实现 | 原因 |
| --- | --- | --- | --- |
| V4 排序深度 | 非叶节点都用 V4 排序 | 默认根节点完整 V4；更深 `Static`，`--order-plies` 可加深 | 等时间强度 |
| Top-K 作用域 | 每节点保留前 12 | 相同；`topK=0` 或剩余 ≤ `fullWidthPieces` 时全宽 | 残局完整性 |
| 深度 1 | Top-K | 默认相同 | 保持任务书宽度限制 |
| 置换表 | 可选 | 默认开，可 `--tt 0` 关；测试要求开关值一致 | 性能 |
| 估值精度 | 未指定 | 概率热点 `float`，参考 `double`；误差 9.4e-6 | 性能 |
| 残局求解 | 可选 | 根节点可选；搜索内部只做全宽 | 避免重复求解 |
| Null Move | 第一版不要默认开 | 没有实现 | 按规定 |
| gamma 默认 | 6.0 | 6.0；扫描显示 9.0 在小样本更强，但未改默认 | 遵守任务书默认 |

## 5. 性能

复现：

```bash
./build/shuyi_prob/prob_bench --mode eval --positions 40 --plies 24 --gamma 6 --reps 40 --no-reference
./build/shuyi_prob/prob_bench --mode eval --positions 40 --plies 24 --gamma 0 --reps 40 --no-reference
./build/shuyi_prob/prob_bench --mode search --positions 20 --plies 24 --depth 5 --gamma 0
./build/shuyi_prob/prob_bench --mode search --positions 20 --plies 24 --depth 5 --gamma 6
```

本机（8 核 Windows，MinGW GCC 14.2，`-O3`，单线程）实测：

| 场景 | 数值 |
| --- | ---: |
| 单次完整 V0 估值 | 2.8–7.4 µs |
| 单次完整 V4 估值 | 3.6–9.3 µs |
| 固定深度 5，V0（20 局面，24 手） | 169k nodes/s |
| 固定深度 5，V4（同上，root-only 排序） | 116k–175k nodes/s |
| 300 ms V4 对 b4c32（seed 20261219） | 330,580 nodes/s |
| 300 ms V4 对 b4c32（seed 20261220） | 266,636 nodes/s |
| 300 ms V4 对 V0（seed 20261216） | 220,793 nodes/s |

估值计时受机器负载影响明显；同一构建的不同批次会有 ±30% 波动。V4 的协同项
是 O(81) 位运算加少量候选循环，没有 `play/undo`，没有为每个候选模拟多手。

## 6. 正确性测试

`shuyi_prob_tests`：**41 个测试，62837 条断言，全部通过**。任务书第 12 节逐项：

- 空棋盘角部骨架：`b2:9` 的 `J_realized=0, J_potential=1, J=0.75,
  gammaJ=4.5`；`e5:9/b2:1/a1:1` 为 0；V4 使 `b2:9` 超过 `b2:1`。
- 已实现角部协同：`b2:9 + a1:1` 得到 1 个 realized。
- 冗余控制：`a2:2` 已控制 `a1` 时，`a1:1` 不再计 realized。
- 反事实必要性：`b1/a2` 被己方低数字占满、没有空邻格时，`a1:1` 不计协同；
  敌方 `M=6` 时，只有红 9 保护的 `a1` 计 potential，而己方 6 已封锁 `b1/a2`
  时不计。
- 手牌/位置约束：一个候选位置只计一次；只剩一枚低数字时 potential 不超过 1；
  两个角部候选 + 仅一枚 1 时 potential 为 1。
- 基本不变量：无己方 7–9 时为 0；敌方最大剩余 ≤1 时为 0；`gamma=0` 与 V0
  完全一致；旋转/镜像不变；交换红黑后 `J` 变号；终局只返回 `raw + A`。
- 根节点排序：空盘 depth 1、topK=1 时 V4 选中 b2/b8/h2/h8 的 9，不选 e5:9。
- `maxEvals` 预算被遵守且返回合法着法。
- 另保留原有测试：概率归一、参考实现逐格一致、q=0、无子、永久领地、颜色交换、
  8 种等距、增量 `crossMax`、minimax 一致、TT/对称性开关一致、1 ms 合法着法、
  残局上下界/精确解/节点预算。

## 7. 对抗测试方法

对手：

- `b4c32-s42012-d595499.bin` 的合法策略 argmax（每步一次前向，无 MCTS/价值头）；
- `b6c96-s305983-d3226791.bin` 的合法策略 argmax（额外对手）；
- 本引擎的 V0 / V4 / V4-E。

规则：每轮生成一个随机开局（空盘、2、4、6 手），用同一开局下两局并交换红黑；
`--seed` 固定开局、随机玩家和搜索。评分用规则分 `raw + A`，`A=1.0`；A 的视角
在交换红黑后取反。

记录：`--out` 写 JSONL，含完整着法、开局、得分、胜者、子数、`first_red_9`、
`first_black_9`。关键棋谱在 `shuyi_prob/results/v4/`。

## 8. 参数扫描

第一轮只扫 gamma，固定 `q=0.8, lambda=0.55, A=1.0, topK=12, order=static`。
20 ms/步，每个 gamma 用 24 局（4 种开局 × 6 局，红黑交换）。

初筛种子 `22000+opening`，独立验证种子 `33000+opening`。

| gamma | 初筛 胜-和-负 | 初筛得分率 | 验证 胜-和-负 | 验证得分率 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 11-0-13 | 0.458 | — | — |
| 1 | 14-5-5 | 0.688 | — | — |
| 3 | 15-1-8 | 0.646 | 17-2-5 | 0.750 |
| 6 | 16-4-4 | 0.750 | 17-0-7 | 0.708 |
| 9 | 20-1-3 | 0.854 | 20-3-1 | 0.896 |

gamma=0 是 V0 对 V0 的对照；它不是精确 0.5，因为红方有 `A=1` 补偿、样本只有
24 局，且同一开局的两种颜色不是严格的镜像。这个偏差提醒我们：小于约 0.1 的
差异不能当成信号。gamma=9 在两个种子上都最高，gamma=6 次之；但默认仍按任务书
取 6，没有为了比分改成 9。

第二轮只比较 V4（全程 gamma=6）与 V4-E（gamma 在前 14 手保持 6，22 手后为 0），
20 ms/步，24 局：

| 对局 | 局数 | 胜-和-负 | 得分率 | 平均净胜 |
| --- | ---: | ---: | ---: | ---: |
| V4 vs V4-E | 24 | 12-3-9 | 0.5625 | -0.71 |
| V4-E vs V0 | 24 | 16-5-3 | 0.771 | +2.13 |
| V4 vs V4-E（300 ms） | 10 | 5-1-4 | 0.550 | +1.80 |

20 ms 下 V4 的得分率略高，但平均净胜为负（输的局分差较大）；300 ms 的 10 局
方向一致但样本更小。V4-E 相对 V0 仍有明显提升，不能据此宣称“全程一定优于仅开局”。

## 9. 实测结果

以下全部由本仓库命令在本机跑出；完整棋谱见第 9.8 节。

### 9.1 主判据：对 b4c32 纯策略 argmax，300 ms/步

`b4c32-s42012-d595499.bin`，每步一次前向、合法着法 argmax，无 MCTS/价值头/残局。

| 种子 | 局数 | V4 胜-和-负 | 得分率 | 平均净胜 | 平均深度 | nodes/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20261219 | 20 | 19-1-0 | 0.975 | +6.60 | 6.97 | 330,580 |
| 20261220 | 20 | 19-0-1 | 0.950 | +7.40 | 6.75 | 266,636 |
| 合计 | 40 | 38-1-1 | 0.9625 | +7.00 | — | — |

红黑分开：seed 20261219 红胜 9 / 黑胜 10 / 和 1；seed 20261220 红胜 11 /
黑胜 9。39/40 局下满 54 子，1 局提前终局。V4 对 b4c32 的策略 argmax 明显取胜，
且比对 V0 的历史结果（36-2-2，0.925，+5.33）更好。

**首次主动使用 9**：从 40 局完整棋谱按玩家统计，V4 平均第 **5.15** 手使用
第一枚 9（范围 2–6）；b4c32 策略平均第 16.45 手。V0 在 V4 vs V0 的 20 局中平均
第 37.5 手才用 9。V4 的角部骨架开局直接改变了"过度保留 9"的行为。

### 9.2 V4 对 V0，300 ms/步

| 种子 | 局数 | V4 胜-和-负 | 得分率 | 平均净胜 | 平均深度 | nodes/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20261215 | 10 | 8-1-1 | 0.850 | +2.40 | 6.43 | 229,159 |
| 20261216 | 20 | 19-0-1 | 0.950 | +3.70 | 6.47 | 220,793 |
| 合计 | 30 | 27-1-2 | 0.917 | +3.27 | — | — |

V4 在等时间下稳定优于 V0。完整棋谱中可以直接看到 V4 的 `b2:9 -> a1:1` 角部
骨架，以及 V0 很晚才使用第一枚 9。

### 9.3 gamma=9（探索性，300 ms/步）

| 对局 | 局数 | 胜-和-负 | 得分率 | 平均净胜 | 平均深度 | nodes/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gamma=9 vs V0 | 10 | 8-0-2 | 0.800 | +2.80 | 6.95 | 316,407 |

gamma=9 在 20 ms 扫描和这 10 局 300 ms 中都强，但样本小、且固定估值预算下不如
gamma=6（见 9.4）。默认仍保持任务书的 6。

### 9.4 固定估值预算

`--max-evals 3000 --exact-pieces 0`，每步最多 3000 次估值调用（含 V4 根排序），
无墙钟限制。20 ms 扫描的同一组开局/种子，24 局：

| 配置 | 胜-和-负 | 得分率 | 平均净胜 |
| --- | ---: | ---: | ---: |
| V4 gamma=6 vs V0 | 18-3-3 | 0.8125 | +2.50 |
| V4 gamma=9 vs V0 | 11-11-2 | 0.6875 | +1.88 |

固定估值预算下 gamma=9 的大量和棋说明它更依赖搜索深度/时间；gamma=6 更稳。
这条结果也说明"gamma 扫描在固定时间下的最优"不等于"固定估值下的最优"。

### 9.5 V4-E，300 ms/步

| 对局 | 局数 | 胜-和-负 | 得分率 | 平均净胜 | 平均深度 | nodes/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V4-E vs V0 | 10 | 6-1-3 | 0.650 | +3.20 | 6.41 | 216,665 |
| V4 vs V4-E | 10 | 5-1-4 | 0.550 | +1.80 | 6.46 | 204,397 |

V4-E 也能赢 V0，但在直接对抗中略逊于 V4（20 ms 12-3-9，300 ms 5-1-4）。两个
样本都很小，不能据此宣称"全程启用一定优于仅开局启用"。

### 9.6 对 b6c96 纯策略 argmax（额外对手，300 ms/步）

| 配置 | 局数 | 胜-和-负 | 得分率 | 平均净胜 | 平均深度 | nodes/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V4 | 10 | 0-1-9 | 0.050 | -6.70 | 6.41 | 233,126 |
| V4-E | 10 | 2-0-8 | 0.200 | -4.90 | 6.65 | 252,847 |

**这项没有提升。** V4/V4-E 都打不过当前最大的 b6c96 纯策略 argmax；V4 甚至比
历史 V0 的 1-4-5（0.300）更差。原因不能从这 10 局里单独归因，但至少说明：
严格协同项改善了传统引擎对 V0 的阵型评价和开局用 9 时机，并不自动转化为对
强神经策略的胜率。任务书第 13.1 节的谨慎结论在这里得到支持。

### 9.7 旧的 V0 结果（保留作对照）

V0 对 b4c32：40 局 36-2-2，得分率 0.925，平均 +5.33；对 b6c96：10 局 1-4-5，
0.300，-1.30。V0 的估值对照组（Static/Hand/Matched/Pure）结果保留在旧版文档
历史中；V4 没有修改这些模式的定义。

### 9.8 完整棋谱

随代码提交的关键棋谱（JSONL，每行一局，含着法、开局、得分、胜者、子数、
`first_red_9`、`first_black_9`）：

- `results/v4/b4c32_300ms_seed20261219.jsonl`
- `results/v4/b4c32_300ms_seed20261220.jsonl`
- `results/v4/v0_300ms_seed20261216.jsonl`
- `results/v4/b6c96_300ms_v4.jsonl`
- `results/v4/b6c96_300ms_v4e.jsonl`
- `results/v4/v4e_300ms_seed20261217.jsonl`
- `results/v4/v4_v4e_300ms_seed20261221.jsonl`
- `results/v4/gamma_scan/`（5 个 gamma × 4 种开局，20 ms）
- `results/v4/gamma_valid/`（gamma 3/6/9 × 4 种开局，20 ms，独立种子）
- `results/v4/fixed_evals/`（gamma 6/9 × 4 种开局，3000 evals/步）
- `results/v4/v4_v4e/`、`results/v4/v4e_v0/`（V4-E 对照）

生成这些文件的命令在 `results/v4/README.md`。

## 10. 复现与限制

```bash
# 独立构建
cmake -S shuyi_prob -B build/shuyi_prob -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/shuyi_prob -j 8
ctest --test-dir build/shuyi_prob --output-on-failure

# V4 对 b4c32
./build/shuyi_prob/prob_match \
  --model "runs/training/b4c32-blocking-20261123/models/b4c32-s42012-d595499.bin" \
  --red v4 --black policy \
  --games 20 --time-ms 300 --opening-plies 4 --seed 20261219 \
  --out build/shuyi_prob/v4_b4c32.jsonl

# gamma 扫描（单组）
./build/shuyi_prob/prob_match --red probability --black v0 --gamma 6 \
  --games 6 --time-ms 20 --opening-plies 4 --seed 22004 \
  --out build/shuyi_prob/g6.jsonl

# 固定估值预算
./build/shuyi_prob/prob_match --red v4 --black v0 --games 6 \
  --time-ms 0 --max-evals 3000 --exact-pieces 0 \
  --opening-plies 4 --seed 55004 --out build/shuyi_prob/fixed.jsonl
```

限制：

- V4 只建模"高数字骨架通过不可逆封锁为低数字创造额外稳定控制格"这一类局部
  协同；没有预测敌方抢占潜在锚点的概率，没有覆盖 4/5/6，也没有三枚以上棋子的
  复杂未来阵型。
- 严格条件会漏掉尚未完全稳定的有价值阵型；`gamma` 可能重复奖励某些局部结构。
- 根节点完整 V4 排序、更深 `Static` 是有意的性能取舍；`--order-plies` 可改，
  但更深的完整排序会显著降低节点吞吐。
- 20–40 局的样本只能做方向性判断，不能当作 Elo；gamma=9 与 6 的差异、V4 与
  V4-E 的差异都在噪声范围内。
- 对 b6c96 的失败是实测结论，不应被 V4 对 V0 的胜利掩盖。
- 概率模型是启发式近似，不是真实最优对弈下的终局分布；`P` 不是胜率。

## 11. 协议前端与主 UI

`shuyi_prob_engine` 把同一套 `Searcher` 包进行协议（`protocol/ENGINE_PROTOCOL.md`），
不复制搜索、不复制估值：

| 模式 | 配置 |
| --- | --- |
| `v0` | `EvalMode::Probability`, `gamma=0`, `synergyEarlyOnly=false` |
| `v4` | `EvalMode::Probability`, `gamma=6`, `synergyEarlyOnly=false` |
| `v4e` | `EvalMode::Probability`, `gamma=6`, `synergyEarlyOnly=true` |

`set_mode` 重建评估参数；`set_a` 重建；`set_visits` 是本次搜索的节点上限；
`set_time` 只在 `genmove` 且没有节点预算时生效。`report` 返回当前局面最近一次
完成的搜索，没有则 `done visits=0`。引擎不保留树，`capabilities` 写
`stateless=1`，所以每次 `analyze` 都是独立搜索。

发布的 JSON 只有深度优先搜索真的有的字段：

```json
{"engine":"shuyi_prob","mode":"v4","turn":"red","backend":"cpu",
 "visits":1500,"nodes":1500,"depth":4,"proven":false,"has_score":true,
 "score":1.636,"best":"b2:9","elapsed_ms":18,
 "pv":["b2:9","f4:1","g3:2","d3:1"]}
```

没有 `winrate`、`moves`、`cells`、`ownership`。`capabilities` 的
`display=search` 是给前端的硬信号：主 UI 据此显示“最优着法 / 主变 / 搜索量 /
层数 / 分值”的搜索面板，不画胜率、目差、候选列表或预测 ownership；棋盘只标最优点。
它仍然画分值横条（[-5,5] 映射到红黑比例）和分值走势图（只画 score 曲线）；
当前 ownership 是局面自己算的，不是引擎字段，所以仍然可选；预测 ownership 需要网络的
逐格地图，传统引擎没有。棋谱的 `#node` 行同时保存 `engine` / `mode` / `turn` / `pv` /
`depth`，传统引擎的分析不写 `wr`，重新打开时仍按搜索面板显示。

这不是把 MCTS 面板“藏起来”：面板里根本没有那些数字，画出来就是前端自己造的。

## 12. 模式速查

V0 / V4 / V4-E 的公式、`J` 的逐项定义、实测强度表和选型建议，整理在
[`MODES.zh-CN.md`](MODES.zh-CN.md)。那份文档面向“读一个文件就够”的读者；
本文第 3、7–9 节保留完整推导、参数扫描和全部棋谱索引。
