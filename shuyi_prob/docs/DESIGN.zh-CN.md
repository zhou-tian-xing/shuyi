# shuyi_prob 设计说明

本文记录实现、默认参数的选择依据、与任务书的偏离，以及实际测量到的性能与对抗
结果。所有数字都由本仓库中的命令在本机（8 核 Windows，MinGW GCC 14.2，
`-O3`）实际跑出；没有对局是编造的。

## 1. 目标与边界

- 规则：NoPass（阻挡落子，无 pass；行棋方无合法落点时立即按真实控制区结算）。
- 引擎：纯 CPU、传统深搜、不依赖神经网络。
- 主判据：300 ms/步的预算下，与
  `runs/training/b4c32-blocking-20261123/models/b4c32-s42012-d595499.bin`
  的**合法策略 argmax**（每步一次前向、不用 MCTS/价值头/残局搜索）对抗。
- 性能目标：节点吞吐达到 300k nodes/s 量级。

## 2. 代码结构

```
shuyi_prob/
  include/shuyi_prob/
    eval.h      概率领地模型、参考实现、增量 State
    state.h     棋盘 + 十字最大影响力 + 对称性掩码（增量）
    search.h    Negamax/Alpha-Beta/迭代加深/Top-K/TT/时间控制
    endgame.h   精确残局求解（单调上界/下界）
  src/
    eval.cpp    参考实现与热点实现
    state.cpp   增量缓存与 undo
    search.cpp  搜索
    endgame.cpp 残局求解
  tools/
    prob_bench.cpp  吞吐与参考一致性
    prob_move.cpp   单局面 CLI
    prob_match.cpp  可复现对抗测试
  tests/           27 个测试，62373 条断言
```

规则实现没有复制：`State` 拥有 `shuyi::nnue::Board`，而后者是仓库里已经与
`shuyi::Position` 逐着法对拍过的规则板（`shuyi_nnue/tests/test_board.cpp`）。
本模块只把 `shuyi_nnue/src/board.cpp` 这一个翻译单元编进来，不依赖
`shuyi_nnue` 的 CMake 工程、网络或训练产物。

## 3. 概率领地估值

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

估值：

```
E = P + λ (H_red - H_black) + A
```

默认 `q=0.8, λ=0.55, A=1.0`。`A` 是规则的红方补偿值，保留为引擎参数；本仓库
的 `A_VALUE_ANALYSIS` 说明 NoPass 评测标定值是 0.5，而规则实现使用 +1。本文的
对抗测试用 `--a 1.0`（规则默认），命令行可改。

终局不使用概率模型：`gameOver()` 为真时直接返回 `(rawScore + A)`，从行棋方
视角取号。NoPass 中"无合法着法"就是终局，`State`/搜索在深度截断之前检查它。

### 3.1 热点实现

- `State` 增量维护 `crossMax[2][81]`：落子在 `c` 只会改变 `c` 的十字内最多 5 个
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

### 3.2 颜色交换与旋转

- 旋转/镜像：把整局着法按同一个棋盘等距变换重放，得到变换后的合法局面；估值
  必须完全一致（测试逐格比较）。
- 颜色交换：对 NoPass 的中局，交换红黑石子后不一定还能从空盘重放出来（先后手
  子数不同）。因此模型提供一个 `PositionView` 入口，直接对"石子数组 + 双方手牌"
  求值；测试用它对拍 `P_orig + P_swap = 0`、`S_orig + S_swap = 0`、
  `H_orig + H_swap = 0`。热点实现与参考实现的一致性另有测试。

## 4. 搜索

- Negamax + Alpha-Beta，迭代加深；上一层的最佳着法排到最前。
- 每个非终局节点生成全部合法着法，按 `OrderMode` 打分排序，只递归前 `topK`
  （默认 12，`0` = 全宽）。根节点同样处理。
- 对称性剪枝：当前布局的等距变换下同一 orbit 的 (cell, number) 只保留 orbit 的
  最小格，其余跳过并计数。
- 置换表（可选）：Zobrist key + 配置哈希，存 depth/value/flag/best move。配置
  哈希覆盖估值模式、q、λ、A、topK、order、fullWidthPieces、fullWidthDepthOne，
  防止不同参数错误复用。每次 `search()` 递增 `generation`，旧一代的条目直接
  视为未命中；这保证"同种子 + 同历史"可复现，不必每步清空几十 MB。
- 时间控制：`steady_clock`，每 32 个节点检查一次（`child-eval` 的节点成本可达
  0.2 ms，检查间隔太大就会超时）；超时的那一层迭代整体丢弃，
  返回上一层完整迭代的最佳着法。进入迭代前先把排序后的第一个合法着法设为兜底，
  所以即使 1 ms 预算也会返回合法着法。
- 深度截断之前先判终局；`fullWidthPieces`（默认 6）以内取消 Top-K，保证残局
  完整性。
- 可选精确残局：根节点剩余棋子 ≤ `exactPieces`（默认 8）时用单调上下界求解；
  预算一半时间、15 万节点，解不出就回退普通搜索。

### 4.1 排序模式：与任务书的偏离（重要）

任务书要求"对每个候选着法计算落子后局面的估值"再排序。这实现为
`OrderMode::ChildEval`，但**默认不是它**，而是 `OrderMode::Static`：

| 模式 | 排序分数 | 实测节点吞吐（depth 4, plies 30） |
| --- | --- | ---: |
| `static` | 落子后的即时分差 − λ·n（`State::rawScoreAfter`，不真的落子） | 249k nodes/s |
| `child-eval` | 真的落子并调用完整概率估值 | 8.1k nodes/s |

原因是数量级：一个中局节点有约 60 个候选，`child-eval` 要对每个候选做一次完整
估值（约 2.7–3.8 µs），即每节点约 0.2–0.3 ms；`static` 每个候选只读 5 个十字，成本
低两个数量级。300 ms 预算下 `child-eval` 只能到 2–3 层，`static` 能到 5–6 层。
两种模式都保留、都可选、都在测试里验证了"全宽时与 minimax 一致"；默认选
`static` 是性能与强度的折中，不是偷偷换掉算法定义。

### 4.2 其他偏离/取舍

| 项 | 任务书 | 实现 | 原因 |
| --- | --- | --- | --- |
| Top-K 的作用域 | 每个节点只保留前 12 递归 | 相同；`topK=0` 或剩余 ≤ `fullWidthPieces` 时全宽 | 残局完整性 |
| 深度 1 | Top-K | 相同（除非 `fullWidthDepthOne=true`，默认关） | 保持任务书的宽度限制 |
| 置换表 | 基础版验证后可选 | 默认开，可 `--tt 0` 关；测试要求开关值一致 | 性能 |
| 估值精度 | 未指定 | 热点 `float`，参考 `double`；误差 9.4e-6 | 性能 |
| 残局求解 | 可选 | 根节点可选；搜索内部只做全宽 | 避免重复求解 |
| Null Move | 第一版不要默认开 | 没有实现 | 按规定 |

## 5. 性能

复现：

```bash
cmake --build build/shuyi_prob -j 8
./build/shuyi_prob/prob_bench --mode eval --positions 50 --plies 30 --reps 10 --no-reference
./build/shuyi_prob/prob_bench --mode search --positions 20 --plies 30 --depth 5
./build/shuyi_prob/prob_bench --mode search --positions 10 --plies 30 --depth 4 --order child-eval
```

本机实测（2026-12-14）：

| 场景 | 数值 |
| --- | ---: |
| 单次完整概率估值 | 2.7–3.8 µs（随阶段） |
| 估值吞吐（纯概率） | 260k–370k /s |
| 搜索节点吞吐（depth 4–5，中局） | 250k–440k nodes/s |
| 300 ms 对局实测节点吞吐 | 见第 9 节 |
| 1 ms 预算 | 必返回合法着法（测试覆盖） |

## 6. 正确性测试

`shuyi_prob_tests`（27 个测试，62373 条断言，全部通过）覆盖任务书第 8 节：

- 逐格 `P_red + P_black + P_neutral = 1`，各项在 [0,1]，`|P| ≤ 81`；
- 热点实现与参考实现逐格一致（最大差 9.4e-6）；
- `q=0` 时退化为当前真实分差；双方无剩余棋子时等于真实分差；
- 红 9 且黑无 9 时，其十字内 `P_red=1`；双方都有 9 时该格中立；
- 颜色交换后 P、S、H 变号；8 种旋转/镜像估值完全不变；
- 无合法着法的终局返回真实分差（raw + A）；
- 增量 `crossMax`/对称性掩码在每步 play/undo 后与从零重算一致；
- 关闭选择性剪枝时，深度 2/3 的 Alpha-Beta 与独立 minimax 完全一致；
- 对称性开/关、置换表开/关的值一致；
- 1 ms 预算仍返回合法着法；搜索不修改调用方棋盘；同种子结果确定；
- 残局上下界包含 200 次随机终局；小残局精确解与 minimax 一致；节点预算被遵守。

## 7. 对抗测试

对手：`b4c32-s42012-d595499.bin` 的**合法策略 argmax**，每步只做一次前向推理，
不搜索、不用价值头选点。A = 本引擎（Probability），B = 策略 argmax。每轮一个
随机 4 手开局，红黑各下一局。

命令：

```bash
./build/shuyi_prob/prob_match \
  --model "runs/training/b4c32-blocking-20261123/models/b4c32-s42012-d595499.bin" \
  --red probability --black policy \
  --games 20 --time-ms 300 --opening-plies 4 --seed 20261214 \
  --out build/shuyi_prob/final_300ms_seed20261214.jsonl
```

结果见第 9 节"实测结果"（由实际运行填入）。评分统一用规则分 `raw + A`，`A=1.0`；
A 的视角在交换红黑后取反。

## 8. 参数扫描

在 40 ms/步、12 局（6 开局 × 2 色）下做初筛，结果见第 9 节。扫描只用于
选择默认值，最终验证使用另一个随机种子（20261214 / 777001）。已知统计量很小：
区间只用于排序，不应当作 Elo。

## 9. 实测结果

以下全部由本仓库命令在本机跑出；日志与棋谱在 `build/prob_direct/`（构建目录，
不进版本库）。机器：8 核 Windows，MinGW GCC 14.2，`-O3`，单线程。

### 9.1 吞吐

| 场景 | 数值 |
| --- | ---: |
| 单次完整概率估值 | 2.7–3.8 µs（随阶段） |
| 估值吞吐（纯概率） | 260k–370k /s |
| `prob_bench --depth 4–5 --plies 30 --order static` | 250k–320k nodes/s |
| 同位置 `--order child-eval` | 8.1k nodes/s |
| 300 ms 对局（seed 20261214） | 194,307 nodes/s（含精确残局耗时） |
| 300 ms 对局（seed 777001，旧构建） | 276,670 nodes/s |

300 ms 主对局（提交版，seed 20261214）：500 个引擎着法，26,642,880 节点，
18,394,297 次估值，4,875,012 次剪枝，TT 命中率 1.93%，精确残局 45 次，
平均深度 6.29，平均 274.23 ms/步。需要注意的是，精确残局求解的时间计入
`elapsed`，但它搜索的节点不计入 `nodes`（`exactNodes` 单独统计），所以带残局
求解的对局吞吐会低于纯搜索；固定深度 `prob_bench` 的 250k–440k nodes/s 更能
代表搜索本身的吞吐。

### 9.2 主判据：对 b4c32-s42012 的纯策略 argmax

`b4c32-s42012-d595499.bin`，每步一次前向、合法着法 argmax，无 MCTS/价值头/残局。

| 种子 | 局数 | A 胜-和-负 | A 得分率 | A 平均净胜分 | 备注 |
| --- | ---: | ---: | ---: | ---: | --- |
| 20261214 | 20 | 18-1-1 | 0.925 | +5.60 | 提交版 |
| 777001 | 20 | 18-1-1 | 0.925 | +5.05 | 同期构建 |
| 合计 | 40 | 36-2-2 | 0.925 | +5.33 | |

红黑分开：seed 20261214 红胜 9 / 黑胜 10 / 和 1；seed 777001 红胜 9 / 黑胜 10 /
和 1。40 局全部下满 54 子，没有提前终局。**按任务书的主判据，300 ms/步的引擎
击败了该模型的策略 argmax。**

### 9.3 其他纯策略对手（300 ms/步，10 局）

| 对手 | A 胜-和-负 | A 得分率 | A 平均净胜分 |
| --- | ---: | ---: | ---: |
| `models/shuyi_resnet_v1.bin`（早期网络） | 10-0-0 | 1.000 | +40.10 |
| `models/b6c96-s305983-d3226791.bin`（最新 4 MB 网络） | 1-4-5 | 0.300 | -1.30 |
| 同上，A=0.5 | 3-0-7 | 0.300 | -1.00 |
| 同上，topK=24 | 3-1-6 | 0.350 | -0.80 |

结论要如实写：本引擎明显强于早期网络和任务书指定的 b4c32 模型，但**打不过**
当前最大的 b6c96 策略 argmax（10 局 1 胜 4 和 5 负）。后者是比 b4c32 大一个
数量级的网络，策略本身已经很强；本引擎没有用任何网络。换 A 值或宽度没有改变
这个结论。

### 9.4 估值函数对照（40 ms/步，12 局/对，seed 9001）

A 为对照组，B 固定为 `Probability`；交换红黑各 6 局。

| A（对照组） | A 胜-和-负 | A 得分率 | A 平均净胜分 |
| --- | ---: | ---: | ---: |
| Static（S+A） | 0-0-12 | 0.000 | -11.67 |
| Hand（S+1.8H+A） | 1-0-11 | 0.083 | -3.17 |
| MatchedHand（S+0.55H+A） | 3-0-9 | 0.250 | -1.83 |
| PureProbability（P+A） | 0-0-12 | 0.000 | -8.83 |

`Probability = P + 0.55H + A` 对四种对照全胜。纯概率（没有手牌期权）输得最惨，
和任务书的判断一致：把高数字的战略价值分散到所有落点会让引擎过早兑现。

### 9.5 参数扫描（探索性：40 ms/步，12 局/对，A 对默认值）

宽度（A 的 topK 对 B 的 topK=12，seed 9002）：

| topK | A 胜-和-负 | 得分率 | 平均深度 |
| ---: | ---: | ---: | ---: |
| 8 | 6-2-4 | 0.583 | 5.51 |
| 16 | 3-3-6 | 0.375 | 4.86 |
| 24 | 9-0-3 | 0.750 | 4.55 |
| 全宽 | 6-1-5 | 0.542 | 3.70 |

q（对 q=0.8，seed 9003）：

| q | A 胜-和-负 | 得分率 |
| ---: | ---: | ---: |
| 0.50 | 5-0-7 | 0.417 |
| 0.65 | 7-2-3 | 0.667 |
| 0.95 | 6-1-5 | 0.542 |

λ（对 λ=0.55，seed 9004）：

| λ | A 胜-和-负 | 得分率 |
| ---: | ---: | ---: |
| 0.35 | 5-0-7 | 0.417 |
| 0.75 | 2-3-7 | 0.292 |
| 0.95 | 3-0-9 | 0.250 |

宽度和 q 的曲线在 12 局采样下不自洽（topK=16 比 8 和 24 都差），说明噪声主导，
不能据此宣称 24 更好；默认仍按任务书取 12。λ 的方向比较一致：0.55 好于 0.75/0.95，
0.35 略差，与任务书默认 0.55 相符。所有扫描种子与最终验证种子不同。

### 9.6 排序模式在等时间下的强度

`child-eval` 的节点吞吐只有 `static` 的约 1/31（8.1k vs 249k nodes/s）。在 300 ms
固定预算、8 局（seed 5150）下，A=`child-eval` 对 B=`static` 为 3 胜 0 和 5 负
（得分率 0.375，平均 275.7 ms/步）。同样的 300 ms，`static` 能多搜 3–4 层，
强度更好；默认选择 `static` 的依据是吞吐和这一组等时间对局，而不是某一局棋的
偶然胜负（8 局样本很小，只作方向性证据）。

### 9.7 复现

```bash
# 构建（独立）
cmake -S shuyi_prob -B build/shuyi_prob -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/shuyi_prob -j 8
ctest --test-dir build/shuyi_prob --output-on-failure

# 主判据
./build/shuyi_prob/prob_match \
  --model "runs/training/b4c32-blocking-20261123/models/b4c32-s42012-d595499.bin" \
  --red probability --black policy \
  --games 20 --time-ms 300 --opening-plies 4 --seed 20261214 \
  --out build/shuyi_prob/final.jsonl

# 估值对照
./build/shuyi_prob/prob_match --red static --black probability \
  --games 12 --time-ms 40 --opening-plies 4 --seed 9001

# 参数扫描
./build/shuyi_prob/prob_match --red probability --black probability \
  --red-topk 24 --black-topk 12 --games 12 --time-ms 40 --seed 9002
```

## 10. 复现与限制

- 所有随机性来自 `--seed`；开局、随机玩家、搜索排序都是确定的。
- 置换表按 `generation` 隔离，因此同一搜索不会读到上一次搜索的条目。
- 概率模型是启发式近似，不是真实最优对弈下的终局分布；不要把它解释为胜率。
- 多线程/异步 stop 接口已留出（`requestStop`），但对抗工具是单线程的。
