# shuyi_prob — V5 概率领地修正 + 严格阵型协同的传统剪枝引擎

这是一套**独立于主线**的数弈（Shuyi）CPU 引擎：Negamax + Alpha-Beta、迭代加深、
Top-K 选择性宽度、棋盘对称性剪枝、可选置换表、可选的精确残局求解。

评估的整体思路是：对棋盘上每个格子估计终局时由谁控制，再把这些期望分相加；同时把双方尚未落下的棋子的点数价值单独算进去。V0 的估值是

$$
E_0=P+\lambda H+A,
$$

其中 $P$ 是逐格估计出来的概率领地期望分，$H=H_{\text{red}}-H_{\text{black}}$ 是双方剩余棋子点数之和的差，$\lambda$ 是 $H$ 的权重，$A$ 是规则里的平衡常数。默认 $\lambda=0.55$。

V4 在保持搜索、规则和概率模型不变的前提下，加入严格的高/低数字阵型协同：

$$
E_4=P+\lambda H+\gamma J+A,\qquad
J=J_{\text{red}}-J_{\text{black}},\qquad
J_s=J_{\text{realized}}(s)+0.75\,J_{\text{potential}}(s).
$$

默认 $q=0.8$、$\lambda=0.55$、$\gamma=6.0$、$A=1.0$；$\gamma=0$ 时严格退化为 V0。V4-E 是独立配置，它把 $\gamma$ 按 $1-\operatorname{clamp}((t-14)/8,0,1)$ 随手数 $t$ 衰减到 0。严格协同只考虑高数字 7、8、9 对低数字 1、2、3 的、由不可逆封锁产生的额外稳定控制格；完整定义、公式里每个符号的解释和全部边界条件见 [`docs/MODES.zh-CN.md`](docs/MODES.zh-CN.md) 与 [`docs/DESIGN.zh-CN.md`](docs/DESIGN.zh-CN.md) 第 3.5 节。

V5 保留 V4 的 $H$、$J$、$A$ 结构，但重新标定原有权重，并加入高数字的边路浪费和控制格重合惩罚：

$$
E_5=P_5+\lambda H+\gamma J+A
-\delta_e\left(E_{\text{red}}-E_{\text{black}}\right)
-c_1\left(O^{(1)}_{\text{red}}-O^{(1)}_{\text{black}}\right)
-c_2\left(O^{(2)}_{\text{red}}-O^{(2)}_{\text{black}}\right).
$$

$P_5$ 包含五项概率领地修正：不放回抽样、永久锁定格、中心/拥挤折扣、内缩四角的大数先验和跨格相关性。$E_s$ 按丢失的十字控制格数惩罚字面边路/角上的高数字；$O^{(k)}_s$ 是己方高数字两两重合 $k$ 个控制格的加权和，$k=1,2$ 使用不同系数。锁定奖励用 $w_{\text{lock}}=w_0(R/54)^p$ 随剩余棋子 $R$ 衰减。

V5 默认 $q=0.925$、$\lambda=0.55$、$\gamma=2.0$、$A=1.0$、$w_0=3$、$p=1.5$、$\kappa=0.1$、$\beta=0.5$、$\eta=0.1$、$\delta_e=1.5$、$c_1=0.1$、$c_2=0.3$。V4 仍是 $q=0.8$、$\lambda=0.55$、$\gamma=6.0$、无修正的基线；V5 不是简单改默认值，而是重新定价后的后继版本。引擎默认模式仍是 V5，V0、V4、V4-E 可显式选择。完整公式、符号定义、标定数据和实测见 [`docs/DESIGN.zh-CN.md`](docs/DESIGN.zh-CN.md) 3.8–3.9 节。

它不链接 MCTS 引擎、神经网络推理或 UI；只复用仓库里已经用 `shuyi::Position`
逐着法验证过的规则板（`shuyi_nnue/src/board.cpp`）和 `core` 的规则/计分。
唯一的例外是开发者工具 `prob_match`：它额外编译 `engine/src/nn.cpp` 里的
**纯策略 argmax 基线**，用来做"引擎 vs 网络策略"的对抗测试；不编译这个工具时，
引擎和测试仍然完整可用。

## 构建

独立构建：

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
| `shuyi_prob_engine` | 行协议前端，供主 UI 作为独立进程启动；`display=search`、`modes=v0,v4,v4e,v5`，默认 `v5` |
| `shuyi_prob_tests` | 估值、搜索、残局的单元测试 |
| `prob_bench` | 估值吞吐 / 搜索吞吐 / 与参考实现的一致性 |
| `prob_move` | 给定着一串着法，输出最佳着法、J 与搜索统计 |
| `prob_match` | 可复现的对抗测试（引擎 vs 引擎、引擎 vs 纯策略 argmax） |

## 快速使用

```bash
# 单个局面：V4，默认 gamma=6
./build/shuyi_prob/prob_move --moves "b2:9" --eval-only
# eval: P=1.0412 ... J=+0.7500 ... gammaJ=+4.5000 total_red=1.5912

# V0 对照
./build/shuyi_prob/prob_move --moves "b2:9" --gamma 0 --eval-only

# 估值与搜索吞吐
./build/shuyi_prob/prob_bench --mode both --positions 40 --plies 30 --reps 20 --gamma 6

# 置换表按阶段（剩余 5-12 子优先看）的收益；关闭精确求解以隔离普通搜索
./build/shuyi_prob/prob_bench --mode tt --positions 20 --depth 5 --exact-pieces 0

# V5 对 V4，等时间 100 ms/步（V5 的默认修正已内置在 v5 别名里）
./build/shuyi_prob/prob_match --red v5 --black v4 \
  --games 40 --time-ms 100 --seed 20261215

# 用随机合法补全校准概率模型（不进入搜索热路径）
./build/shuyi_prob/prob_bench --mode calibration --positions 30 --plies 32 \
  --reps 100 --no-replacement 1

# V4 对 V0，20 ms/步，24 局，空盘/2/4/6 手随机开局
./build/shuyi_prob/prob_match --red v4 --black v0 \
  --games 24 --time-ms 20 --opening-plies 4 --seed 22004

# V4 对任务书指定的 b4c32 纯策略 argmax，300 ms/步
./build/shuyi_prob/prob_match \
  --model "runs/training/b4c32-blocking-20261123/models/b4c32-s42012-d595499.bin" \
  --red v4 --black policy \
  --games 20 --time-ms 300 --opening-plies 4 --seed 20261214 \
  --out build/shuyi_prob/match.jsonl
```

## 作为主 UI 的引擎

`shuyi_prob_engine` 是同一套搜索的行协议前端（`protocol/ENGINE_PROTOCOL.md`）：

```bash
cmake --build build/shuyi_prob --target shuyi_prob_engine
# UI 的 引擎 → 传统引擎 → V0 / V4 / V4-E / V5，默认 V5
```

它只发布深度优先搜索真正有的东西：

```json
{"engine":"shuyi_prob","mode":"v5","turn":"red","visits":1500,"nodes":1500,
 "depth":4,"has_score":true,"score":1.636,"best":"b2:9","elapsed_ms":18,
 "pv":["b2:9","f4:1","g3:2","d3:1"]}
```

没有 `winrate`、没有 `moves`、没有 `cells`。`capabilities` 明确写
`display=search`，主 UI 因此显示“最优着法 / 主变 / 搜索量 / 层数 / 分值”的
搜索面板，而不是空的 MCTS 面板；`modes=v0,v4,v4e,v5` 让 UI 生成四个模式项，默认 `mode=v5`，
`stateless=1` 说明每次 `analyze` 都从头搜索，`visits` 是本次的节点上限
（`0` = 不限，直到 `stop`）。不限量时它仍会逐层、并在搜索中约每 100 ms
发布一次 `info`，所以窗口在停止前就能看到节点数、层数和主变在变；`stop`
之后最后一份 `info` 仍会发出，窗口保留它。

协议冒烟：

```bash
python shuyi_prob/tests/prob_engine_smoke.py build/shuyi_prob/shuyi_prob_engine.exe
```

`prob_match` 的 `--red` / `--black` 接受：

```
v0 | v4 | v4e | v5                             # 四种配置；v5 是默认
static | hand | matched | pure | probability   # V0 的估值对照
policy                                        # 网络策略 argmax，一次前向/步
random                                        # 均匀随机（基准）
```

`probability` 默认仍是 V4 的 `gamma=6` 且不打开修正；要跑 V5 请用 `v5` 别名，
要跑 V0 请用 `v0` 或 `--gamma 0`。
`--gamma G`、`--early-only 0|1`、`--red-gamma G`、`--black-gamma G` 可分别覆盖；
`--order-plies N` 控制 V4 精确排序的层数（默认 1，即只对根节点候选做完整 V4
排序；更大的值更慢但排序更深）。

每轮的随机开局只生成一次，然后用同一开局下两局、交换红黑，所以先后手偏差在
比分里抵消。`--seed` 固定后，开局、随机玩家、搜索（置换表按 `generation` 隔离）
全部可复现。`--max-evals N` 给出固定的叶/排序估值调用预算，`--max-nodes N` 给出
固定节点预算，`--time-ms T` 给出固定墙钟预算。

## 实测摘要

以下是对应开发阶段的实测快照（当时的构建与种子），不代表阅读时的最新状态；验证时以
[`docs/DESIGN.zh-CN.md`](docs/DESIGN.zh-CN.md) 与 `results/` 为准。完整数字、命令和棋谱路径见
[`docs/DESIGN.zh-CN.md`](docs/DESIGN.zh-CN.md) 第 3.8–3.9 节和第 9 节。

- V4 对 b4c32 纯策略 argmax，300 ms/步，两个种子共 40 局：**38 胜 1 和 1 负，
  得分率 0.9625，平均净胜 +7.00**；V4 平均第 5.15 手使用第一枚 9（策略 argmax
  为 16.45 手），直接修正了 V0 过度保留 9 的行为。
- V4 对 V0，300 ms/步，20 局（seed 20261216）：**19 胜 0 和 1 负，得分率 0.95，
  平均净胜 +3.70**；平均深度 6.47，220,793 nodes/s。
- V4 对 V0，20 ms/步，gamma 扫描 {0,1,3,6,9}：独立验证种子上 gamma=6 为
  17-0-7（0.708），gamma=9 为 20-3-1（0.896）；扫描与验证的种子不同。
- V4-E 对 V0，20 ms：16-5-3（0.771）；V4 对 V4-E：12-3-9（0.562）。
- V4 对 b6c96 纯策略 argmax，300 ms，10 局：**0 胜 1 和 9 负（0.05）**；
  V4-E 为 2-0-8（0.20）。这项**没有提升**，如实记录，不能宣称 V4 普遍强于网络。
- 固定估值预算（3000 evals/步，关闭精确残局）：V4 gamma=6 对 V0 为
  18-3-3（0.8125）；gamma=9 为 11-11-2（0.6875）。
- 本机配对基准（同一轮旧构建/优化后构建）：完整 V4 估值从 7.3–8.3 µs 降到
  5.0–5.1 µs；固定深度 5、24 手、40 个局面的 V4 从 161k–199k 提到 210k–255k
  nodes/s，V0 从 173k–254k 提到 221k–278k nodes/s。
- 置换表分阶段测试（`--mode tt`，关闭精确残局）：固定深度 6 下，开局到 5–8 子
  各阶段节点节省约 39%–46%；5–12 子范围中，9–12 子节点节省 40.1%，5–8 子
  38.9%（10 个局面/阶段）。5–8 子默认由精确求解器接管，其上下界置换表也把
  20 个局面中的求解数从 13 提到 14，精确节点减少约 15%。
- V5（默认，详见设计文档 3.8–3.9 节）：在五项概率领地修正之外，加入边路高数字
  丢失控制格惩罚、控制格重合分级惩罚，并把 $q$ 调到 0.925、$\gamma$ 调到 2、
  锁定奖励改为指数 1.5 的进程衰减；$\lambda$ 仍为 0.55。新版 V5 对第一轮 V5，
  固定深度 4、100 局（seed 20261215）为 **64 胜 7 和 29 负**，旧版得分率 0.325。
- V5 对 V4 的等时间对局：100 ms/步、40 局（seed 20261215）V5 为 **37 胜 0 和
  3 负**，V4 得分率 0.075，V5 平均深度 5.86、305,589 nodes/s；300 ms/步、
  20 局（seed 20261216）V5 为 **13 胜 4 和 3 负**，V4 得分率 0.2500，V5 平均
  深度 6.92、346,430 nodes/s。代价是完整估值从约 2.65 µs/次升到 5.74 µs/次；
  固定深度 5 的搜索吞吐从约 304k nodes/s 降到 204k nodes/s。

## 文档

- 设计与全部结果：[`docs/DESIGN.zh-CN.md`](docs/DESIGN.zh-CN.md)
- 四种模式的原理与强度（可单独阅读）：[`docs/MODES.zh-CN.md`](docs/MODES.zh-CN.md)
- 完整棋谱与复现命令：[`results/v4/README.md`](results/v4/README.md)
- 规则与 A 值：[`../docs/RULES.zh-CN.md`](../docs/RULES.zh-CN.md)、
  [`../docs/A_VALUE_ANALYSIS.zh-CN.md`](../docs/A_VALUE_ANALYSIS.zh-CN.md)
