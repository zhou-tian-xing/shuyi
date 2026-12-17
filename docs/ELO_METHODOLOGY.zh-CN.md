# 数弈引擎 ELO 评测方法

本文说明强弱怎么量。具体排名、对局数和原始记录不写在这里：它们由
[`runs/leaderboard/`](../runs/leaderboard/) 和 [`training/README.md`](../training/README.md) 维护。

## 1. 基准与单位

- **随机走子引擎** `random` 固定为 ELO 0；其他 ELO 是相对值，不是与外部引擎可直接比较的绝对强度。
- 数值依赖对局条件：规则集、A 值、`visits`、开局分布、评估器版本都算条件。榜单按
  `(ruleset, A, visits)` 分表（目录约定见 [`training/evalconfig.py`](../training/evalconfig.py)
  的 `board_directory`），不同条件下的表不能直接相减。

## 2. 对局协议

- 两侧是各自独立的引擎进程，经协议 v2 通信（[`protocol/ENGINE_PROTOCOL.md`](../protocol/ENGINE_PROTOCOL.md)）。
  [`training/engine_match.py`](../training/engine_match.py) 与 [`training/arena.py`](../training/arena.py)
  是常用的驱动；对局报告和榜单导入见 [`training/leaderboard_import.py`](../training/leaderboard_import.py)。
- **预算只按 visits，不用墙钟时间做实验变量。** 标准预算由
  [`training/evalconfig.py`](../training/evalconfig.py) 的 `EVAL_VISITS` 给出；时间预算在不同机器上
  对应完全不同的搜索量，会让排名变成主机性能测试。时间只作为挂死保护。
- 颜色交替，并为每局派生不同的种子/开局。引擎是确定性的：不换 seed 的“多局”可能只是同一局
  重放，详见 [`conclusions/FINDINGS.md`](../conclusions/FINDINGS.md) §6。
- 终局按规则与所配置的 A 值判定，平局计 0.5 分。
- 常见的一代判据是与父代打 400 局、每方 512 visits：在胜率接近五成时约 ±17.4 Elo（1σ，
  95% 区间约 ±34）。这是常用口径而非永久常量，以训练脚本和报告记录的实际配置为准。

## 3. ELO 拟合

对局结果转化为行方得分 `s ∈ {1, 0.5, 0}`，用 Bradley–Terry / Logistic 模型：

```
P(A 得分期望) = 1 / (1 + 10^(-(R_A - R_B) / 400))
```

实现见 [`training/elo.py`](../training/elo.py)，榜单由 [`training/leaderboard.py`](../training/leaderboard.py)
生成：

- 固定 `R_random = 0`，其余评分用带阻尼的 Newton 迭代拟合；
- 拟合跑到收敛（一整轮里没有模型的位移超过 0.02 Elo），不能按固定步数截断；
- 高斯先验取很大 σ（当前实现为 2000 Elo），只用于避免全胜/全负时发散，不用于压缩实测差距；
- 95% 区间由对完整对局列表做 200 次 bootstrap 得到；
- 只有与 `random` 或其他参赛者连通的对局图才会进入拟合；来源文件记录使用的规则、A 值与 visits，
  冲突或条件不一致会被导入器拒绝。

## 4. 置信区间与读法

- 区间反映“这组对局采样”的统计不确定性，不包含引擎版本、搜索形状、时间控制、开局分布等系统误差。
- 对局数越少区间越宽；报告必须同时给出对局数和区间，不能只报点估计。
- 相邻代的差距常落在区间内，单场 400 局分辨不出一代内的进步。判一代好不好，优先看它与父代的
  直接对局；榜单用于跨代、跨架构的相对位置。
- 单对手分支接入榜单时按直接对局分差接上，已有模型点估计保持不变；多对手部分用联合拟合。
  算法与限制见 [`training/README.md`](../training/README.md) 的排行榜一节。

## 5. 预算一致性与可比性边界

- `set_visits N` 对主线引擎的各模式是唯一的搜索预算；不同实现的一个 visit 定义不同时，不得放进
  同一张表。
- 评测器本身的修复（例如 CUDA 注意力块的偏差修复）、搜索形状或评分口径的变化都会造成“评估器
  边界”：跨边界的 ELO 不能直接相减。历史事件与证据见
  [`conclusions/FINDINGS.md`](../conclusions/FINDINGS.md) §8、§9.5、§12、§13。
- 想测某个改动，控制其余条件，用独立且足够的对局数；不要用 `loss` 或验证损失代替对局判据。

## 6. 历史评测

早期（2026-11）使用进程内直接调用的 `shuyi_tournament`，在 A=+1 下测过 `random`、`mcts`、
`mcts_nn` 等引擎；其中的剪枝引擎已经移除，那批数字保留在
[`reports/ELO_REPORT.md`](reports/ELO_REPORT.md)（原始 CSV 已随 `runs/` 归档，不入库），
只属于当时的条件，不能与后来的 512 visits 榜单直接比较。现行链条使用
[`training/engine_match.py`](../training/engine_match.py)、[`training/arena.py`](../training/arena.py)、
[`training/elo.py`](../training/elo.py)、[`training/leaderboard.py`](../training/leaderboard.py) 与
[`training/evalconfig.py`](../training/evalconfig.py)。

## 7. 已知限制

- 随机基准很弱，因此其他引擎相对于它的 ELO 会很大；这不表示它们接近人类高手。
- 预算很小时 MCTS 可能还没充分展开，排名会随预算变化；预算必须写进表里。
- 模型强度取决于权重与搜索配置，而权重不在仓库中；选型和获取见 [`MODELS.zh-CN.md`](MODELS.zh-CN.md)。
- 对局数有限时区间可能很宽；保留区间是刻意的约束。
