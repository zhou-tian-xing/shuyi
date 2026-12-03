# 搜索的效用函数（search.utility）

引擎在启动时读 `config/shuyi.cfg`（复制到可执行文件旁边，或 `--config PATH`）：
**搜索最大化什么** 是引擎属性，不是协议命令，前端不能在行棋中间改它。
三个取值：

| `search.utility` | Q 是什么 | 探索常数 | 出处 |
| --- | --- | --- | --- |
| `winloss` | 胜率，[0,1] | `search.cpuct`（1.7） | 本引擎原来的做法 |
| `score` | 评分头的目差 / `score.scale` | `search.score_cpuct`（0.25） | numerith_onnx 那条路线 |
| `mixed` | 两项加权和，[0,1] | `search.cpuct` | **默认**，KataGo 的形状 |

`mixed` 的定义（`engine/src/mcts.cpp::edgeUtility`）：

```
u = ( W·胜率  +  S·(0.5 + 0.5·tanh(目差 / score_scale)) ) / (W + S)
```

除以 `W + S` 是为了让 u 始终落在 [0,1]：这样 `search.cpuct` 在 `winloss` 和
`mixed` 下是同一个意思，不用为两种单位记两个常数。

## 为什么默认是 mixed 而不是 winloss

在一路赢定的局面里，每一手都读 0.99，**胜率项分不开手**，搜索只能靠先验摊开
访问——这正是"5k 访问摊给 8 个候选、PV 只有 3 手"的来源。目差项在那里仍然分得开。

实测（gen_008，同一局面 `red f5 1, black a1 1`，nopass，A=+1，**同样 600 visits**，
CPU 引擎，只换 `search.utility`）：

| | 首选手占总访问 | 等效候选数 | 头五手胜率极差 | PV |
| --- | --- | --- | --- | --- |
| `winloss` | 0.310 | 4.8 | 0.136 | 3 |
| `mixed` | 0.504 | 3.4 | 0.318 | 2 |
| `score` | 0.988 | 1.1 | 0.194 | 8 |

2500 visits 时 `winloss` 是 0.269 / 7.4 / 0.007 / 3（访问越多摊得越开，符合预期），
而 b6c96 在同样预算下是 0.989 / 1.1 / 0.212 / 6。

## 为什么不能因此就改成 `score`

上面那张表量的是**集中度**，不是**棋力**。集中不等于对：一个自信而错误的价值
会让访问同样集中。判断哪个效用更好，唯一的标准是同一个模型、同样预算下**对下**。

所以 `mixed` 是默认，`score` 留给要复现 numerith_onnx 口径的场合；要把默认改成
`score`，必须先用下面的方式赢下对比，再改 `config/shuyi.cfg`。

## 怎么证明

同一个模型、同一张卡、同样的 visits，A 侧和 B 侧只差 `search.utility`，下 N 局：

1. 复制两份 config，只改 `search.utility`（A：`mixed`，B：`score`；或 `winloss`）。
2. 用引擎协议各起一个进程（`shuyi_engine --config A.cfg` / `B.cfg`），
   交替先后手，每步 `play …` 之后 `genmove`，记录胜负。
3. 400 局给出的胜率标准误约 2.5%（约 ±17 Elo），所以结论要在 400 局以上，
   并且把局数、visits、config 摘要一起记进报告。

`training/probe_search.py --score-search` 可以在单个局面上快速看集中度，
它是**筛选**工具，不能代替上面这一步。

## 相关代码

- `engine/include/shuyi/engine.h` — `SearchUtility` 与三个权重字段
- `engine/src/mcts.cpp::edgeUtility` — 三种模式的取值
- `engine/src/config.cpp` — 文件解析（未知键报错并列行号）
- `engine/tests/test_config.cpp` — 解析与默认值的钉子
