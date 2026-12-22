# 训练手册（数弈）

这份文件是训练相关的**唯一入口**：原则、流程、评估口径、以及每次改进的记录。
改训练相关的东西时，先把改动写进第 6 节的记录，再改代码。

文件都在这个目录下（`training/`），需要完整文件地图看
[../docs/MAINTAINERS.zh-CN.md](../docs/MAINTAINERS.zh-CN.md)：

| 要做什么 | 用哪个文件 |
|---|---|
| 跑一代代训练 | `pipeline.py`（编排）、`train_model.py`（训练器） |
| 产自对弈数据 | `../tools/selfplay/selfplay_gpu.cpp`（C++/CUDA，不随产品发布） |
| 横评与 Elo | `arena.py`（异构玩家）、`elo.py`（拟合/合并）、`cross_eval.py`（合成一张表） |
| 标定 A值 | `avalue.py` |
| 评测预算常量 | `evalconfig.py`（`EVAL_VISITS`，**唯一**允许的预算来源） |
| 计分互校 | `rule_probe.py`（独立实现） |
| 目标分布闸门 | `target_stats.py` |
| 把服务器产物拉回本地 | `pull.py` |
| 模型选型与网络设计 | [../docs/MODELS.zh-CN.md](../docs/MODELS.zh-CN.md) |

---

## 1. 两条硬性原则（用户定，不要违背）

### 1.1 顺序训练，持续停滞时检查训练方法、数据和模型

每代用上一代生成新数据并更新同一条训练链，竞技场只观测结果。`run_session.sh` 默认用起点模型和固定开局做 100 局/代，可通过 `ARENA_REFERENCE` 指定另一个参照。相同参照与配置下，连续 10 次评测没有超过上次记录的新高 20 Elo，manifest 会写 `plateau_review`。阈值可用 `--plateau-generations` 和 `--plateau-margin` 调整。增长不明显时的实验顺序见[棋力提升计划](../docs/plans/NEXT_STEPS.zh-CN.md)。

### 1.2 ELO 永远以"随机落子 = 0"为基准，高胜率用相对 ELO 表达

评分不是"赢了上一代多少"，也不是 `val_loss`，而是同一池子里的 Elo 标定：

- `random`（均匀随机）**固定为 0**，不参与拟合；其他模型的分 = 相对随机落子的 Elo。
- 比较不同 run 和架构时，保持规则、A 值、visits 和评测参照一致。
- 接近 100% 胜率时不要写"100%"，写**相对 ELO 与下界**（如 `≥ +900`）：
  全胜样本没有失败可重采样，bootstrap 区间会退化，此时只有下界是诚实的。
- 实现：`training/elo.py --anchor random`；`training/arena.py` 自动加入 random 锚点。

绝对 Elo 依赖参赛池和先验，**只有同一池内的差距有意义**。

---

## 2. 数据从哪来

一个二进制，五种模式（`tools/selfplay/selfplay_gpu.cpp`，C++ 树 + 批量 CUDA）：

| 阶段 | 命令 | 作用 |
|------|------|------|
| 引导 | `--mode random` | 随机对局，只教价值头；policy 目标老实地均匀 |
| 引导 | `--mode oneply` | 一层**全宽**价值扫描：每个合法着法走一步、用价值网评估，`p ∝ exp((Q-max)/T)`，`T=0.5·std(Q)` |
| 主循环 | `--mode selfplay --visits N` | Dirichlet-MCTS 自对弈，根访问分布作 policy 目标 |
| 评估 | `--mode match` | 换色对局，GPU 上跑 |
| 评估 | `--mode serve` | 走行协议，和 CPU 引擎同池对战 |

为什么先 oneply：开局分支是 729（81 格 × 9 个数字），400 次访问摊下去只有 0.5~1.2 次/着法，
目标几乎等于先验顺序；实测 128 visits 在**阻挡规则**下 `cell_ratio` 已经 0.557，
而经典规则 400 visits 全宽根是 0.846（1.0 = 只区分"下哪个数字"）。

`visits` 的规则：**≥ 20 × root-k**；先验没变尖之前保持 `--root-k 0`。

---

## 3. 每代都过闸门（训练之前）

`training/pipeline.py` 在训练前检查目标分布，不达标直接失败（不浪费训练时间）：

| 指标 | 默认阈值 | 含义 |
|------|---------|------|
| `cell_ratio` | ≤ 0.90 | 目标能否区分格子；≈1 就是"只知道下哪个数字" |
| `max_prob × legal` | ≥ 2 | 峰值至少 2 倍于均匀 |
| `entropy / ln(legal)` | ≤ 0.97 | 别太接近均匀 |

被拒时错误信息会说明该调什么（提高 visits/root-k，或加大 gen0）。

---

## 3.4 按窗口定规模：`training/run_session.sh`

租来的卡有一个固定的钟，**窗口决定能跑几代，模型规模决定每代要多少数据和多少步**。
这两件事不该由手输的数字决定——375 局/代的教训就是手输。

```bash
HOURS=10 MODEL=runs/training/<run>/models/b6c96-s25920-d258451.bin \
RUN_NAME=b6c96-nopass-20261125a bash training/run_session.sh
```

| 步骤 | 做什么 |
| --- | --- |
| 探针 | 用真实模型、真实 visits 跑 24 局，测出这台机器的 `games/s` |
| 定规模 | `training/budget.py`：目标步数 = 10,000 × (M/1.03)，训练量按回放窗口 ×1.8 计，再算「几代 × 每代几局 × 几个 epoch」，写进 `plan.json` |
| 跑 | `pipeline.py ... --max-hours H`：只**在代与代之间**停，剩的时间不够下一代的 1.15 倍就收尾，manifest 里记 `stopped_early` |

`budget.py` 的算术有单测（`training/tests/test_budget.py`，进 ctest）：一代达不到计划的最低局数（默认 2,000 局）直接
报错，不会悄悄缩成"跑着像训练、其实是噪声"的小代。

---

## 3.5 排行榜：`training/leaderboard.py`

从本地仓库运行 `python training/sync_server.py`，可用与 `check_server.py` 相同的 SSH 配置同步当前训练链。模型正式命名后即可同步权重和训练日志，评测发布后会同步代际记录、评测报告和 512 visits 榜。各架构使用对应的本地归档目录。新模型会校验 SHA-256，已有榜单记录冲突时会报错。用 `--run` 指定服务器上的其他训练目录，通用目录拉取仍可用 `pull.py`。

`b8c768nbt3tf` 的主干是 8 个 768→256→768 的外层残差块，每块含 3 层 Pre-RMSNorm / SwiGLU Transformer；普通模型用 SHUYINN5 版本 8，带搜索价值/误差头的 uncertainty 模型用版本 9。基础输入为 40 平面、24 维全局量，训练使用 `--arch nbtft --nested-tf --input-planes 40 --a-cond`。2026-12-17 起从 gen_004 增加[绝对拥有输入](../docs/ABSOLUTE_OWNERSHIP.zh-CN.md)：41 平面、25 维全局量（`SHUYINN5` 特征版本 4，训练时 `--input-planes 41`），旧 40 平面与 42 平面广播模型仍可读。新训练目录中将 `nested_tf_from` 设为 `gen_000`，并用 `MODEL` 指向 teacher。若完整 teacher 语料已放在 `gen_000/selfplay/shard_000.bin`，恢复脚本会直接冷启动训练，累计 `s/d` 以 teacher 为基准，随后切换为同架构热启动。

同一条服务器训练链切换架构后，本地会按模型名前缀存入独立目录，沿用原运行后缀和世代编号。比如 `gen_029` 起的 `tf3-b15c512nbt2` 模型会进入 `runs/training/tf3-b15c512nbt2-nopass-20261208/`，该目录有自己的 `generations.jsonl`。已同步到旧目录的世代会在校验模型后迁移。跨架构的评测仍进入共用的 512 visits 榜。

榜单把只和一个对手交手的分支按直接对局分差接到对手的评分上。加入这种分支时，已有模型的点估计保持稳定。有多个对手的部分继续用 Bradley–Terry 拟合。

每种评测配置生成一张二维 CSV，`runs/leaderboard/<规则>/komi_<A>/matches_<visits>.csv`：

```
model,random,b4c32-s5960-d80938,b6c96-s13520-d183077
random,—,0-0-120,0-0-120
b4c32-s5960-d80938,120-0-0,—,87-0-33
```

格子是行方对列方的 `胜-和-负`，空格表示没打过。修改对局来源后重新导入即可刷新。

```bash
python training/leaderboard.py                 # 默认 nopass，A=+0.5
python training/leaderboard.py --legacy        # 查看历史表
python training/leaderboard.py --visits 128    # 只看一个预算
python training/leaderboard.py --anchor b4c32-s5960-d80938   # 换锚（没有 random 时）
python training/leaderboard.py --all           # 连只有引擎种类的表也显示
```

算法就是 `elo.py` 的同一套：逻辑回归最大似然 + 高斯先验，**锚钉在 0**（默认
`random`），附 200 次 bootstrap 的 95% 区间。每个 `visits` 一张表、各算各的，
**从不混预算**。先验 σ=2000（弱），迭代以"单轮最大位移 < 0.02 Elo"判收敛——
按固定步数停会悄悄给出偏小的分差，见 [ELO 方法](../docs/ELO_METHODOLOGY.zh-CN.md) §3。

**新数据怎么进表**（跑一次预算 = 一批对局 → 填进那张预算的表）：

```bash
# 1) GPU 机器上：所有模型两两对局，一局一对、颜色交替，直接落 pair JSON
python training/roundrobin.py --visits 128 --games 20 --out runs/eval/v128
# 2) 拉回本地
python training/pull.py --remote /root/eval/v128 --local runs/eval/v128
# 3) 按规则、A 值和预算填表
python training/leaderboard_import.py
# 4) 算分
python training/leaderboard.py --anchor b4c32-s5960-d80938
```

**只补新模型，不重测整张表**：新一轮训练产出的十几个模型只需要连到已有的梯子上。
`--pair 甲:乙` 指定要下的对局（可以给多个），`--models` 可以给多个目录（模型就放在
产出它的 run 目录旁边）：

```bash
# 1) GPU 机器上：只下"新模型串成的链 + 几场跨段对局"
python training/roundrobin.py --binary build/shuyi_selfplay_gpu \
    --models runs/training/<旧run>/models runs/training/<新run>/models \
    --pair b6c96-s179866-d1959110:b6c96-s190747-d2064759 \
    --pair b6c96-s190747-d2064759:b6c96-s201223-d2170403 \
    --visits 64 --games 300 --out runs/eval/new64
# 2) 拉回、加进那张已经在用的表（历史对局的来源文件多半没有评测条件标记，
#    重建只会得到空表，所以这里是"往表里加"，不是"按来源重建"）
python training/leaderboard_import.py --into runs/leaderboard/matches_64.csv \
    --root runs/eval/new64
# 3) 算分
python training/leaderboard.py
```

`--into` 的规矩：表名决定预算（`matches_64.csv` 只收 64 visits 的对局），一次只收
一种规则 + A 值，找不到模型文件的名字直接停。它把每个来源文件记进
`matches_64.csv.sources.json`：重跑同一批数据不会翻倍，重测同一个文件会**替换**它自己
那份（两半对不上就停，说明表被手工改过）。旧表没有这个账本，第一次 `--into` 会新建。

`roundrobin.py` 一个进程就能吃满整台机器的 CPU（实测 8 核全占），所以
`--workers` 默认 1；要并行必须给每个进程 `OMP_NUM_THREADS=1`，否则互相抢核，
总吞吐反而掉十几倍（64 visits 实测：单进程 7.9 局/秒，4 进程不断言 0.8 局/秒）。

`--anchor <模型>`：没有 `random` 的表，用池里最弱的那个当 0 分。**但只有 `random`
当锚才是绝对棋力**：它和搜索量无关，所以换预算不会把零点挪走。用别的锚，池子整体
变强时所有分数会一起"掉"，那是锚在动，不是模型变弱。

所以每张表都应该有 `random`：`roundrobin.py --random-anchor` 让每个模型都和均匀随机
`--random-anchor` 只给**梯子最下面那一档**加一场对随机（不算全场都打）：随机的分数
与搜索量无关，所以它是唯一不动的 0 分；其余各档的绝对分由梯子逐档累加出来。
40 局全胜只能读出下界（40-0 的 95% 下界约 +508），`leaderboard.py` 会把整张表按这个
下界平移，并在表头写明"这是保守下界"；某一档真的输过几局时，那就是点估计。

导入器把来源和对应结果记在 `runs/leaderboard/scoped_sources.json`。重复导入同一路径只计一次，原处更新结果会替换记录。两侧预算不一致的报告不能写入 Elo 榜。缺少完整评测配置的历史数据继续保留在原榜下。

**同权重、不同预算**（判断"多给算力值不值"最干净的办法，不需要锚）：`--visits-b`
让两侧用不同的访问数，权重完全相同：

```bash
shuyi_selfplay_gpu --mode match \
    --model runs/training/b4c32-blocking-20261123/models/b4c32-s42012-d595499.bin \
    --model-b runs/training/b4c32-blocking-20261123/models/b4c32-s42012-d595499.bin \
    --visits 64 --visits-b 256 \\
    --ruleset nopass --komi 0.5 --games 200
```

实测（MX350，200 局）：64 visits 对 256 visits 是 **76-124**，即 4 倍算力值约 +85 ELO。
注意预算是跟**玩家**走的，不是跟颜色：先把这条写错过一次，按颜色分会把两侧的
预算对调，结论正好反过来。

表本身会说它哪里不成立：

- 没有锚的表 → 分数只与池内均值可比，不是"比某物高多少"；
- 分成互不对局的几组 → 组间的分数是任意定的，只有组内比较有意义
  （补一场跨组对局就能连上，几十局就够）。

历史评测（32/96/512/800/1024）是一次性从旧 arena JSON 导入的，名字按
`rename_models.py` 之后的累计名对齐；**64 visits 那张因此被整张重建过**：旧格子
自相矛盾（同一对局两个三角给出相反结果），和 2026-11-24 新跑的数据也冲突
（旧表说 `b4c32-s5960` 13-7 赢 `b6c96-s2800`，新的 2100 局表说 0-20）。跨 run 的
旧 JSON 只能当历史参考，以 `runs/eval/` 里按文件名直接产出的数据为准。

## 3.6 改名字：`training/rename_models.py`

`s`/`d` 是**整条链**的累计值：接着 `b4c32-s34760-d470705` 训出来的 gen0 是
`-s36776-`，不是 `-s2016-`。`pipeline.py` 现在从 `--init-model` 的名字里读出起点
（读不出来就报错，而不是从 0 重新数），`rename_models.py` 负责把历史文件对齐：

```bash
python training/rename_models.py            # 只打印计划
python training/rename_models.py --apply    # 改名并同步更新 manifest 里的路径
```

## 3.7 打包与发布：`release/build_packages.py`

发布包由 [`release/build_packages.py`](../release/build_packages.py) 打包并验证；它支持
界面包、CPU/CUDA/ONNX/传统引擎包与源码包，`--model` 指定随界面包分发的权重（不指定则不带）。
旧的 `release/build_release.py` 是早期脚本，已被它取代。具体参数见脚本本身的
`--help` 与 `release/NOTES-*.md` 的发布说明。

## 4. 横评（所有线路、所有模型）

### 4.1 预算只有一个数字：visits

评估看的是**模型**，所以每一步的搜索量必须固定、与机器无关。**不看时间**：同一句
`--time 80` 在 3080 和 MX350 上是完全不同的访问数，那样测出来的是主机性能，不是棋力。
唯一允许的预算是 `training/evalconfig.py` 里的常量：

```python
EVAL_VISITS = 512      # 每一步、每个参赛者，都用这个数
```

一个"visit"是什么，按参赛者类型定义（这就是全部契约）：

| 参赛者 | 1 visit = |
|---|---|
| `gpu:<model>` | 一次树搜索模拟 = 一次批量 CUDA 前向 |
| `mcts_nn:<model>` | 一次树搜索模拟 = 一次 CPU 前向 |
| `mcts` | 一次树搜索模拟 = 一次 rollout |

实施细节（都是为了让数字可复现）：

- `shuyi_engine` 的 `set_visits N` 是搜索预算；主线引擎按访问次数计，不按时间。
- `arena.py` 里 `--time` 只保留为**挂死保护**（默认 1 小时，正常永远不会触发），
  `--hang-guard-ms` 可调。它必须永远晚于访问预算触发，否则表就变成主机性能表。
- `elo.py --report` **拒绝合并预算不同的矩阵**（旧表 96/128/192 混着合并过，那是错的，
  现在直接报错退出）。

### 4.2 跑法

```bash
export OMP_NUM_THREADS=1     # 必须：多个 serve 进程各吃满线程会假死
python training/arena.py --players random mcts \
    mcts_nn:runs/training/b4c32-blocking-20261122/models/b4c32-s34760-d470705.bin \
    gpu:runs/training/b4c32-blocking-20261122/models/b4c32-s34760-d470705.bin \
    --games 6 --visits 512 --komi 1.26 --ruleset blocking --workers 2 \
    --out runs/probes/arena/blocking512/table.json
python training/elo.py --report runs/probes/arena/blocking512/table.json --anchor random
```

- 每局记录全部着法，终局分用 `training/rule_probe.py` 的计分函数算（和引擎同一公式）。
- 结果 `runs/probes/arena/<ruleset>.json` 可直接喂给 `elo.py --report`（可传多份，预算必须一致）。
- 样本量：50% 附近，20 局 ≈ ±20pp、60 局 ≈ ±12pp、200 局 ≈ ±7pp、400 局 ≈ ±5pp。
  **每对少于 60 局的表只用来排序，不要比小数点。**

### 4.3 512 visits 的实际成本（实测）

| 参赛者 | 每步 | 每局（~52 手） | 机器 |
|---|---|---|---|
| `gpu:*` | ~0.19 s | ~10 s | 本机 MX350 |
| `mcts` | ~15 ms | ~0.8 s | 本机 CPU |
| `mcts_nn:*`（b4c32，CPU 前向 ~3.6 ms/次） | ~1.9 s | **~100 s** | 本机 CPU |

→ GPU 线路和 MCTS 线路在 512 visits 下都能跑完整表；CPU 版的 MCTS-NN 每局 ~100 s，
只够跑少数几对（GPU 上同样 512 visits 只要 10 s）。这不是预算问题，是 CPU 前向的固有限制——
所以**不要**为了让它跑快而给它更少的 visits，那样表就不可比了；要么接受它贵，要么上 GPU。

---

## 5. 规则隔离（多套规则并行）

- 模型 `SHUYINN3`、数据 `SYSELF3` 都带 `ruleset` 字节；**加载时双向校验**，
  阻挡模型配经典规则直接拒绝。
- 旧文件用 `training/model_migrate.py --ruleset classic` 显式升级（只改头，不动权重）。
- v2 的 37 平面文件（side 平面写在 36 的旧布局）会被拒绝——那批权重不能用。
- 目录 `runs/training/<arch>-<ruleset>-<YYYYMMDD>/`，模型名
  `b<blocks>c<channels>-s<steps>-d<data>.bin`（规则集在模型头里，不进名字）。

---

## 6. 改进记录

> 以下按日期倒序记录当时的测量与决策。条目里的“现在/当前/最新”均指该条日期；
> 模型名、吞吐、局数和排名会随训练变化，实时榜单看
> [`runs/leaderboard/leaderboard.md`](../runs/leaderboard/leaderboard.md)。

### 2026-12-22 · 方案 A 取消代数上限持续训练

方案 A 的 gen_001～gen_003 分别取得 +75.9、+26.1、+36.6 Elo；初次四代试验完成后，原 `GEN_LIMIT=3` 使服务正常退出。自 gen_004 起改为 `GEN_LIMIT=0`，且不设置 `DEADLINE`，不再按代数或时间自动停止。训练服务只能由用户明确要求启动或停止，代理不得自行启停。

### 2026-12-20 · 方案 A 以当前输入和双搜索头冷启动

B 方案 `b8c768nbt3tf` 在 gen_009 后暂停，gen_010 已生成的部分自对弈分块保留但暂不训练。新 run `tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220` 的 gen_000 直接复用 B gen_009 的完整 `shard_000.bin`（符号链接，524,237 个局面），不重新生成教师语料，也不加载不兼容的 B 权重。计划先跑冷启动 gen_000 和后续 gen_001～gen_003，共四代。

方案 A 使用 `wide_arch_from=gen_000`，保持当前 42 平面 + 25 全局量输入，训练 512 通道、12 个 NBT2 + 3 个 Transformer 的宽头网络。双搜索头不再借用只表示 B 主干的 v9：带 searchValue/searchError 的 A 导出为 `SHUYINN5` v10，B 继续使用 v9，无搜索头 A 继续使用 v7。训练器、Python 保存/加载和 CPU/CUDA 引擎均支持 v10；后续自对弈继续使用 uncertainty weighting、回升复核和分歧复核。

冷启动 gen_000 为 16 epochs、LR `1e-3`、micro-batch 128，searchValue/searchError 权重均为 0.25。`oneway_step.sh` 对语料符号链接使用 `stat -L`，避免把链接自身长度误记成零行；`training/check_server.py` 默认指向新 A run。随机模型 CUDA/CPU 对拍、真实 gen_009 语料两步短训练、架构与训练测试以及 MSVC + nvcc 构建均已通过；这些只证明实现和标签链路正确，不预先声称棋力收益。

### 2026-12-20 · 困难局面分歧复核与自动接管

在原有回升复核入口上增加模型—搜索分歧复核，复用 `--rebound-visits`，不增加训练脚本参数或改变 `SYSELF7` 格式。每个自对弈分块分别计算 surprise 和根 search error 的 q90；两者都不低于各自 q90、可写训练行且仍能补 visits 的根成为候选，按 `surprise × search error` 排序，每块最多复核 8 个。没有 search error 头的旧模型不增加网络前向，只走原回升路径；精确求解成功的尾盘不进入分歧复核。

回升与分歧共用每条主线或分支最多两次付费复核。复核保留原树，目标取复核预算、普通预算和满算预算的最大值，写出的 policy 和 `rootValue` 都在补搜完成后重新计算；主 value、终局 score 和 ownership 仍由真实终局或精确解标记。复核行沿用 surprise 写入上限，并保证至少写一次。`HARD_REVIEW` 和 `DIVERGENCE` 记录额外 visits、复核耗时、目标变化、top-1 变化、策略 KL、根值变化以及 search error 异常；`REBOUND` 原统计保留。

Windows 验收使用 ASCII junction 构建树中的 MSVC + nvcc，实际编译 CUDA 引擎和 `shuyi_selfplay_gpu`，并运行 `searchcheck`、v5 CUDA parity 和相关引擎测试；MinGW CPU 测试只能补充。部署时在独立目录构建和检查，看守过程等待 gen_008 当前自对弈 PID 自然退出，再原子替换 `build/shuyi_selfplay_absolute_ownership`。后续代际的新进程因此自动启用分歧复核，不打断 gen_008 的语料生成、训练和评测。方案见[困难局面复核](../docs/plans/HARD_SAMPLE_REVIEW.zh-CN.md)。

### 2026-12-19 · 回升复核接入后的两代结果

s1415051（gen_005）生成 gen_006 数据时接入针对尾盘“已分”误判的回升复核。gen_006 的日志显示 `continuation preserved=2048/6000`，续跑 3952 局启用；gen_007 的 6000 局全部启用。复核统计：gen_006 候选 1142、复核 1074、确认 815、额外样本 1545 条、精确求解反例 6 次；gen_007 对应 1817、1715、1270、2396 条、10 次。

gen_006 对 s1415051 为 206–194（+10.4 Elo），gen_007 对 gen_006 为 213–187（+22.6 Elo）；榜上 s1415051、gen_006、gen_007 以 +4256、+4266、+4289 占据前三。gen_006 只有 3952/6000 局启用复核，gen_007 才是全量复核语料。详细记录见[演进日志](../docs/reports/EVOLUTION.zh-CN.md) 的 2026-12-19 条。

### 2026-12-18 · 胜率回升复核与采样

在训练目录写入 `rebound_surprise_from` 启用，例如 `gen_006`。默认 `REBOUND_VISITS=512`，设为 0 可以关闭。进入「胜负已分」要求同一颜色连续 5 手的根胜率达到 95%。根值以红方视角比较，走子方视角只用于训练标签。

原领先方胜率降到 90% 或以下时复核，覆盖回到 10%–90% 以及直接反转到另一端。复核在尚未走子时补到复核预算与正常满算预算的较大值，已有访问计入，每条主线或分支最多两次需要额外搜索的复核。确认回升后退出「胜负已分」，写下当前足额搜索的目标，并给当前局面和紧前一手已有的满算样本各增加一条，每条路径最多增加四条。未保存的上一手快搜目标不补写。短期 value 用复核后的根胜率，终局胜负、分差和控制仍由各自路径的终局标注。

精确求解成功的尾局样本继续每局面写一条。若完整求解给出的赢家与先前「胜负已分」判断不一致，或求得和棋，紧前一手已有的搜索样本也按同一上限增加一条。语料格式仍为 `SYSELF7`。`REBOUND` 日志记录候选、复核、确认、额外访问、额外样本和精确求解反例。复核前后对实际终局的绝对误差总和仅用于诊断，除以 `labeled_reviews` 可得平均误差。

### 2026-12-17 · 绝对拥有输入（gen_004 起）

嵌套 Transformer 从 gen_004 增加[绝对拥有分布和全局差值](../docs/ABSOLUTE_OWNERSHIP.zh-CN.md)（41 平面、25 维全局量）。gen_004 沿用最近完整 checkpoint 和同一份自对弈语料，将输入权重与逐项验证结果保存到 `train_summary.json`。

### 2026-12-03 · 热启动会毁掉折叠的 BatchNorm（这一条让每代少涨约 100 ELO）

v5 文件把 BN 折进 `(weight, bias)`，running stats 写成 `(0, 1-eps)`；`load_v5` 原样还原，
**eval 模式**下正好复现父模型。问题出在训练：`train_model.py` 每 epoch 调 `model.train()`，

1. BN 改用 batch 统计再归一化一次，而 `weight` 里已经含 1/σ —— **除了两次 σ**，前向当场崩；
2. 同一步里这些崩掉的统计量**覆盖**了 running stats —— 而那正是"折叠"本身。

症状与证据（都是实测，不是推断）：

| 检查 | 结果 |
| --- | --- |
| 导出文件 vs `.pt` 检查点 | state 差 0，logits 差 1e-5（导出没坏） |
| save→load 往返 | state 差 0.0，输出差 0.0（读写没坏） |
| 载入 bootstrap 模型、在**它自己训练过的数据**上评估 | policy CE 11.53 / top1 9.2%（比随机 6.59 还差） |
| 载入 g1 在 bootstrap+gen1 上（训练时 val 3.04） | val 5.44 |
| 探针：lr=1e-9（不更新权重），跑 1 epoch | val 5.44 —— 权重没动精度自己掉了 |
| 热启动后第一个 batch 的 loss | 5.9–12.3（父模型应在 ~3.0） |

修法是 `--freeze-bn`：`model.train()` 之后把 BN 模块放回 eval（只用载入的仿射、不更新统计）。
同一代、同一份数据、同一个父模型，只差这个开关：**0.4075 → 0.7025**（400 局 @512 visits）。

**连带作废的旧结论**：`run_session.sh` 里"lr 2e-4 热启动掉 53 ELO、所以只能用 2e-5"那条实测，
测的是一个 BN 已经崩掉的网络 —— 高 lr 只是让它崩得更快。学习率需要重测，别再把 2e-5 当铁律。

### 2026-12-03 · 无人值守的代际循环：`training/chain_v5.sh`

一次代际 = 自对弈 82 分钟 + 训练 7 分钟 + 对局 26 分钟，人只在两端；机器比会话活得久，所以循环
放在服务器上自己跑：

```
RUN=runs/training/<arch>-<ruleset>-<date> DEADLINE="2026-12-03 10:11" \
  nohup bash training/chain_v5.sh >> /root/logs/chain_run.log 2>&1 &
```

每代做四件事，产物按 `runs/README.md` 落盘：自对弈（`gen_XXX/selfplay/shard_000.bin`）→
热启动训练（`--freeze-bn`，数据 = 上一代 + 这一代）→ 与上一代对局（**512 visits**，400 局，
进排行榜口径）→ 候选代 `score_a >= 0.50` 才替换 `current.txt`。累计 `s`/`d` 从**父模型文件名**
里读出来再相加，所以名字始终是链的累计值，不需要额外的账本。每代一行写进
`<run>/generations.jsonl`，人回来后只看这个文件就知道夜里涨了多少。

截止时间是硬约束：`COST` 默认 7,800 秒，若"现在 + 一代"会超过 `DEADLINE` 就不再开新的一代，
宁可少跑一代也不跑半代。

### 2026-12-02 · 下一代架构 v5：nbt + attention，以及两条被推翻的旧结论

规格见 [docs/reports/ARCH_V5_SPEC.zh-CN.md](../docs/reports/ARCH_V5_SPEC.zh-CN.md)，网络在
`training/arch_nbtft.py`（2.59M 参数、47 层、205M MAC），形状/层数/初始化由
`training/tests/test_arch_nbtft.py` 钉住。

- **形状按层数定，不按参数量定。** 3080 上实测：b6c96 21 层 54,977 evals/s；nbt 10×192 与
  nbtft 7nbt+3tf 都是 87 层，MAC 差 22% 而吞吐只差 2.6%。每个额外层约 5%，所以外部模型那
  个 87 层的形状是 5.4×、一代 4.4 小时，窗口装不下。
- **主干不设 BatchNorm**：12 个 norm 层占 20% 运行时间，且 pre-activation 的 BN 折不进残差和。
  改固定缩放初始化；两个头的 BN 加载时折进后面的 conv。
- **价值出口 1 维 → 96×3 池化**，全局量在第 0 层进主干（shard 格式不变）。
- **更正一**：b10c128"容量没变强"不能当证据。那三次 run 的 lr 是 1e-4（从未预检）、起点是
  Net2Net 长出来的（gen 0 与父代逐位相同）、判定是 300 局（95% 约 ±40 Elo），更早那次还是
  目标里没有位置信息。旧结论与"4.9M 局面"这个数字一并作废。
- **更正二**：热启动能做。Net2Net 只适合同族形状，v5 走**蒸馏 bootstrap**（旧模型当老师）。
  历史语料已随租用机器丢失（最后一代累计 4.79M 局面），bootstrap 语料要重新产：30 万局面约
  1.8 小时自对弈 + 1.5–3 小时蒸馏。
- **带宽按围棋的模型补齐**（2026-12-02，训练前）：5×5 输入层、每个 attention 块再注入一次全局量、
  policy 头合并后 norm+act、policy 头 32→64 通道、价值出口 3 路 96 → **5 路 128（664 维）**。
  改完 2.90 M 参数 / 49 层 / 225 M MAC（原来 2.59 M / 47 / 205），代价约 +10%。
  逐项对照与理由见规格 §2.1。
- **ownership 逐格监督 + SYSELF6**：`1x1 256→19`，目标是行棋方视角下的终局棋盘（0 空、
  1..9 我方、10..18 对方），交叉熵、`--ownership-weight`。shard 每行 +82 字节
  （3,030 → 3,112 B），写端 `selfplay_gpu.cpp`、读端 `V6_DTYPE`；引擎消费掉这个头但不求值。
  注意终局棋盘**不是**得分的加总（计分是每格"邻域最大红数−最大黑数"之和），它只是完全
  决定得分；早期注释写成"分解"是错的，已改。
- **2026-12-02 形状定案 + bootstrap**（3080）：`bench_arch --shapes v5 ...` 实测 v5 在
  batch 64 是 13,108 evals/s、b6c96 是 35,622（比值 0.37），落在预先写好的 12–18k 区间 ⇒
  形状锁定 `tf2-b4c128nbt`，一代 1,520 局按 **77 分钟**排（现在 29 分钟）。bootstrap 语料由
  旧模型产：1,024 visits / 6,000 局 / 10 批，实测 **0.91 局/秒**、每 600 局 31,120 局面、
  96.8 MB/批，预计 1.9 小时共约 31 万局面。
- **v5 自己产数据被 CUDA 挡住**：`selfplay_gpu` 只认 `CudaPolicyValueNet`，v5 在 GPU 上没有
  前向；CPU 前向 172 evals/s，一代要几十小时。所以 `nn_cuda_v5` 是 bootstrap 之后的第一优先。
- **v5 的 CUDA 后端**（`engine/src/nn_cuda_v5.cu`）：逐值对齐 CPU 到 TF32 量级
  （batch 128：policy 3.2e-3 / value 5.0e-4 / 分数 4.0e-2 点），吞吐 12,709 evals/s @128、
  11,755 @64、8,899 @16 —— 比 torch 前向在 batch 16 快 2.8×，在 128 慢 19%。修掉 8 个"能跑但
  数值不对"的 bug（GEMM 操作数次序、im2col 布局、Q/K 顺序、漏掉 1/√unit、残差当增量、
  hidden 布局、trunk 被覆盖、缺 __syncthreads）。还没接 `selfplay_gpu`，所以 v5 暂时不能
  自己产数据。
- **v5 自对弈已打通**：`selfplay_gpu` 按模型魔数分派到 `CudaNbtftNet`，实测 groups 8 ×
  batch-games 16、256 visits 下 **1.145 局/秒 / 12,243 sims/s**，比 b6c96 的 47k sims/s 贵 3.8×；
  一代 1,520 局（1,024 visits）约 **110 分钟**。
- **2026-12-02 服务器验收**（3080）：`v5_parity` 在卡上 8.0e-7 / 9.0e-8 / 1.2e-5；`selfplay_gpu`
  用 b6c96 下 8 局写出 SYSELF6（413 行、3,112 B/行、终局平均 53.8 个非空格）；`train_model
  --arch nbtft --channels 256 --input-planes 37 --ownership-weight 0.1` 训练 3 epoch 并写出
  11,618,860 字节的 `SHUYINN5`；`shuyi_engine` `set_model` 后 `genmove red` 出 `c1 1`。
- **命名**：`tfA-bMcNnbt-sX-dY.bin`，与外部参照 `tf3-b7c192nbt` 同一记法；`pipeline.py` 的
  `--attention-blocks` 非零时自动切换，旧的 `b6c96-...` 不变（历史模型按名字索引）。
- **格式 v5 与 CPU 引擎已打通**（没有用 GPU）：`arch_nbtft.save_v5/load_v5` ↔ `nn_v5.cpp`，
  `training/v5_parity.py` 逐值对齐，最大差 logits 6.3e-7 / value 6.0e-8 / 分数 5.2e-6，
  已注册成 CTest `shuyi_nn_v5_parity`。引擎侧是新类 `NbtftNet`（`engine/src/nn_v5.cpp`），
  没有动 `PolicyValueNet` 和 `mcts.cpp`。
- **三个 CTest 脚本的 `check()` 曾经只打印不抛异常**，在 pytest 下永远不会失败；`test_budget`
  的步数下限比实际计划高 2% 一直是绿的。现在统一抛 `AssertionError`，下限改成 1,200 步
  （79k 局面 / 8 遍 / batch 512 ≈ 1,163 步、+17 Elo 的那次）。

### 2026-11-24 · 第三套规则：无过手（nopass），并设为默认

规则：落子限制与阻挡完全相同，但**没有过手**——轮到一方而它无处可落，棋局立刻终局计分。
所以棋盘可能少于 54 枚收场，“把对手困死”变成真正的终局手段。

实现要点（细节见 `docs/RULES.zh-CN.md` 第 7 节）：

- `Ruleset::NoPass = 2`，`kDefaultRuleset` 改成它；`rulesetBlocks()` / `rulesetHasPass()`
  取代散落的 `== Ruleset::Blocking` 判断（core、引擎、selfplay 三处都有）。
- `Position::gameOver()` 在 NoPass 下多一个条件：`!hasPlacement()`。`hasPlacement()`
  只检查手里最大的数字（更大的都不行，更小的更不行），所以通常是几次比较就短路。
- `searchMoves()` 不再为 NoPass 造“强制过手”节点；`pass()` 直接返回 false。
  如果 selfplay 在非终局遇到无合法着法，直接 abort——那是生成器与规则不一致，不能继续跑。
- `rulesetCompatible(blocking, nopass) == true`：无过手的每一局都是阻挡的一局的前缀，
  所以阻挡模型可以直接下无过手，引擎在 `set_model` 应答里写明。反向不允许。

**踩到的坑（值得记住）**：协议层放行了“阻挡模型 + 无过手”，但 `mcts.cpp` 里判断是否
信任网络的代码还是一句 `nn_.ruleset() == position.ruleset()`。结果模型被悄悄丢掉，
MCTS 用均匀先验 + rollout 下棋，第一次测出来是“模型在无过手规则下 20 局全输给剪枝”，
看起来像“换规则把模型毁了”。实际是引擎没在用模型。修好后同一场比赛 20:0 反过来。
已加回归测试 `testNoPassUsesTheModel`：同一局面在 blocking / nopass 下的根值与最佳着法
必须完全一致（规则集不进网络输入），把无过手静默丢模型的复现路径钉死。

**实测影响**（这是用户的问题：换规则对现有模型影响多大？）：

| 数据 | 对局 | 在 54 手前结束（有强制过手） |
|---|---:|---:|
| 阻挡规则、训练好的模型自对弈（gen_005 分片） | 1500 | 5（0.3%） |
| 阻挡规则、随机落子（gen_000 分片） | 1500 | 20（1.3%） |
| 无过手、训练好的模型自对弈（实跑 200 局） | 200 | 1（0.5%） |

发生时的终局位置在 ply 50–52；分数平均只差 0.8 分，5 局里有 1 局胜负翻转。
也就是说换规则**不需要重训**：模型在无过手下的表现与阻挡下一致（对剪枝 256 与 512
visits 各 20:0）。下一轮训练会直接在无过手下产数据（`--ruleset nopass`），
komi 仍用 1.26——不过要重新标定，因为终局更早、颜色平衡可能变了
（200 局里红 120 / 黑 80，样本太小，不能直接下结论）。

### 2026-11-24 · 第一轮 v4 训练（3090，3 小时，3000 visits/步）

配置：从 `runs/training/b4c32-blocking-20261122/models/b4c32-s34760-d470705.bin`（v3，A 盲）热启动，`--a-cond`、
`--a-anchor 1.26`、`--lr 5e-4`、14 epoch、自对弈 3000 visits/步 × 800 局/代、
`--root-k 32 --top-k 16`、arena 120 局 @3000 visits、ELO 每代一次 @800 visits。

| 代 | 模式 | 局面 | 训练步 | arena 对上一代 | ELO(800 visits) |
|---|---|---:|---:|---|---:|
| 0 | warm（旧数据热启动） | 77,976 | 2,016 | **0.675** vs `s34760` | −140 |
| 1 | selfplay 3000v | 41,597 | 3,080 | 0.650 vs gen_000 | −91 |
| 2 | selfplay 3000v | 41,600 | 1,078 | 0.625 vs gen_001 | **+112** |
| 3 | selfplay 3000v | 41,597 | 1,078 | 0.617 vs gen_002 | +119 |

（ELO 是同池 4 个模型的循环赛，180 局、30 局/对、800 visits，池内均值为 0。）

结论：

1. **热启动第一代就涨**：同一份旧数据、只把价值目标换成 `sign(终局分 + A)` 并把 A 加进
   输入，对原模型 81:39（0.675，120 局 @3000 visits，≈+128 Elo）。所以 v4 不是"为了
   A 读数正确而牺牲棋力"，它同时提了棋力。
2. **每代都还在涨**：0.650 → 0.625 → 0.617，三代各 ≈ +90 Elo，**没有出现上一轮
   "第 2 代之后平台"的现象**。所以这一轮不是容量瓶颈，3000 visits 的搜索质量把
   b4c32 又往前推了一截。
3. **两个口径不一致，要分开读**：800 visits 的 ELO 说 gen_002 与 gen_003 打平
   （+112 / +119），3000 visits 的 arena 说 gen_003 赢 0.617。产品默认预算是 512~800，
   所以"对齐产品"用前者、判断"这一代有没有变强"用后者（后者才是搜索预算的匹配口径）。
4. **吞吐**：3090 上自对弈 0.437 games/s（≈64k sims/s），一代 800 局 × 3000 visits
   约 30 分钟；arena 120 局约 5 分钟；训练 14 epoch 约 2 分钟。一代端到端 ≈ 40 分钟。
   `--plan` 当初估 25.7 分钟/代，实际 30 分钟，误差来自它假设 sims/s ≈ 0.85×evals/s。

同一次中局（`protocol/tests/a_response.py`，512 visits）的 A 响应：

| A | −6 | −2 | 0 | +1.26 | +4 | +8 |
|---|---|---|---|---|---|---|
| v4 gen_003 | 0.057 | 0.301 | 0.544 | 0.699 | 0.903 | 0.979 |
| v3 `s34760` | 0.294 | 0.294 | 0.294 | 0.294 | 0.294 | 0.294 |

发布模型：`runs/training/b4c32-blocking-20261123/models/b4c32-s42012-d595499.bin`（步数/数据是跨两轮的累计值：
34,760+7,252，470,705+202,770−77,976）。

**租机器踩到的坑**（都已在仓库里修掉）：

- 默认 PyTorch 源在这个机房只有 ~260 KB/s，`torch+cu124` 要 40 分钟；换清华 PyPI 镜像
  后 797 MB 用了 2 分钟（镜像里是 cu121 轮子，3090 上照样跑）。不要用 `-q` 装 torch，
  看不到进度会误判为卡死。
- `git archive` 在 Windows 上按 `core.autocrlf` 写 CRLF，Linux 上 `set -euo pipefail
`
  直接报 "invalid option name"，Python 脚本也带 `
`。已加 `.gitattributes`。
- `cmake -S . -B build` 在 Linux 上会因为默认构建 Win32 界面而失败；现在 UI 的默认值
  跟随平台。
- 15 GB 内存的机器上，`--max-samples 600000` 的 37 平面输入要 ~7 GB；只放一代分片时
  峰值约 1 GB，够用。

### 2026-11-23 · A 值成为网络输入（模型格式 v4）

**问题**：`set_a 10` 与 `set_a 0` 在同一个中局给出的胜率一模一样（实测 0.5371 / 0.5371），
残局才有一点差别。原因不是缓存，是设计：A 只出现在终局判定
`sign(rawScore + A)` 里，非终局叶子的值是网络输出的，而 22 维全局特征里**没有 A**。
网络看不见的问题它答不了。

**改法**（三处必须同时改，否则等于没改）：

1. **模型格式 v4**（`SHUYINN4`）：全局特征 22 → 24，末尾两维 `A/10`、`|A|/10`
   （都截断到 ±2）。C++ 的 `buildGlobals(..., aValue, ...)` 与训练器
   `make_inputs(..., a_values)` 用同一个公式；v3 文件仍然能加载，但 `aInput()` 为 false，
   `capabilities` 和每条 `info` JSON 都会写 `a_input=0`，界面不会假装 A 在起作用。
2. **价值目标重标**：不再用数据里的 `value`（那是单一 A 下的一次搜索估计），
   改用**终局原始分**重算 `sign(score + side_sign·A)`。`SYSELF4` 每局都存了原始分，
   所以**不需要重新自对弈**就能得到任意 A 下的标签。
3. **训练时随机化 A**：每个 epoch 按样本重新抽 A，`--a-range 4`（均匀 ±4），
   其中 `--a-anchor-fraction 0.35` 的样本用引擎真正在用的 A（阻挡规则 +1.26）。
   验证集**固定**在锚点 A，这样 `val_loss` 跨 epoch 可比，且等于实际运行点。
   一个局面在不同 epoch 会以不同 A 出现，网络因此学到的是 `P(赢 | A)` 而不是单一 A 的记忆。

**为什么这样训练**：目标 `sign(S+A)` 里出现了 A，网络要拟合它，就必须先估计 S 的分布，
再把它平移 A。这正是我们想要的语义，而且不需要分数头。

**验证**（本机，b4c32 从 v3 权重热启动，只用 gen_005 的 6 万局面微调 3 个 epoch）：

| A | −6 | −2 | 0 | +1.26 | +4 | +8 |
|---|---|---|---|---|---|---|
| v4 胜率 | 0.253 | 0.495 | 0.620 | 0.655 | 0.789 | 0.910 |
| v3 胜率（对照） | 0.294 | 0.294 | 0.294 | 0.294 | 0.294 | 0.294 |

**用法**：`python training/train_model.py --a-cond ...`，流水线里是
`--a-cond [--a-anchor 1.26] [--a-range 4] [--a-anchor-fraction 0.35]`。
`--a-cond` 只能用于 `SYSELF4` 数据（需要每局的原始分）；旧分片会直接报错，而不是退回旧标签。
热启动 v3 → v4 是允许的：新增的两列权重补零，所以起点与旧模型完全等价，再靠微调把 A 学出来。

**顺带修掉的两个死路径**：`pipeline.py` / `arena.py` / `cross_eval.py` 里还有
`experimental/training/...` 的旧路径，`check_layout.py` 仍然指向 `experimental/`；
这些在重组后都是死引用，已全部改到 `training/`。

### 2026-11-23 · 链条可以从已有模型接着跑（`--init-model` / `--init-data`）

流水线原来只会从随机网络开链：gen0 随机走子、gen1/gen2 一层扫描，等于把上一轮
学到的东西全部丢掉。现在：

```bash
# 从现有模型继续：gen0 用已有数据微调，并与起点模型打一场 arena
INIT_MODEL=runs/training/b4c32-blocking-20261122/models/b4c32-s34760-d470705.bin INIT_DATA="runs/training/b4c32-blocking-20261122/gen_00*/selfplay" VISITS=3000 GAMES=1200 GENERATIONS=6 bash training/run_generation.sh
```

- gen0 的 `mode=warm`：不产新数据，`train_model --init-model <起点> --data <init-data>`，
  并且**必须**和起点模型打一场（arena 里叫 `warm_start`）——微调后比起点差，就是这次
  微调把旧模型扔了，要当场看见，而不是等三代之后从 ELO 曲线里猜。
- `--resume` 会校验 `init_model` 与 `a_cond`：换起点或换格式的续跑会被拒绝，
  否则 manifest 描述的就是一次从未发生过的运行。
- v3 → v4 的热启动是精确的（新增两列权重补零），所以 A 的权重从 0 开始学，
  起点强度不变。

### 2026-11-23 · `run_generation.sh` 的 komi 默认值会覆盖实测值

脚本原来写死 `KOMI="${KOMI:--0.5}"` 并把 `--komi` 无条件传给流水线，于是
"阻挡规则用 +1.26" 这个实测结论被脚本静默改回 −0.5。现在 `KOMI` 默认空，
空值就不传，由流水线按规则集取实测值；要覆盖再显式给。

### 2026-11-23 · 产品化拆分：ui / engine / core / protocol

1. **仓库按产品拆分**：`core/`（规则，两侧唯一共享）、`engine/`（无头引擎）、`ui/`（界面，
   不含搜索）、`protocol/`（唯一契约）、`tools/`（开发工具，不发布）、`training/`（本流水线）。
   引擎和界面各自有 CMake 工程，可以单独构建、单独打包、单独下载；界面链接 `core/`，
   不再链接 `shuyi_search`。
2. **协议 v2**：持久化进程 + 命令驱动 + 按 interval 流式推送 `info` JSON。命令可带 id，
   应答原样带回，乱序不会认错；`analyze` 自己结束时回 `= done`，被 `stop` 时回 `= stopped`。
3. **静默降级全部删除**：`cuda` 不可用直接报错；模型与规则集不符拒绝加载；`mcts_nn` 缺模型
   拒绝搜索；界面在没有引擎时不再自己走棋（内置 AI 与 `SHUYI_UI_BUILTIN_AI` 已删除）。
4. **树大小上限彻底移除**（CPU/CUDA 两侧）：它会在 3.5 万 visits 时把未终局叶子当终局，
   产生 100% 的假胜率。停止条件只剩预算、墙钟、`stop`。
5. **alpha 包**：`release/make_alpha.py` 生成 `dist/shuyi-alpha.zip`（界面 + CUDA 引擎 +
   最新阻挡模型 + 协议 + 说明，0.6 MB），包里没有训练脚本、工具或源码。

### 2026-11-22 · srv1 实跑后的修正

1. **顺次训练**：链条无条件前进（第 N+1 代打第 N 代的数据、从第 N 代权重续训），
   arena 只记录不设闸门。原因：srv1 的 gen3..gen6 全部对着 gen2 的权重打，白跑 50 分钟；
   而"某个模型 match 里强"不等于"它的数据适合训练"。
2. **ELO 标定取代 val_loss**：srv1 的 gen5/gen6 把 `val_policy` 从 4.40 降到 3.34、
   目标 `cell_ratio` 从 0.77 降到 0.60，但对 gen2 的 200 局复核是 0.495 / 0.5125 ——
   **指标降了、棋力没涨**。之后只认 ELO。
3. **komi 重新标定**：实测 gen2 在 komi 0 时红胜 52.4%、komi −5 时 10.9% ⇒ 公平 komi ≈ −0.3，
   默认从 −5 改为 −0.5；小数 komi 让和棋结构性消失（0.00%）。
4. **OpenMP 并行** descend/expand/back up（三棵树立，天然可并行）：本机 descend 0.29→0.14 ms、
   expand 1.65→0.55 ms；服务器上原来 GPU 只有 27% 利用率，CPU 那半 ~4.7 ms。
5. **每 tick 复用缓冲**，去掉每 tick 1.5 MB 的分配；`--stats` 打三段耗时。

### 2026-11-23 · 界面、横评、格式 v4、分数头

1. **棋子改方形**（圆角矩形，半径 = 格宽 40%），最后一手的金框也改成同形状；分析标记复用同一几何。
2. **MCTS 标记**：与棋子同尺寸的细边框 + 半透明染色（按棋盘色混合，避免用 alpha 通道）；
   **最优浅蓝**，其余按"与最优的胜率差"红→绿插值；
   差值 >20 个百分点或访问数 < 最优 5% 的格子**不画**。
   三栏依次是胜率 / 访问数（`820`、`1.2k`、`12k`、`120k`、`1.2M`，≤4 字符，有单测）/ 预期平均分。
   没有分数头时第三栏显示 `--`。
3. **横评工具**：`training/arena.py` 让 GPU 模型（`--mode serve`）与 CPU 引擎同池对战，
   任意两方配对、换色、记录着法、用 `rule_probe` 的计分函数算终局；
   `training/elo.py --anchor random` 把随机钉在 0。（预算规则已于 2026-11-24 改为统一 visits，见 4.1；此处旧的按时间预算说法作废。）
4. **数据 v4**：样本尾部加 `int8 score`（终局 raw 分，走子方视角），作为分数头目标；
   v1/v2/v3 仍可读。
5. **分数头框架**：`--score-weight`，模型 flags bit0 + 尾部权重（与价值头同形状），
   CPU 推理填 `NnOutput.expectedScore`（tanh × 30）。CUDA 路径暂不实现分数头（只用于产数据）。

### 2026-11-23 · 规则隔离打通

1. **一条命令跑通阻挡规则**：`python training/pipeline.py --ruleset blocking ...`
   → 数据（`SYSELF4`）、模型（`SHUYINN3`，ruleset 字节）、训练器（`--ruleset`）、
   arena/ELO（`--ruleset`）全部带标签，run 目录在
   `runs/training/b4c32-blocking-<date>/`，模型名 `b4c32-s<steps>-d<data>.bin`。
2. **UI 规则菜单**：`规则(&R)` → 现行规则 / 阻挡规则；开赛后不允许切换（会提示先开新局），
   切换时重启引擎进程并把 `ruleset` 下发给引擎。
3. `target_stats.py` 的"合法着法数"按规则算（阻挡下随机对局均值 308，经典是 390）。
4. 顺带修：训练器热启动时对缺失的分数头用 `strict=False`（其它键仍严格校验）。

### 2026-11-23 · 阻挡规则

1. `Ruleset{Classic,Blocking}` 作为运行时参数贯穿引擎/协议/数据/模型/UI；
   规则特有代码隔离在 `src/ai_blocking.cpp`。
2. 新剪枝：评估加"挤压"（双方可落子格数之差），排序加"封锁数"。
   同规则对打 **36 : 3** 胜过经典策略。
3. 强制过手 + 连续两次过手终局；过手位置不写训练样本（policy 没有"过手"这一维）。
4. 格式 v3（模型/数据带 ruleset）；`arena.py` + `elo.py --anchor random` 上线。

### 2026-11-23 · 阻挡规则首跑（服务器 3 小时）、A值标定、分数头真正接通

1. **blk1 运行**：RTX 3080，`--ruleset blocking --komi 0 --games-per-gen 1500 --visits 1024
   --root-k 16 --top-k 16 --batch-games 96 --arena-visits 256 --arena-games 120`，
   容量 b4c32（与 srv1 同容量，这样两套规则的差别不是容量差别），模型名
   `b4c32-s*-d*-blk.bin`。gen0 随机（3.5 s）→ gen1/gen2 单层扫描 → gen3 起 MCTS 自对弈。
   链无条件前进，arena 只记录（§1.2 的规则）。
2. **A值标定工具** `training/avalue.py`：同一个模型自己打自己（强弱对称，剩下的只有颜色偏差），
   逐 komi 跑 `--mode match`，直接读每局的 `a_is_red` + `result` 算红方得分，
   再用两参数 logistic 拟合交点 A\*（不局限于扫过的点，还有 delta-method 的 SE）。
3. **新规则默认 A=0**：先按 0 训练，标定后再决定是否改默认值（结果见 §8）。
4. **分数头从来没生效过（真 bug）**：`PolicyValueNet::load()` 里 `hasScoreHead_ = flags & 1`
   写在 `clear()` **之前**，而 `clear()` 会把它清零 —— 于是所有带 flags bit0 的模型读进来
   `hasScoreHead_` 都是 false，CPU 推理永远不填 `expectedScore`，`--score-weight` 训出来的头
   等于白训。修法：赋值挪到 `clear()/allocate()` 之后。单测覆盖（save→load 后 flags 仍在）。
5. **CUDA 前向补上分数头**：额外一次 1×1 空间归约（复用 `valueSpatialKernel`）+ 同形状 MLP，
   输出 `tanh(x) × kScoreScale`；`--check` 现在也对比 `score |max|`（本机 1e-6）。
6. **MCTS 真正用上 `expectedScore`**：叶子回传的分数改成"有分数头就用网络预测，
   没有才退回 value→分数 的线性映射"。单测：`enableScoreHead(1.0)` 的模型（输出恒为
   tanh(1)×30）在 visits=1 时，根节点 `averageScore` 正好是 −tanh(1)×30（根边一次符号翻转）。
   UI 第三行因此显示网络的判断，而不是从胜率猜的分数。
7. **UI 二级菜单**：`引擎(&E)` → `MCTS + 网络` 子菜单，列出 `models/*.bin` 和
   `runs/*/models/*.bin` 里的**全部**模型（名字后标 `[现行]`/`[阻挡]`）＋
   `重新扫描模型目录`；选中即换模型并重启引擎进程（`set_model` 只在启动时读）。
   `shuyi.exe --dump-models out.txt` 无界面导出菜单条目，回归检查用。
8. **横评/标定脚本**：`training/cross_eval.py` 把"线路横评（`arena.py`，异构对手）"与
   "代数爬梯（`elo.py --models`，批量 GPU）"合成**一张**以 random=0 为锚的评分表；
   `elo.py --report` 现在可以重复传多份矩阵合并（同一对按无序对相加）。
   `training/pull.py` 断点续拉服务器产物（模型/数据/日志/JSON），训练还在跑时就能同步。
9. **操作教训（server 横评）**：`arena.py` 并发拉起多个 `--mode serve` 的 GPU 进程时，
   每个进程默认用满 OpenMP 线程 —— 16 核上 7 个进程 × 8 线程，单步 `genmove` 退化成
   "看起来卡死"（实际是在抢核）。给 serve 进程加 `OMP_NUM_THREADS=1` 后，同样一局从
   十几分钟掉到 <11 s。以后跑 GPU 横评一律先设这个环境变量。

### 2026-11-23 · 界面：空格开关分析、超限继续、设置面板、口径统一、去掉硬上限

这一轮全是"用起来"的问题，逐条对应：

1. **空格开始/停止，停止不清屏。** 以前 `stopEngineAnalysis()` 会 `clearEngineAnalysis()`，
   一停就白屏。现在停止只发 `stop`，数字留在棋盘上（那是当前局面最好的信息），
   面板写"已暂停 · 空格继续（树保留）"。F3 保留为别名。
2. **到上限后按空格"这一步忽略上限"。** 引擎在分析自己结束时回
   `= done visits=N proven=0|1`（区别于被 `stop` 的 `= stopped`）；界面据此标
   "已达访问上限"，下次空格发 `analyze red 0` —— 不限量、继续**同一棵树**。
   为此给 `analyze`/`genmove` 加了可选的每命令预算参数。
3. **`set_visits` 不再重建引擎。** 它只改默认值。以前它 `makeCurrentEngine()`，
   前端一设预算就把树扔了——"超限继续"根本无从谈起。
4. **设置面板**（`引擎 → 设置…`）：分析访问上限（0=不限）、落子访问上限、A值。
   存进 `shuyi-ui.ini`（`analysis_visits=` / `play_visits=` / `a_value=`），启动时装载。
   改 A值仍会重建引擎（终局胜负随 A 变，旧树不能信）；只改访问上限不丢树。
5. **口径统一。** 右侧面板原来印 `analysis.winrate` 的原始平均值，左边标记印 Wilson
   下界，同一个局面两处数字不一样。现在两处都印：已解算 → 精确值，否则 Wilson 下界。
6. **不要硬性上限。** `mctsMaxTreeEdges` 整个删掉。它正是"35000 visits 后 100%"
   的根源（撞限时把未终局局面按静态分当硬胜负）。现在树一直长到预算用完，
   停下来的原因只有：预算、墙钟、`stop`。回归测试 `testNoHardValueWithoutProof`
   断言未证明局面永远不会出现 0.999+ 的值。

### 2026-11-23 · 对称性：等价点只搜一次、显示同一份结果

棋盘在正方形的 8 个等距变换（4 旋转 + 4 镜像）下不变，两套规则都只看"本身 + 上下左右
四邻"，所以变换前后是**同一个游戏**。但搜索一直把 a1 和 i1 当成两个不同的着法各自搜，
分析结果也各报各的，于是同一类点的胜率/访问数不一样，界面看起来像"引擎只认一个点"。

改动：

1. `Position::transformCell / symmetryMask / stabilizer / orbitSize`（`position.cpp`）：
   8 个变换的坐标映射、当前局面的对称群（8 位掩码）、固定某格的子群、某格轨道大小。
2. MCTS 每个节点带一个对称群掩码（`symmetry_`）：根本局面算一次，子节点是
   `父群 ∩ 固定着法子群`，不重复扫描棋盘。展开时把着法按轨道分组，**一个轨道只留一个
   可搜索的代表**（选策略先验最高的那个，因为网络的先验只是近似对称的），其余
   `searchable=0`、只记录 `representative` 指向代表。
3. 报告：`cells=` 里每个格子都按代表边的数字填，所以同一轨道的点显示**完全相同**的
   胜率/访问数/目差；`rootPolicy()` 也让等价着法共享访问数，否则自对弈的策略目标会
   教网络"两个等价着法里有一个更好"。
4. 证明（MCTS-Solver）只在代表边上归纳：等价着法带到的局面和代表一样，既不会多证也
   不会少证。
5. 顺手修掉一个**真 bug**：`rootKey_ = 0` 同时是**空盘的 Zobrist 键**，而它又被当作
   "还没有树"的哨兵。结果空盘的根节点一直用恒等掩码（没走对称合并）。现在用显式的
   `rootValid_` 标志，单测 `testSymmetryReport` 盯着这一点。

实测（空盘、mcts_nn、3000 visits，协议层 `cells=`）：

```
c1:3 0.607/135  g1:3 0.607/135  a3:3 0.607/135  i9:3 0.607/135   ← 8 个镜像点同一组数
b1:3 0.607/84   a1:3 0.603/13   （四个角 a1/i1/a9/i9 都是 0.603/13）
```

78 个空格里 52 个有数据（以前 12 个），因为一个代表的结果会覆盖它整个轨道。
`shuyi_tests` 新增 `testBoardSymmetry`（变换是双射、保持邻接、轨道大小、稳定子）和
`testSymmetryReport`（空盘四角数字完全一致；a1 有子时对角线转置对 b1/a2 一致）。

**同时修掉"只剩一个点"的两个来源：**

1. `EngineOptions::visits` 默认从 0 改成 **512**。以前 0 表示"按墙钟"，任何没显式设预算
   的前端（包括旧界面）在 analyze 模式下都会无限搜，访问数能涨到几千万，界面上就只剩
   一个被反复访问的点。现在默认就是固定预算，`set_visits 0` 才回到墙钟。
2. 界面标记：以前"访问数低于最优 5%"的点直接不画，搜索一旦收敛，棋盘上就剩一个标记。
   现在**排名前 8 的点无论如何都画**（`kMarkAlwaysShow = 8`），其余仍按窗口+门槛过滤。
   一个点上有 99% 访问是搜索收敛，不是引擎证明了唯一解；界面不该把这件事表现成"只剩一点"。

### 2026-11-23 · 那个"35000 visits 后左上角 100%"到底是什么

用户给的复现：开界面、双人对弈、阻挡、MCTS-NN + s34760、F3 分析，等到 **35000 visits**，
左上角立刻出现一个 100% 的点。

复现出来了，而且是**两个叠加的 bug**：

1. **树节点上限复用了"终局"标志。** `mctsMaxTreeEdges` 是 1.5M 条边，空盘每个节点展开
   要 48~729 条边，所以 **35000 visits 刚好把这个上限撞满**（`nodes=1500009` 那一刻）。
   旧代码在撞限时写的是 `terminal_[node] = 1`，于是 `simulate()` 走
   `outcomeFor(position)` —— 把一个**没结束的局面**按 `rawScore + A` 判成硬胜负。
   阻挡规则 A=+1.3、空盘 raw=0，所以每个被拒的叶子都算"红方硬胜"：值恒为 1.0，
   不是平均值，而是"确切 1.0"。这个子树因此被 PUCT 疯狂加访，界面上就是一个点 +
   100% + 访问暴涨。**这正是"35000 visits"这个数字的来源。**
   修法：`deadEnd_` 与 `terminal_` 彻底分开（撞限只标记"不再展开"）；撞限后**当次搜索
   直接结束**（`treeCapped_`），不再把剩下的预算悄悄换成 rollout；上限提到 4M 条边
   （约 200 MB），覆盖 10 万 visits 级的分析。回归测试 `testTreeCapIsNotTerminal`。
2. **用户看到的其实是旧的 CUDA 引擎。** `build-cuda` 是 `C:\shuyi_cuda_build` 的
   junction，编译自 `C:\shuyi_src`（→ 本仓库）的源码，但那个二进制停在 16:35，
   还没有这轮的修复。界面按 `cuda=1` 优先选它，所以测试跑的是旧代码。已重新编译；
   现在 `build-cuda/shuyi_engine.exe` 与 CPU 版同源、行为一致（实测 35000 visits、
   `nodes=1680729`、`proven=0`、没有任何点 ≥99.9%）。
   **以后改引擎必须重编 CUDA 树**，否则界面会挑到旧 GPU 引擎。

顺带修掉的两个"看起来像 bug"的地方：

3. **界面显示的是原始平均值。** 一次访问赢了就写 100%，这和"已解算"在视觉上无法区分。
   现在非 `proven` 的点显示 **Wilson 95% 下界**（和排名用的是同一个数），1 次访问的
   100% 显示成 21%；只有 `proven=1` 才显示精确值（那时 100% 是真的）。悬停面板同样处理，
   并标出"已解算"。
4. **引擎默认后端是 `cpu`。** 前端不发 `set_backend` 时，CUDA 构建也跑 CPU（9.6 ms/visit
   而不是 0.5 ms）。默认改成 `auto`：有 CUDA 就用 GPU。
5. **根宽度按预算定。** 以前 MCTS-NN 根宽度固定 16（`mctsNnRootChildren`），空盘只有
   12 个格子有数字。现在根宽度 = `max(32, visits/16)`：512 visits 开 32 个对称轨道，
   35000 visits 开满所有轨道。实测空盘阻挡规则：512 和 35000 visits 都是 **81/81 格有数据**，
   四角显示同一个值（`a1=i1=a9=i9=0.142/1`，Wilson 下界，不是 100%）。

### 2026-11-23 · 终局"硬结果"必须真的硬：MCTS 求解器 + 界面固定 visits

用户的原话是"如果搜索到终局，用硬性胜负、目差代替模型"。上一版只做了**叶子替换**：
终局叶子的值确实换成了规则算出的硬结果，但有两个问题。

1. **叶子值被平均掉了，看起来像"没强制胜利"。** 一个叶子是硬胜（1.0）时，它和一堆
   网络估值一起被平均；同时对手的反驳根本没被搜到，于是引擎在 6 步之内会说
   "99%，赢定了"，而精确求解那一步是 0.00。实测：ply=48 阻挡规则下 16 个候选点里有
   10 个报 >0.88 而精确值是 0.00。**这不是符号问题**——我用精确极小极大逐点验证过
   1 层和 2 层的传播符号（`shuyi_endgame_probe`，源码 `tools/research/endgame_probe.cpp`），
   终局胜负和目差的方向都是对的。
2. **界面里根本没有 visits 预算。** `engine_main.cpp` 在 analyze 模式下把
   `request.visits` 强制成 0，界面也从未发 `set_visits`，所以"分析"是按墙钟无限搜，
   同一个局面每次刷新数字都不一样、越看越"确定"。这与第 4.1 节的评估规则直接冲突。

改动：

1. `engine/src/mcts.cpp` 加 **MCTS-Solver**：节点新增 `provenValue_/provenScore_/scoreExact_`。
   终局叶子按规则立即 proven；一个着法让对手 proven 输 ⇒ 本节点 proven 胜（不必等
   全部着法）；全部着法都 proven 才能判负/和。已解算的节点不再被访问，
   **根一解算就提前结束搜索**（预算故意不花完）。
2. `complete_`：只有**没有被宽度剪枝**的节点才能做"所有着法都不行"的归纳，避免在
   被剪过的子树上伪造证明。
3. `deadEnd_` 取代原来的"终局"标志：树节点上限触发时以前会把**未终局的局面**按静态分
   当硬结果用，现在只当普通叶子。
4. `Analysis::proven` / `CellAnalysis::proven`，协议 `info ... proven=0|1`，
   `cells=` 第 6 个字段是每个点的证明标志；界面把已解算的点按**精确胜率**排名
   （Wilson 下界只用于估计值），状态栏显示"已解算"。
5. 目差只在**精确**时公布：根全解 → 全树的极大极小目差；根解但目差未定 → 报"引擎实际
   会走的那步"的精确目差；都没有就报 `--`。之前公布的是"已证明的子集里的最大值"，
   实测出现过 +3 而真实是 +1、+8 而真实是 +9。
6. `rootPolicy()` 在解算局面下只返回证明最优的那一手。否则自对弈的温度采样会从
   每点 1 次访问的均匀分布里挑一个**已证明的败着**。
7. 界面 `kUiVisits = 512`；`capabilities` 增加 `proto=1 visits=1`，界面只在引擎声明
   `visits=1` 时发 `set_visits`（老引擎退回 `set_time 650`）。analyze 模式同样遵守预算。

验证：

1. `engine/tests/test_engine.cpp::testTerminalProof`（进 ctest）：最后 1 手时引擎必须
   `proven`、胜率等于精确值、目差等于终局分、且 visits < 预算。
2. `shuyi_proof_check`（`tools/research/proof_check.cpp`）：随机 300 个阻挡规则
   残局，对**每一个** `proven` 用精确极小极大复核胜率和目差：
   `proven=127 checked=127 skipped=0 mismatches=0`。
3. 实测 ply=53：1 次模拟就解算（原来是 512 次还在报 0.96）；ply=52 阻挡：胜率精确、
   目差取"实际会走的那手"的精确值；ply=48：仍然解不动（16^6 的树 512 visits 不可能解），
   此时**不给**目差，只给估计胜率——这才是诚实的。

代价：解算局面常常提前停（最后 1 手 1~23 次访问就结束），`visits` 会小于预算；
目差未证明时不会为了"凑一个目差"把预算花完，而是照常搜到预算为止。评估脚本按预算跑，
不受影响。

### 2026-11-24 · 评估预算统一成 visits（这是评估的前提，不是可选项）

问题：评估要回答的是模型多强，所以每一步花多少搜索量必须**固定且与主机无关**。
原来的做法是 GPU 模型按 `--visits`、CPU 引擎按 `--time` 毫秒 —— 同一张表里既有 128 visits
又有 220 ms，CPU 行还随机器和负载漂移。3 小时那跑的三份矩阵（128 / 96 / 192）混着合并过，
那张表**作废**。

改动：

1. `training/evalconfig.py`：`EVAL_VISITS = 512` 是唯一允许的预算，所有评估脚本的默认值都来自它。
   命令行的 `--visits` 还在（调试用），但**一张表用多少就必须写进表里**，
   而且不同预算的表禁止合并（见第 4 点）。
   一个 visit 的定义：MCTS/MCTS-NN = 一次模拟（= 一次网络前向），剪枝 = 一个节点
   （= 一次叶子评估），纯 MCTS = 一次 rollout。
2. `SearchOptions::nodeLimit`：剪枝引擎现在有**节点预算**，且**完全不看墙钟**。
   以前给剪枝引擎 `set_visits` 会把它 `timeLimitMs` 设成 0 -> 立刻中止 -> 下随机棋，
   所以旧脚本只能按时间跑。这是这次才真正修掉的。
3. `arena.py`：四种引擎一律 `set_visits V`；`--time` 降级为**挂死保护**
   （`--hang-guard-ms`，默认 1 小时，必须晚于预算触发）。
4. `elo.py --report`：**拒绝合并预算不同的矩阵**（直接报错退出），防止再把两把尺子拼一起。
5. 回归测试：`engine/tests/visit_budget_smoke.py`（进 ctest）驱动协议读回 `visits`/`nodes`：
   MCTS/MCTS-NN 必须**正好**等于预算；剪枝的节点数可在预算之上溢出（它要搜完当前这一层），
   但**同一输入两次必须是同一个节点数和同一个着法**；C++ 侧 `testVisitBudget` 同样断言。
   同时把 MCTS 报的 `visits` 改成实际模拟次数（以前是根边访问数之和，永远少 1）。

实测（本机 MX350，512 visits/步）：GPU ~10 s/局、剪枝 ~0.1 s/局、纯 MCTS ~0.8 s/局、
CPU MCTS-NN ~100 s/局。所以 512 的表能完整跑前三种，CPU MCTS-NN 只能跑少数几对。

---

### 2026-11-23 · 引擎按能力挑选（UI/引擎分离的正确做法）

我之前把"想用 GPU"说成"要用 CUDA 构建的界面跑"，这是错的：界面和引擎是两个进程，
界面只管把**最快的那个引擎**拉起来，自己是什么构建无所谓。

1. 引擎新增协议命令 `capabilities` → `engine=shuyi_engine cuda=1|0 rulesets=...`。
2. 界面启动时按 `SHUYI_ENGINE` → exe 同级 → `../build-cuda` → `../build` → 当前目录 依次探测，
   **优先选回答 `cuda=1` 的**；再发 `set_backend auto`，标题显示 `(GPU)`/`(CPU)`。
3. `shuyi.exe --dump-engine out.txt` 无界面导出"试了哪些路径、各自回答什么、选了谁"，
   回归测试 `ui/tests/engine_choice_smoke.py`（ctest: `shuyi_engine_choice`）。
4. 本机把 `build-cuda` 做成指向 `C:\shuyi_cuda_build` 的 junction（nvcc 不能写中文路径），
   于是 MinGW 编的 CPU 界面会自动选中 MSVC/CUDA 编的引擎。
5. 顺带修：`GetModuleFileNameA`/`GetCurrentDirectoryA`/环境变量给的是 **ANSI**，
   之前用 `CP_UTF8` 去加宽，中文路径直接变乱码、候选全被判"不存在"。

---

### 2026-11-23 · 推理速度：CPU 前向重写 + 引擎可以走 CUDA

问题：界面里 MCTS+NN 几乎不动。测下来是 **CPU 前向 36 ms/次**（b4c32，86k 参数），
512 visits 一步要 18.6 s；而这一步的算术量只有 6.8 M MAC，属于**写得不对**。

1. `conv3x3` 重写：输入做 1 格 padding（去掉内层循环的 4 个边界判断）、
   按"9 个 tap × 81 个连续浮点"的 FMA 链、`restrict` 帮助别名分析、
   复用 scratch（原来每次卷积都分配三份 plane 大小的 vector）。
   **36.4 ms → 3.7~4.4 ms/次（约 10 倍）**，b2c16 从 4.9 ms → 0.2 ms。
2. `-march=native` 实测反而更慢（4.3 vs 3.7 ms，Ice Lake 的 AVX-512 降频），
   所以 `SHUYI_NATIVE_SIMD` 默认 **OFF**，要用自己开。
3. 引擎进程现在能走 CUDA：`-DSHUYI_CUDA=ON` 时 `shuyi_engine` 链接 `shuyi_cuda`，
   协议新增 `set_backend cpu|cuda|auto`，`info` 行回报 `backend=cuda|cpu`。
   界面启动时发 `set_backend auto`，标题显示 `(GPU)`/`(CPU)`。
   实测（b4c32，512 visits）：CPU 5.7~6.1 s → **GPU 0.39 s**，着法与节点数完全一致。
4. 教训（第二次踩）：改完编译选项后 `build/` 里的旧 `.o` 会让"优化没生效"——
   中间一度测出 14.5 ms 其实是陈旧对象。**改 flag 就清空构建目录**。

---

### 2026-11-23 · 终局精确值、删掉假的目差、容量结论

1. **终局用精确值代替模型**：`mctsFullWidthPlies = 6` —— 最后 6 手内不剪宽度，
   树才能真正走到终局；终局节点用 `raw + A` 的硬胜负、硬目差（`SimulationResult::hasScore`）。
   单测 `testEndgameExactScore`：两格空盘时，**没有分数头**的网络也必须报出真实分数。
2. **删掉 `(value*2-1)*73` 的目差映射**：这是错的（空盘会给出 −15.2 分）。现在分数只有两个
   来源——精确终局、或训练过的分数头；都没有时协议发 `hasscore=0`，界面第三行显示 `--`。
   `Edge` 增加 `scoreVisits`，平均分只在"真正带回分数"的访问上取平均。
3. **容量是主因**：b4c32 只有 **8.6 万参数**（86,010，实测文件 344,076 字节；v4 多 82 个 A 权重 = 86,092），
   b6c96 是 **103 万**（12.0×参数、12.2×MACs），b8c128 241 万（28×），b10c128 300 万（35×）。
   我们比 KataGo 的**起步档**还小 12 倍，且只训了 6 代 / 47 万局面 ⇒ 下一步直接换 b6c96，
   并把每代数据量提到 5 倍以上；详见 `docs/plans/NEXT_STEPS.zh-CN.md`。

---

### 2026-11-23 · UI 的最优标记、模型命名

1. **最优标记改成"置信下界 + 访问数"**：以前 `best` 取 `winrate` 最大的格子，于是一个
   只搜了 1 次的 100% 格子会被标成最优，每次刷新在两个格子之间来回跳（闪烁）。
   现在用 Wilson 95% 置信下界 `lb(p, n)`（n=1,p=1 → 0.21；n=200,p=0.55 → 0.49）作为
   "综合搜索量和胜率"的打分：`best = argmax lb`，颜色也按 `lb` 的差着色，
   平局时保留上一帧的最优格（`kMarkTieMargin`），所以标记稳定。
2. **第三行不再显示"猜出来的分数"**：协议新增 `info scorehead=0|1`，没有分数头时
   UI 显示 `--`。实测 blk1 的模型在开局位置会给出 `score=-15.2`（`(value*2-1)*73` 的
   线性映射），这种数字比空着更糟。
3. **模型命名统一为 KataGo 形式** `b{blocks}c{channels}-s{steps}-d{data}`：
   - 去掉 `-blk` / `-cls` 后缀 —— 规则已经在模型头的 ruleset 字节里，run 目录也分开；
   - 去掉 `gen_XXX.bin` 副本 —— 它不符合命名标准，还让 UI 菜单出现重复项；
     续跑与池内 Elo 现在都从 manifest 的 `named_model` 取路径；
   - 已有的 blk1 也按此整理（`b4c32-s34760-d470705-blk.bin` → `b4c32-s34760-d470705.bin`，
     `gen_00N.bin` 删除前逐个 SHA-256 校验过是同一份权重）。

---

### 2026-11-24 · 仓库按 ui / engine / experimental 重组

问题：根目录平铺着 `include/ src/ tools/ training/ tests/` 五套代码目录，加 16 篇文档，
新人和自己都找不到东西；而且 **UI 的模型菜单在一次从 `build/` 启动时只显示 2 个模型**。

改动：

1. 目录：`engine/`（include+src+tests）、`ui/`（src+include+tests）、
   `experimental/`（selfplay / research / training / tests）。`data/ models/ runs/` 是共享数据，
   留在根目录并写进文件地图；`docs/` 拆出 `plans/` 与 `reports/`。
2. 文档：新增 [../docs/MAINTAINERS.zh-CN.md](../docs/MAINTAINERS.zh-CN.md)（每个文件在哪、干什么、
   改它注意什么）、[../docs/README.md](../docs/README.md)（文档索引），
   以及 `engine/README.md`、`ui/README.md`、`tools/README.md`。
3. **模型菜单修好了**：以前按相对路径找 `models/` 和 `runs/*/models`，从 `build/shuyi.exe` 启动时
   工作目录是 `build/`，于是只剩两个夹具模型。现在扫描 exe 目录、其父目录（仓库根）、当前目录
   以及 `SHUYI_MODEL_DIRS`，每个根下递归找 `models/`；标签带运行名（`blk1/gen_005.bin`），
   规则 tag **从模型头的 ruleset 字节读**（`gen_000.bin` 这种名字猜不出来）。
   回归测试 `ui/tests/ui_menu_smoke.py` 会断言两种规则都在菜单里。
4. 顺带修了两个只在中文路径下暴露的 bug：`std::filesystem`/`fopen` 用 ANSI 编码打开
   UTF-8 路径会抛 "Illegal byte sequence"（现在有 `engine/include/shuyi/io.h`：`fopenUtf8`、
   `openOutUtf8`、`Utf8Args`），以及 `windows.h` 的 min/max 宏破坏 `std::max`。
   UI 侧因此把 `ModelEntry` 分成 ANSI `path` 和 UTF-8 `enginePath` 两份。

---

### 2026-12-01 · 训练方法与网络架构：把"仿照 KataGo"这条要求落成清单

用户的批评：这个训练脚本当初说仿照 KataGo，实际写成了 AlphaZero 的最小实现，细节全靠拍脑袋。
两份清单因此落地，**下次改训练器或改模型结构之前先读它们**：

- [../docs/reports/KATAGO_TRAINING_GAP.zh-CN.md](../docs/reports/KATAGO_TRAINING_GAP.zh-CN.md)
  ——训练侧。KataGo 有而我们没有的：policy surprise 加权（`policySurpriseDataWeight = 0.5`
  / `valueSurpriseDataWeight = 0.1`，默认就开）、3 类 value + 交叉熵、短线价值目标（4 个头）、
  已定局局面降权、policy target pruning、`-max-train-bucket-per-new-data 4`。
  以及我们自己的实测：**每代 28 遍训练只有第 1 遍在起作用**（val 从 epoch 1 起不降，
  `val_value` 0.166 → 0.195）、价值目标已经贴着伯努利噪声地板、A 值 65% 撒在 7 个用不到的
  等价类上。
- [../docs/reports/NETWORK_ARCH_GAP.zh-CN.md](../docs/reports/NETWORK_ARCH_GAP.zh-CN.md)
  ——架构侧。我们的 b6c96 和 KataGo 的 b6c96 参数几乎一样（1,031,566 vs 1,027,911），
  但价值头是"每格 1 通道 + 81 格等权平均"（KataGo 是每格 32 通道 + 三种池化 + 64 宽 MLP），
  主干没有全局池化块、全局量只在头里，A 条件化应该走分数分布而不是 32 单元的 MLP。
  分阶段方案 A–F：A（Fixup/预激活，零引擎成本）→ B（头）→ C（gpool）→ D（分数分布/所有权）
  → E（bottleneck）→ F（transformer）。

一句话结论：**我们的出口比入口窄一个数量级，而且每一代把同一份语料背了 28 遍。**

**同日更正（重要）**：外部 Numerith ONNX 模型（18.6M，`tf3-b7c192nbt`，分差头，分差搜索）
在每步慢 10.6 倍的条件下，同为 64 visits 与同为 1000 ms/步各 6–0，打穿我们的榜首
`b10c128-s403675`。所以"容量不是瓶颈"这句话作废，真因是**架构形状 + 目标形式 + 搜索形式**。
解构与对局记录见
[../docs/reports/NUMERITH_ONNX_MODEL.zh-CN.md](../docs/reports/NUMERITH_ONNX_MODEL.zh-CN.md)。

**方向已定（2026-12-01）**：不模仿那个外部模型，而是**完全仿照 KataGo 的训练流程和网络
架构**（胜率仍是主价值头，KataGo 本来就是 3 类 win/loss/noresult；分差是辅助头）。
具体做法是 vendor 它的 `model_pytorch.py` / `train.py` / `metrics_pytorch.py` /
`shuffle.py`，我们只负责"自对弈写 KataGo 格式的目标"和"ONNX 推理"，不再自己维护网络代码。
移植计划与里程碑见 [../docs/plans/KATAGO_PORT.zh-CN.md](../docs/plans/KATAGO_PORT.zh-CN.md)。

---

### 2026-12-01 · 训练栈换成 vendor 的 KataGo（第一步）

训练器不再由我们自己写。`training/katago/` 是 KataGo `master` 的原样拷贝（MIT）：
`katago/` 包 + `train.py` + `shuffle.py`。我们只改"游戏形状"四处——每个格子 9 个动作，
其余（损失系数、头宽、归一化、数据管线）一行不动，Go 配置分支逐位不变（有回归测试）。

我们自己的部分只有 `training/katago/numerith/`：22 平面 + 19 全局量的特征编码、
SYSELF4 → npz 的转换，以及 `spec.py` 里 loss 读的 80 个通道下标。

当前状态：`python training/tests/test_katago_port.py` 7 项全绿，其中包含
"我们的 shard → npz → **KataGo 自己的 loader** → KataGo 自己的模型 → 掩码交叉熵" 的整条链路。
尚未做：to_npz 的 CLI、三个辅助价值档位的目标（需要 selfplay 记录每手 MCTS 根值）、
`train.py` 实跑一个 epoch、引擎侧 ONNX 推理。
细节见 `katago/NUMERITH.md` 与 [../docs/plans/KATAGO_PORT.zh-CN.md](../docs/plans/KATAGO_PORT.zh-CN.md)。

---

### 2026-12-01 · 训练侧三处收尾：8 遍、A 档位、policy 惊讶度加权

按"主线保持自定义架构"的定位，把前几轮对照出来的结论落到我们自己的代码上。

**1. 每代 28 遍 → 8 遍**（`budget.py`）。依据是逐 epoch 曲线：`b6c96-nopass-20261129a`
每一代的验证损失都在 epoch 1 最低、之后单调上升；`val_value`（在引擎实际使用的 A 上量）
从 0.166 退化到 0.195；而 arm 对照早已量到 8 遍与 28 遍打平。同样 10 小时窗口：

| | 改前 | 改后 |
| --- | ---: | ---: |
| 代数 × 每代局数 | 6 × 3,774 | **12 × 2,156** |
| 总对局 / 总局面 | 22,644 / 1.18M | **25,872 / 1.35M** |
| 每代训练耗时 | 503 s | **85 s** |

**2. A 只用实际会下的档位**（`run_session.sh`）：`--a-values 0.5,1.5,-0.5`、
anchor 占比 0.7。A 只在整数之间改变目标，原来 65% 的样本撒在 7 个永远用不到的等价类上。

**3. policy 惊讶度加权**（`selfplay_gpu.cpp`）：KataGo 的玩法，写进我们的自对弈。
在 `advance()` 里算 `KL(访问目标 ‖ 根先验)`（先验已带 Dirichlet 噪声），一局结束时把该局的
写入预算按 `(1-w)·均匀 + w·惊讶度` 重新分配，再用"整数份 + 一次抛硬币"决定每行写几遍。
`w` 默认 0.5（`--surprise-weight`），单点上限 6 份。**一局的写入总量不变**，只是分布变了。

实测（8 局 64 visits，同一模型）：

| `--surprise-weight` | 行数 | 每局行数 | 每个 (game, ply) 的写入次数 |
| --- | ---: | --- | --- |
| 0 | 416 | 全是 52 | 全部 1 |
| 0.5 | 400 | 46–53（抛硬币的方差） | 1 次 315、2 次 41、3 次 1 |

顺带修了 `to_npz` 的短线目标：惊讶度加权会让同一个 (game, ply) 出现多行，而目标属于
**局面**不属于行，所以递推按唯一的 ply 折一次再抄给它的副本；加了测试钉住这一点。

---

### 2026-12-01 · 3080 首跑：装机、0.88 局/秒，以及一个把每代数据读成空的 bug

第一台 3080（10 GB，compute 8.6，driver 550，Ubuntu 22.04，CUDA 12.4 toolkit 已装但
**没有** cuDNN/NCCL）从裸机到能训练用了 55 分钟，40 分钟是下载。结论和完整数据见
[RUN_3080_TRIAL.zh-CN.md](../docs/reports/RUN_3080_TRIAL.zh-CN.md)，这里只留接口和坑。

**装机（`setup_ubuntu.sh` 已改，可直接照抄）**：`apt install cmake ninja-build curl
python3-venv`；torch 用 `training/fetch_wheel.py` 多路区间下载 `+cu124` wheel 后
`pip install --no-deps`，再补三个 `ldd` 查出来真的缺的库（`nvidia-cudnn-cu12`、
`nvidia-nccl-cu12`、`nvidia-cuda-cupti-cu12`）。三个数字说明为什么这么做：

| 同一个镜像、同一分钟 | 速度 |
| --- | ---: |
| `download.pytorch.org/whl/cu124`（官方索引） | 17.6 KB/s |
| 阿里云镜像，走 pip 单连接 | 235 KB/s |
| 同一镜像，单个 `Range` 请求 | 1.63 MB/s |
| 同一镜像，4 路并行 | ≈ 3.9 MB/s |

**吞吐（这台卡，b6c96 1.03 M 参数，1024 visits）**：`0.883 局/秒` = 47k 评估/秒，
即一代 1520 局 ≈ 29 分钟；训练 `23.5k 样本/秒`，一代 8 遍只要 40 秒。杠杆是
**同时在下的局数**（8 局 0.252 → 128 局 0.883），`--batch-games` 从 8 到 256 只差 3%；
`--groups` 到 8 封顶（8 个物理核）。**这张卡上训练免费，钱全在自对弈上**——判断新架构
值不值必须算自对弈的账。

**踩到的坑（代价本来是一整个窗口）**：`pipeline.py` 的 `shard_stats()` 用写死的 magic
白名单判断分片，白名单停在 `SYSELF4`，而自对弈当天早上刚升到 `SYSELF5`，于是**每代刚
产出的数据都被判成 0 个样本**，pipeline 在付完自对弈的钱之后抛异常。改成模式
`SYSELF<数字>\0`，并加了 `training/tests/test_pipeline_shards.py`（其中一个用例直接解析
`selfplay_gpu.cpp` 的 `kMagic`/`kVersion`，写端升版本而读端忘记会直接测试失败）。

**顺手确认的一件事**：`train_model.py` 导出的是**最后一个 epoch** 的权重（`.best`
checkpoint 存了但没导出）。首代 8 遍的验证曲线仍是 epoch 1–4 最好、之后回落
（`val_value` 0.211 → 0.236），所以"导出末代"等于每次都挑最过拟合的那份。下一轮该在
"导出 best"和"少跑几遍"之间选一个，不要继续两头都留着。

**试跑本身的结果（按 Elo 量）**：3 代 × 1,520 局 × 8 遍，跑完把三个模型接进
512 visits 那张榜（同池、random=0、每对 400 局、200 次 bootstrap）：

| 模型 | Elo @512 | 相对起点 |
| --- | ---: | ---: |
| `b6c96-s457407-d4852674`（起点） | +3033 [+2999, +3061] | — |
| gen 0 `b6c96-s458575-d4931866` | +2980 [+2939, +3021] | **−53** |
| gen 1 `b6c96-s460903-d5010926` | +2962 [+2917, +3004] | **−71** |
| gen 2 `b6c96-s463231-d5089932` | +2955 [+2912, +2994] | **−78** |

三代全部在起点之下。**原因是学习率，不是数据量**——第一版把这里写成"每代数据量不够"，
是没对照的猜测，事后四个对照推翻了它（同一份 79k 数据、同一父模型、同样 8 遍）：

| 对照 | 唯一改动 | vs 父模型（400 局 @512） | Elo |
| --- | --- | --- | ---: |
| 试跑 gen 0 | —（lr 2e-4） | 170-0-230 | **−53** |
| a1 | 8 遍 → 28 遍 | 128-0-272 | **−131** |
| a2 | **lr 2e-4 → 2e-5** | 210-0-190 | **+17** |
| a3 | 关 score 头 | 171-0-229 | −40 |

a1 排除了"遍数不够"（更多遍数更差，纯过拟合），a2 把主因钉在学习率上（只改 lr，摆动
70 Elo），a3 排除 score 头。日志其实早有征兆：父模型在 gen_000 的留出集上 val 3.0485，
子模型 epoch 1 就 3.0707、epoch 8 是 3.0942——**训练在把模型推坏**。lr 2e-4 是给
196k×28 遍（10,700 步）调的，搬到 79k×8 遍（2,328 步）就只剩损伤。

因此：`budget.py` 的每代地板**回退到 2,000 局**（3,900 那个数字建立在错归因上，撤回），
只保留 `min_gens=1`；`run_session.sh` 的热启动学习率默认改成 **2e-5**；并新增
`training/preflight.py`——开窗口前用 2 分钟在冻结权重上量一次留出集、再试几个学习率，
**没有一个能压过基线就拒绝开跑**。这次真正的错误不是调错了 lr，是烧掉 1.6 小时才发现。

**随后的一小时验证（2026-12-02 凌晨，38 分钟跑完四步）**：预检通过、训练曲线不再"越练越坏"，
但 **Elo 测不出来**：a2 vs 起点 +17、gen1 vs a2 +26、gen1 vs 起点 −33，三角闭合误差 76.6 Elo；
三场联合拟合后三个模型都落在起点的 ±20 Elo 内，统计上分不开。原因不是棋力没涨就是噪声——
400 局的分辨率就是 ±17 Elo（1σ），要判定 20 Elo 需要约 4,800 局/对、2 小时。**验收方式必须改**：
要么接受 ±40 Elo 的粗判定（1,200 局），要么每 3 代做一次联合拟合，要么把 Elo 只留给里程碑，
每代用预检筛"练坏了"。细节见 [RUN_3080_TRIAL](../docs/reports/RUN_3080_TRIAL.zh-CN.md) §5.6。

---

## 7. 横评结果（2026-11-23，经典规则，本机）


`training/arena.py --games 6 --time 80 --visits 96`，锚点 random = 0，168 局（**预算不统一，已被 9.2 的 512 visits 表取代，仅作历史记录**）：

| 模型 | Elo（相对随机） | ±90% | 战绩 |
|------|----------------:|------|------|
| `gen_006`（srv1 命名，旧格式） | **+1376** | [1294, 1576] | 40/0/2 |
| gpu:gen_004 | +1136 | [1098, 1229] | 33/0/9 |
| pruning（Alpha-Beta） | +1026 | [946, 1168] | 29/0/13 |
| gpu:gen_002 | +947 | [852, 1040] | 26/0/16 |
| gpu:gen_001 | +787 | [719, 866] | 20/0/22 |
| mcts（CPU） | +514 | [414, 650] | 11/0/31 |
| mcts_nn（旧部署 b2c16） | +444 | [347, 525] | 9/0/33 |
| random | 0 | [−40, 40] | 0/0/42 |

读法：

1. 新流程训出来的模型全部远高于旧部署模型（+787…+1376 对 +444）；
2. **96 visits 太少**：剪枝引擎（+1026）排在 gen_004 与 gen_002 之间。
   下一次横评必须把 visits 提到 512–1024，否则比的是"低预算下的鲁棒性"，不是棋力；
3. gen_001 < gen_002 < gen_004 < gen_006 的顺序与 srv1 池内 Elo 一致，说明两套测法互相印证；
4. random 的 CI 正好跨在 0 上（[−40, +40]），是锚点正确的自检。

复现：

```bash
python training/arena.py --games 6 --time 80 --visits 96 --workers 2 \
  --players random pruning mcts \
            gpu:runs/archive/b4c32-classic-20261122/models/b4c32-s7960-d108000.bin \
            gpu:runs/archive/b4c32-classic-20261122/models/b4c32-s15600-d212000.bin \
            gpu:runs/archive/b4c32-classic-20261122/models/b4c32-s23240-d316000.bin \
  --gpu-binary <build>/shuyi_selfplay_gpu
python training/elo.py --report runs/probes/arena/classic.json --anchor random
```

---

## 8. A值标定（第二套规则第一次定标）

规则里那个"平衡因子"就是本文档里的 A值：`T = P + A`，A 加在红方局面分上。A值公平不公平
不能靠猜，也不能用旧规则的数（两套规则的手数结构完全不同），必须用**该规则的模型自己打自己**
来量：同一权重两边对局，唯一的系统偏差就是颜色。

工具 `training/avalue.py`：

```bash
python training/avalue.py --model runs/training/b4c32-blocking-20261122/models/b4c32-s34760-d470705.bin \
    --ruleset blocking --komis "-2,-1,0,1" --games 240 --visits 192
```

每个 komi 跑 `--mode match`（换色、同模型两边），直接读每局 CSV 的 `a_is_red` + `result`
统计红方得分，再用两参数 logistic 拟合交点 A\*（带 delta-method 的 SE）。`--self-test`
用已知交点的合成曲线验证符号约定（komi 加给红方，斜率必须为正）。

blk1（阻挡规则，b4c32，gen_005，192 visits，每个 komi 240 局）：

| A | 红方得分 | 95% CI | 红/和/黑 |
|---:|---:|---|---|
| −2 | 0.158 | [0.118, 0.210] | 117/22/101 |
| −1 | 0.246 | [0.196, 0.304] | 119/20/101 |
| 0 | 0.344 | [0.287, 0.406] | 118/27/95 |
| +1 | 0.467 | [0.405, 0.530] | 121/28/91 |

**拟合 A\* = +1.26（SE 0.22，斜率 0.506 log-odds/点）。**

结论：

1. **阻挡规则下先手是劣势**：A=0 时红方只有 34.4%，与经典规则的 52.4% 方向相反。
   直觉上说得通——先落的子会先把邻居"让"给对手当封锁点。这条必须写进规则说明。
2. 所以第二套规则的公平 A≈**+1.3**，`pipeline.py` 的 `--komi` 默认值已按规则分开
   （classic −0.5 / blocking +1.3）。
3. 整数 A 下有 9~11% 的和棋；A 取小数（+1.26）结构上禁止平局 —— 想保留和棋就把 A 定成整数 1 或 2。
4. 这个 A 是用**192 visits 的 gen_005** 量的；模型更强或搜索更深时数字会移动，下一轮重测。

## 9. 阻挡规则横评

### 9.1 旧表作废（预算不统一）

2026-11-23 服务器那一跑里我先给过一张表：线路矩阵 128 visits、桥接 96 visits、爬梯 192 visits，
CPU 线路还是按 **220 ms** 跑的。**这张表不再有效** —— 同一张表里混了三种预算，
GPU 行和其它行根本不是一个单位，CPU 行还随主机快慢变。`elo.py` 现在会直接拒绝合并这种矩阵：

```
refusing to merge reports with different visit budgets
(lines_cpu.json: 128, gens.json: 192); every player in one rating must use the same fixed budget
```

旧数字只保留一个用途：说明"96~192 visits 的表会把剪枝插到两代网络之间"。要看棋力，看下面这张。

### 9.2 统一 512 visits 的表（本机，阻挡规则，komi +1.26）

`training/arena.py --games 6 --visits 512 --workers 2`，random 钉 0，共 115 局。
预算全部由 `training/evalconfig.py` 的 `EVAL_VISITS = 512` 决定，四种引擎都是 512。

| 参赛者 | 每步预算 | ELO（相对随机） | ±90% | 战绩 |
|--------|---------|----------------:|------|------|
| `b4c32-s34760-d470705`（第 6 代） | 512 visits | **+1520** | [1529, 1551] | 30/0/0 |
| `mcts_nn`（CPU 前向，同模型） | 512 visits | +1158 | [1137, 1213] | 9/0/0 |
| `b4c32-s17480-d236807`（第 3 代） | 512 visits | +1150 | [1158, 1185] | 24/0/6 |
| pruning（Alpha-Beta） | 512 nodes | +758 | [717, 837] | 27/0/19 |
| `b4c32-s5960-d80938`（第 1 代） | 512 visits | +630 | [545, 729] | 12/0/18 |
| mcts（CPU 无网络） | 512 visits | +498 | [423, 574] | 13/0/25 |
| random | — | 0 | [−27, 27] | 0/0/47 |

读法：

1. **顺序在 512 visits 下成立**：gen_005 > gen_002 > 剪枝 > gen_000 > 纯 MCTS > random。
   剪枝（每步 512 个叶子）仍然**夹在两代网络之间**——这是真的，不是预算造成的假象，
   因为现在所有参赛者都是同一个 512。
2. gen_005 一轮 30:0（对 gen_000/gen_002/pruning/mcts 全胜），说明 3 小时 6 代在阻挡规则下
   还远没到平台期。
3. **CPU 版 MCTS-NN 与 gen_002 打平（+1158 vs +1150）**，但只有 9 局且全胜 ——
   9:0 的成绩给出的 Elo 实际上只有下界意义，别把这两行当成"CPU 版和网络一样强"的证据。
   它每局 ~107 s，这就是为什么它只有 9 局。
4. 每对 4~6 局，区间只够排序。要达到 ±5pp 需要每对 400 局：GPU 一局 10 s，
   400 局 ≈ 1.1 小时/对 ⇒ 完整表必须放服务器（或只比"相邻两代"）。
5. 未败选手（30:0、9:0）的 ±90% 是自举分布被截断的一侧，区间会整体落在点估计**上方**，
   只能当成下界读 —— 这也是为什么 gen_005 与 mcts_nn 的区间看起来"偏"了。
6. 训练循环内部那张表（`pipeline.py --arena-visits`，默认等于 `--visits`）也是按 visits 的，
   但它只是"这一代是否变强"的判据，和这里的 512 标准表**不能混用**。

复现：

```bash
export OMP_NUM_THREADS=1
python training/arena.py --players random pruning mcts \
    gpu:runs/training/b4c32-blocking-20261122/models/b4c32-s5960-d80938.bin \
    gpu:runs/training/b4c32-blocking-20261122/models/b4c32-s17480-d236807.bin \
    gpu:runs/training/b4c32-blocking-20261122/models/b4c32-s34760-d470705.bin \
    --games 6 --visits 512 --komi 1.26 --ruleset blocking --workers 2 \
    --out runs/probes/arena/blocking512/table.json
python training/arena.py --players mcts_nn:runs/training/b4c32-blocking-20261122/models/b4c32-s34760-d470705.bin pruning \
    --games 4 --visits 512 --komi 1.26 --ruleset blocking \
    --out runs/probes/arena/blocking512/mctsnn_vs_pruning.json
python training/elo.py --report runs/probes/arena/blocking512/table.json \
    --report runs/probes/arena/blocking512/cpu_lines.json \
    --report runs/probes/arena/blocking512/mctsnn_vs_pruning.json \
    --report runs/probes/arena/blocking512/mctsnn_probe.json \
    --anchor random --bootstrap 200
```

## 10. blk1 训练曲线（阻挡规则，b4c32，1500 局/代，1024 visits）

| 代 | 方式 | 自对弈局面 | 模型 | 对上一代 | 池内 ELO |
|---:|---|---:|---|---|---|
| 0 | random | 80938 | b4c32-s5960-d80938-blk | 冷启动（无对比） | — |
| 1 | oneply | 77950 | b4c32-s11720-d158888-blk | 0.979 (116/3/1) | — |
| 2 | oneply | 77919 | b4c32-s17480-d236807-blk | 0.746 (88/3/29) | gen_002 +255 / gen_001 +121 / gen_000 −375 |
| 3 | selfplay | 77951 | b4c32-s23240-d314758-blk | 0.912 (105/9/6) | gen_003 +457 / gen_002 +127 / gen_001 −53 / gen_000 −531 |
| 4 | selfplay | 77971 | b4c32-s29000-d392729-blk | 0.754 (86/9/25) | gen_004 +483 / gen_003 +311 / gen_002 −30 / gen_001 −132 / gen_000 −632 |
| 5 | selfplay | 77976 | b4c32-s34760-d470705-blk | 0.633 (69/14/37) | 已到 3 小时窗口，池内 ELO 未跑完 |

要点：

1. **第一个 MCTS 代（gen3）跳跃最大**：对 gen2 是 0.912，池内从 +255 直接到 +457。
   一层扫描代（gen1/gen2）确实只值那 4~7 分钟，第 3 代必须切 MCTS —— 与 srv1 的结论一致。
2. **越往后收益越小**：gen4→gen5 的 head-to-head 只有 0.633，但池内 ELO 仍在涨（gen_004 +483）。
   这正是"要按 ELO 而不是按 val loss 部署"的原因：val_policy 每代都降，棋力两代才涨 10 分。
3. **阻挡规则自带和棋**（komi 0 时 9~14/120），因为 A 是整数；这是规则差异，不是 bug。
4. 时间账：自对弈 ~25 min/代（80938 局面、1024 visits、0.95~1.1 games/s），
   arena+池内 ELO ~6 min/代 ⇒ 3 小时只够 6 代。想跑 10 代（触发换大模型），要么 6 小时、
   要么把 `--games-per-gen` 降到 800。
