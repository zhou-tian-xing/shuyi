# 数弈：历代模型、搜索与结论演进（截至 2026-12-17）

本文按时间顺序整理主线（MCTS + 神经网络）的模型架构与训练配方变化、搜索策略变化、
A 值（komi）等实测结论，以及遇到的障碍与解决方式。每条结论都尽量链到实现、文档或
原始数据。模型代际数、Elo 和排名是**读取时（2026-12-17）的快照**；实时榜单看
[`runs/leaderboard/leaderboard.md`](../../runs/leaderboard/leaderboard.md)。

> 读法说明
> - 本文所有日期均为 2026 年。文中引用旧报告或旧小节时，“当前/现在/最新”
>   都指该报告/小节写成的日期，不代表阅读时的状态。
> - 主线的一代判据通常是**与父代 400 局、每方 512 visits、nopass、A=0.5**，胜率接近
>   50% 时约 **±17.4 Elo（1σ）**、95% 区间约 ±34；表里常只写合并分布的分数或“直接 Elo”。
>   早期报告使用的判据/预算不同，不能直接与 512 visits 表相减，见
>   [`ELO_METHODOLOGY.zh-CN.md`](../ELO_METHODOLOGY.zh-CN.md)。
> - `runs/` 是本地产物，不入 Git（只有 `runs/README.md` 入库）。下文对 `runs/` 的链接在
>   维护者工作树里可点开，clone 后需要生成或从发布包/同步记录获取。

## 0. 截至 2026-12-17 的状态

- 读取时的 512 visits 主表（`nopass`、A=0.5）第一位是
  `b8c768nbt3tf-uncertainty-s1383787-d29276271`，**+4210 Elo**
  （95% CI [+3996,+4527]）；第二位是它的前一分支
  `b8c768nbt3tf-uncertainty-s1368251-d28752726`（+4156），第三位是
  `b8c768nbt3tf-s1368251-d28752726`（+4128），第四位
  `b8c768nbt3tf-s1352603-d28226716`（+4104），第五位
  `tf2-b12c336nbt2-s1243883-d24565500`（+4100）。
  证据：[`runs/leaderboard/leaderboard.md`](../../runs/leaderboard/leaderboard.md)（生成的榜单）。
- 最后一代 `gen_003`（2026-12-17）是 `b8c768nbt3tf-uncertainty`：6000 局自对弈、
  256 visits、16 epochs、523,545 行样本（台账记录值），对父代 231–169
  （`score_a=0.5775`），记 **+54.3 Elo**；父代为
  `b8c768nbt3tf-uncertainty-s1368251-d28752726`。
  证据：[`runs/training/b8c768nbt3tf-uncertainty-nopass-20261215/generations.jsonl`](../../runs/training/b8c768nbt3tf-uncertainty-nopass-20261215/generations.jsonl)。
- `b8c768nbt3tf` 是 8 个 768→256→768 外层残差块、每块 3 层 Pre-RMSNorm/SwiGLU
  Transformer 的嵌套瓶颈主干；普通权重是 `SHUYINN5` 版本 8（约 26.08M 参数，104 MB），
  uncertainty 权重是版本 9（多出搜索价值/误差两个头）。
  证据：[`training/README.md`](../../training/README.md) §3.5；[`engine/src/nn_v5.cpp`](../../engine/src/nn_v5.cpp)；
  [`runs/leaderboard/leaderboard.md`](../../runs/leaderboard/leaderboard.md)。
- 这条链的起点是 2026-11-22 的 b2c16（约 1.3 万参数、每手约 30 ms），中间依次经过
  b4c32、b6c96、b10c128、b4c128nbt、b12c336nbt2、宽度 512 的 tf3 试跑，才到
  b8c768nbt3tf。各阶段的关键判断和失败臂见下文。

---

## 1. 规则与 A 值：后面所有实验的数学底座

- 9×9 棋盘，红先，双方轮流在空格放数字 1–9 的棋子，每种各三枚（共 54 枚）；每格按自身与
  上下左右四邻中“红最大数字 − 黑最大数字”的符号计分，81 格之和为 `P`，终局总分
  `T = P + A`。三套规则（`classic`、`blocking`、`nopass`，默认 `nopass`）只在合法性/
  终局时机上不同，计分共用。见 [`RULES.zh-CN.md`](../RULES.zh-CN.md)。
- **A 的等价类**：`P` 是整数，胜负只看 `sign(P+A)`，所以落在同一开区间 `(k,k+1)` 的 A 对
  每一局的结果完全相同；整数 A 会让某些 `P=-k` 的终局成为和棋，非整数 A 从规则上排除和棋。
  所有 `P ∈ [-73,73]` 都可达，共 147 个整数，非整数 A 不可平局。见
  [`A_VALUE_ANALYSIS.zh-CN.md`](../A_VALUE_ANALYSIS.zh-CN.md) 与
  [`RULES.zh-CN.md`](../RULES.zh-CN.md) §4.4。
- **A 是配置参数，不是规则常量**。代码中的默认值并不统一：
  - 界面：`kDefaultAValue = 0.5`（`ui/src/ui_win32.cpp`）；
  - 训练/评测：`classic −0.5 / blocking +1.26 / nopass +0.5`
    （`training/evalconfig.py` 的 `KOMI_BY_RULESET`）；
  - 引擎协议未收到 `set_a` 时：`1.0`（`engine/include/shuyi/engine.h` 的
    `EngineOptions::aValue`）；
  - `shuyi_prob` 进程未收到 `set_a` 时：`1.0`；ONNX 对照赛曾固定 A=1。
- **A 与 Elo**：对局颜色交替，颜色偏差在双方各占一半，所以相对 Elo 对 A 的偏移不敏感；
  但不同的 A 属于不同评测条件，Elo 表按 `(ruleset, A, visits)` 分表，不能混算。见
  [`ELO_METHODOLOGY.zh-CN.md`](../ELO_METHODOLOGY.zh-CN.md)。

---

## 2. 早期：从 b2c16 到 b10c128/b6c96（2026-11-22 → 2026-12-01）

这一阶段的共同问题不是“网络不够大”，而是**目标质量**、**测量方法和几个基础实现错误**。
它们一次一次被发现、修复，才让后面的架构升级有意义。

| 时间 | 事件 | 关键事实/结论 | 证据 |
| --- | --- | --- | --- |
| 2026-11-22 | onehour：b2c16，15 代 | 2 残差块 × 16 通道、约 1.3 万参数；30 ms/手平均只做约 11 次模拟，合法着法约 347；value 在降但强度不单调，20 局晋升门噪声大 | [`ONE_HOUR_RUN.zh-CN.md`](ONE_HOUR_RUN.zh-CN.md) |
| 2026-11-22 | b10c128 三小时（classic） | 用固定 b2c16 当老师，目标熵恒 2.484、top1≈2.4%；结论是“目标不可学”，不是容量；固定教师蒸馏路线被否定 | [`B10C128_3H_RUN.zh-CN.md`](B10C128_3H_RUN.zh-CN.md)、[`DIAGNOSIS_2026-11-22.zh-CN.md`](DIAGNOSIS_2026-11-22.zh-CN.md) |
| 2026-11-22 | v3fix：b6c64，37 平面 | 修 37 平面布局错位；把 10 ms MCTS 教师换成 GPU 批量/一层全宽扫描后，同网络同特征学生胜率 0.308→0.667——**目标是瓶颈** | [`V3FIX_RUN.zh-CN.md`](V3FIX_RUN.zh-CN.md) |
| 2026-11-22 | srv1：b4c32，7 代，RTX 3080 | 全 GPU 自对弈+训练；gen1 对 gen0 0.988、gen2 对 gen1 0.838，之后平台；komi=-5 导致六成对局开局即定色，公平 komi 实测约 −0.3，默认改为 −0.5；val 指标下降但胜率不涨，确立“只认对局” | [`SRV1_RUN.zh-CN.md`](SRV1_RUN.zh-CN.md)、[`training/README.md`](../../training/README.md) §6 |
| 2026-11-23 | blocking 规则与 b4c32 首跑 | 阻挡规则加入；b4c32 gen3 对 gen2 0.912；A=+1.26（旧 6 块模型的阻挡标定，SE 0.22） | [`PLAN_BLOCK_RULE.zh-CN.md`](../plans/PLAN_BLOCK_RULE.zh-CN.md)、[`training/README.md`](../../training/README.md) §6/§8 |
| 2026-11-23/24 | b4c32 + A 进网络（v4） | `SHUYINN4`：全局 24 维含 `A/10` 与 A 的绝对值除以 10；价值目标改为按终局分重算；v3→v4 热启动 gen0 对旧模型 0.675（+128 Elo 级别），但池内 Elo 无稳定爬升 | [`training/README.md`](../../training/README.md) §6“A 值成为网络输入” |
| 2026-11-24 | nopass（无过手）设为默认 | 落子限制同 blocking，无合法着法立刻终局；实测仅约 0.3–0.5% 的局在 54 手前结束，换规则不必重训；阻挡模型可直接用于 nopass | [`RULES.zh-CN.md`](../RULES.zh-CN.md) §7、[`training/README.md`](../../training/README.md) §6 |
| 2026-11-24 → 12-01 | b6c96 链与 b10c128 扩容实验 | b6c96 ≈1.03M 参数；b10c128 ≈2.98M。b10c128 首轮 60 遍掉 62 Elo，曾被误读为“容量无用”；重做 28 遍对照臂后变正，证明是**遍数/教师强弱**被混在一起。b6c96 在 485 万局面时仍追平 b10c128 | [`B10C128_RECIPE.zh-CN.md`](B10C128_RECIPE.zh-CN.md)、[`RUN_B10C128.zh-CN.md`](RUN_B10C128.zh-CN.md)、[`RUN_B6C96_20261129.zh-CN.md`](RUN_B6C96_20261129.zh-CN.md) |
| 2026-11-26/27 | 建立 512 visits 第二张榜 | 64 visits 的排序可粗用，但顶端不行；绝对分随预算移动（同模型 64→512 可差约 +220 中位），因此报数必须带 visits；修排行榜连通分支（断开图会算错） | [`LADDER_512.zh-CN.md`](LADDER_512.zh-CN.md) |
| 2026-12-01 | 3080 试跑与学习率教训 | 3 小时试跑三代掉 53/71/78 Elo；对照把 8 遍→28 遍、lr 2e-4→2e-5 分开，结论是**学习率过大**，不是数据量；训练前需用 `preflight.py` 做小对照 | [`RUN_3080_TRIAL.zh-CN.md`](RUN_3080_TRIAL.zh-CN.md)、[`training/README.md`](../../training/README.md) §6 |
| 2026-12-01 | 外部 Numerith ONNX 的冲击 | 18.6M 参数的 `tf3-b7c192nbt`（分差头 + score PUCT）64 visits 与 1000 ms 各 6 局 6–0 击败当时的 b10c128 榜首；推翻“容量不是瓶颈”的旧结论，开始转向 NBT+注意力/KataGo 形状 | [`NUMERITH_ONNX_MODEL.zh-CN.md`](NUMERITH_ONNX_MODEL.zh-CN.md)、[`MAINLINE_VS_ONNX_MATCHES.zh-CN.md`](MAINLINE_VS_ONNX_MATCHES.zh-CN.md) |

早期最关键的三条方法论结论（后文反复出现）：

1. **loss/val 不是棋力**：验证损失下降但直接对局不动（[`SRV1_RUN.zh-CN.md`](SRV1_RUN.zh-CN.md)）；后来 32 轮
   对 4 轮的 val 几乎不变却相差 +45 Elo（[`FINDINGS.md`](../../conclusions/FINDINGS.md) §3）。
2. **测量必须独立**：固定 seed 会让“200 局”退化成同一局重放，产生假 +190 Elo；之后每局
   换 seed/开局，颜色交替（[`FINDINGS.md`](../../conclusions/FINDINGS.md) §6）。
3. **容量归因必须控制变量**：b10c128 的“容量无用”和后来“遍数太多”混杂过；ONNX 模型又证明
   容量/形状确实可能带来代差——最终只能靠控制变量的直接对局下结论。

---

## 3. b4c128nbt：第一次架构换代与搜索测量（2026-12-02 → 2026-12-08）

### 3.1 架构与理由

2026-12-02 的规格（[`ARCH_V5_SPEC.zh-CN.md`](ARCH_V5_SPEC.zh-CN.md)）把主干从 ResNet
改成 **4 个瓶颈卷积块（nbt）+ 2 个注意力块交替、主通道 256 / 瓶颈 128**，价值出口从
“全局均值”改为 128 通道 × 5 路池化，全局量在输入层和每个注意力块注入；
约 2.84M 参数 / 49 层 / 225M MAC，文件族 `tf2-b4c128nbt-s…`，`SHUYINN5` 头。
实现是 [`training/arch_nbtft.py`](../../training/arch_nbtft.py)，C++ 读取与推理在
[`engine/src/nn_v5.cpp`](../../engine/src/nn_v5.cpp)，形状由
[`training/tests/test_arch_nbtft.py`](../../training/tests/test_arch_nbtft.py) 钉住。
动机直接来自上一节的外部 ONNX 模型（18.6M、3 层注意力 + 7 个瓶颈卷积块）以 6–0
击败当时的 b10c128——瓶颈卷积 + 全局注意力确实能抬高一档；同时历史语料已丢失，所以
新架构用旧模型的**蒸馏数据做 bootstrap**（生成、训练、CPU/CUDA/导出逐值对齐的过程见
[`training/README.md`](../../training/README.md) §6 的 2026-12-02 记录）。

### 3.2 配方与关键障碍

- 自对弈 4000 局 × 256 visits；训练热启动上一代、`--freeze-bn`、32 epochs、
  lr 2e-5→2e-6（先给 32 轮而不是 4 轮）；数据 = 上一代 + 本代，约 21 万局面/代。
- **折叠 BatchNorm 被热启动毁掉**（2026-12-03）：`model.train()` 重新用 batch 统计归一化，
  覆盖了导出时折叠的 running stats；同一代、同一数据只加 `--freeze-bn`，对局从 0.4075
  变 0.7025（400 局 @512）。此前“lr 2e-4 必掉、只能用 2e-5”的结论因此作废，lr 需要重测。
  证据：[`training/README.md`](../../training/README.md) §6“热启动会毁掉折叠的 BatchNorm”。
- **CUDA 注意力块的两个 bias bug**（2026-12-07）：QKV 的 bias 未加；`biasActKernel`
  用卷积的 `idx/n` 下标给 token-major 缓冲区加偏置。同一模型在真实局面上 CPU/CUDA 的
  policy logits 差 1.505、value 差 1.07e-2、score 差 0.348；修复后（关闭 TF32）分别为
  5.2e-5 / 2.2e-6 / 1.0e-5。**所有此前用 CUDA 评出的 Elo 都是在有偏评估器上量的**，
  gen_023 与 gen_024 之间因此存在评估器边界。证据：
  [`FINDINGS.md`](../../conclusions/FINDINGS.md) §12–§13。
- **价值池化改动**：2026-12-04 把 value 头从多路池化改成均值池化（格式升到 6），
  之前约 84% 的子节点价值抖动来自多余池化；gen_009 对父代 +125（其中包含补齐欠训练）。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §3/§15；提交 `e4d7f13`。
- **搜索形状与测量**：见 §6；其中“未试走法给 1e9 分 + 固定宽度截断”使 256 visits 的
  平均深度只有 2.01，新搜索（不强制首访、不截断）对旧搜索 350:50（+338 Elo），
  随后 gen_017/018 对父代 +54.3/+38.4。这是本阶段单条最大的搜索修复。

### 3.3 这一阶段确认的结论

| 问题 | 实测 | 证据 |
| --- | --- | --- |
| 多训几轮值不值？ | 同父代同数据，32 轮对 4 轮 400 局 **+45 Elo**（0.565），val 几乎不变 | [`FINDINGS.md`](../../conclusions/FINDINGS.md) §3 |
| 三种效用谁强？ | 100 局级：winloss > mixed > score；量级测不准（score 侧 cpuct 也不同） | [`FINDINGS.md`](../../conclusions/FINDINGS.md) §4 |
| A=0.5 还是 1.0？ | 同模型各 400 局 @512：红方得分 0.410 vs 0.555；A=1.0 有 24.5% 和棋；A=1.0 最接近 50/50（该模型） | [`FINDINGS.md`](../../conclusions/FINDINGS.md) §9.3 |
| cpuct | 0.25 对 1.5：400 局 241:159（约 +72 Elo）；0.75–10 深度平坦 | [`FINDINGS.md`](../../conclusions/FINDINGS.md) §9.1 |
| 128 visits × 8000 局？ | 等算力下 16 轮 +12 / 32 轮 +38.4，瓶颈在训练侧，不在数据侧 | [`FINDINGS.md`](../../conclusions/FINDINGS.md) §9.4 |
| 自对弈新搜索后还涨吗？ | gen_017 +54.3、gen_018 +38.4；gen_019–021 旧尺子 +24/+9/+26；gen_023 −12.2（有偏 CUDA）；gen_024 +17.4、gen_025 +12.2（修复后） | [`FINDINGS.md`](../../conclusions/FINDINGS.md) §8/§11/§13 |

阶段末（2026-12-08）的旧链末代 `s926475` 读取时在 512 榜上是 **+3656**
（第 37；[`runs/leaderboard/leaderboard.md`](../../runs/leaderboard/leaderboard.md)）。
完整逐代表见附录 A。

---

## 4. b12c336nbt2：从零冷启动、单向循环与搜索工程（2026-12-08 → 2026-12-15）

### 4.1 架构与冷启动

2026-12-08 换到 **12 块、336 通道、bottleneck 168、8 头注意力**：
`nbt2 nbt2 nbt2 tf` 重复 3 次，8.78M 参数、约 35.1 MB。`nbt2` 是嵌套瓶颈
（块内再做一层 inner residual），导出时把 BN 折进卷积，文件仍是 `SHUYINN5`
（b12 模型文件是版本 6）。规格与配方见 [`B12C336_RUN.zh-CN.md`](B12C336_RUN.zh-CN.md)、
[`FINDINGS.md`](../../conclusions/FINDINGS.md) §14；实现仍是
[`training/arch_nbtft.py`](../../training/arch_nbtft.py) 与
[`engine/src/nn_v5.cpp`](../../engine/src/nn_v5.cpp)。

第一批数据没有父代权重可热启动，训练器在 3080 上从零跑；但数据仍由旧链的强模型作为
teacher 生成，所以计算/数据量的编号沿整条链累计。首代：

- `gen_000` 从零 96 轮计划，48 轮时 val–loss 从 19 轮的 1.7935 回升到 1.88，明确过拟合；
  导出 48 轮对当时 gen_025 仅 **−50.7 Elo**；而 19 轮快照对 48 轮 **+63.2**。
  结论：从零/低 lr 长训时 `val` 最优点有意义；但热启动的代内更新不是这种情形。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §15/§16.1。
- 基因命名 `s/d` 是整条链累计，不因换架构清零；新生成的 `nbt2` 文件格式仍是版本 6
  （`engine/src/nn_v5.cpp` 的版本号与 `nbt2` 的 kind 值）。

### 4.2 单向循环与训练幅度

“一份语料只训一次”的单向循环（[`training/oneway_step.sh`](../../training/oneway_step.sh)）
确立于 2026-12-09：每代由上一代模型采 4000 局 × 256 visits（211k 左右局面），只拿这一份
热启动训练，不再 replay 旧语料、不再重复喂已验证数据。

- `gen_001` 同语料两档：24 轮 lr 1e-4 **−40.1**；16 轮 lr 2e-5 **+88.7**（384 局中断）。
  1e-4 版预测更好（policy CE 1.909→1.809、value MSE 0.180→0.081、top1 0.792→0.864）
  但棋力更差——**预测变好不等于棋力变好**，原因是策略被锐化并把 256 visits 的高方差
  搜索值记得太死。证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §16。
- 后续代：gen_002 加宽探索（`--temp-moves 24`、`--noise 0.35`）**+50.7**；
  gen_003 **+15.6**；gen_004 用两档搜索 8000 局@800/100 **−24.4**；
  gen_005–008 在 −15.6～+12.2 间波动（其中 gen_007 只收到约 1/3 计划数据）。
  证据：附录 B 与 [`FINDINGS.md`](../../conclusions/FINDINGS.md) §17–§22.1。
- 探索的语料变化：gen_002 的目标熵 1.3858→1.5696、support 21.7→29.3，子代校准反而变好；
  说明“更尖”不是目标，“尖且准”才是。证据：§17。

### 4.3 搜索工程：两档、树复用、错着分支与精确残局

这几项在 b12c336 期定型（具体机制见 §6）：

- **两档搜索**（2026-12-10）：25% 局面 800 visits 写样本、75% 100 visits 只走棋不写；
  已定局后大幅降低满算比例；2.5% 非常规分支。第一版因脚本未部署实际跑成“每步 800、
  全写”，7 小时后才被发现——之后要求以进程命令行/日志头部核对配方。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §21。
- **树复用 + maxVisits**：`Tree::promote` 保留子树统计；预算是根节点累计访问上限，
  策略目标用根累计分布（不是增量），提根后重新加 Dirichlet 噪声；实测 0.438→0.52 局/秒，
  但 **12-10 的 `promote` 把 `nodeVisits` 减到 0**，使 PUCT 探索项失真；gen_009 起修复
  （保留节点计数、重算根先验并补到 root-k、评测逐手清树/关噪声），gen_009 对 gen_008
  **+38.4**。证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §21.1/§22.5/§22.6。
- **错着分支 + 精确残局**（2026-12-12 起）：主线每手 2.5% 概率在候选中走一个访问数低于
  最高值的着法，分支各目标独立；≤5 枚棋子时先尝试精确求解（每条续弈 4096 节点），
  成功后用最优着法生成策略、精确终局标注。32 局冒烟产生 49 条分支、1360 分支样本、
  284 精确样本。证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §22.9。
- **A 值标定**（2026-12-10）：同模型 512 visits、A=0/0.5/1 各 100 局，红方得分
  0.345/0.410/0.555；胜率拟合 `A*=+0.815±0.696`，目差拟合 `A*=+0.743±0.198`。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §20；其与“同一开区间 A 等价”
  的关系见 §7。

### 4.4 后期增长与边界

- gen_005 起数据量从 4000 增到 6000 局；gen_009 起评测固定“逐手清树、关噪声”，
  arena 的 `root_k/top_k` 仍记 32/16（与自对弈的 0/0 不同）。
- gen_022 后单代在 +45.4/+12.2/−5.2/−10.4/+1.7/+3.5/+6.9 之间波动；整体仍缓慢增长，
  但单代增量的置信区间通常跨 0。阶段末 gen_028 累计口径模型
`tf2-b12c336nbt2-s1321483-d27179457` 对父代 +6.9，读取时 512 榜 +4096；本阶段在
读取时榜的最高分是 gen_023 `s1243883` 的 **+4100**（第 5）。
  证据：附录 B、[`runs/leaderboard/leaderboard.md`](../../runs/leaderboard/leaderboard.md)。
- 在此期间还验证了 **ONNX 对照**：主线从 2026-12-05 的一路落后（0.25–0.375）到
  2026-12-11 的 0.80、12-13 的 0.90、12-14 的 0.90/0.975，说明主线在 b12c336+搜索修复
  之后反超外部 ONNX 模型；这些是固定 20 局的 sanity check，不是 Elo 标定（口径见
  [`MAINLINE_VS_ONNX_MATCHES.zh-CN.md`](MAINLINE_VS_ONNX_MATCHES.zh-CN.md)）。

---

## 5. 宽主干与嵌套 Transformer（2026-12-15 → 2026-12-17）

### 5.1 方案 A：tf3-b15c512nbt2（试跑，gen_029）

12 个 nbt2 块 + 3 个注意力、512 通道/256 瓶颈，约 25.2M 参数（该文件
`tf3-b15c512nbt2-s1337051-d27703703.bin` 约 100.9 MB，`SHUYINN5` 版本 7）。
规格见 [`WIDE_NBTFT_ARCHITECTURE.zh-CN.md`](WIDE_NBTFT_ARCHITECTURE.zh-CN.md)；
训练沿用 gen_028 的教师语料冷启动，gen_029 对 gen_028 **−40.1**（读取时榜 +4056）。
只有一代，不能单凭这一次判“宽架构不行”，但冷启动代价和当时数据规模已经显然不够
（对照：同语料下 b8 方案 gen_000 也是 −61.4，随后热启动立刻转正）。
证据：[`runs/training/tf3-b15c512nbt2-nopass-20261208/generations.jsonl`](../../runs/training/tf3-b15c512nbt2-nopass-20261208/generations.jsonl)、
[`training/README.md`](../../training/README.md) §3.5。

### 5.2 方案 B：b8c768nbt3tf（主线转入的嵌套 Transformer）

按 [`shuyi_architecture_plan_B.md`](../../shuyi_architecture_plan_B.md)：8 个
768→256→768 外层残差块、每块 3 层 Pre-RMSNorm/SwiGLU Transformer（共 24 层），
40 输入平面、24 维全局量、三分类 ownership；普通版 `SHUYINN5` 版本 8，约 26.08M 参数
（104 MB），带搜索价值/误差头的 uncertainty 版为版本 9。实现与形状由
[`training/arch_nbtft.py`](../../training/arch_nbtft.py) 的 `NESTED_TF_TRUNK`、
[`engine/src/nn_v5.cpp`](../../engine/src/nn_v5.cpp) 的 `kVersionNestedTransformer`
钉住；训练开关 `--arch nbtft --nested-tf --input-planes 40 --a-cond`
（[`training/README.md`](../../training/README.md) §3.5）。

配方继续“单向”：每代 6000 局 × 256 visits、16 epochs、无跨代 replay；首代复用
gen_028 教师语料冷启动，之后同架构热启动。逐代：

| 代 | 模型 | 对父代 400 局 | score_a | 直接 Elo | 说明 |
| --- | --- | --- | ---: | ---: | --- |
| gen_000 | `b8c768nbt3tf-s1337051-d27703703` | 冷启动 vs gen_028 | 0.4125 | **−61.4** | 随机初始化，教师语料；实际 320 局（计划 400） |
| gen_001 | `b8c768nbt3tf-s1352603-d28226716` | 239–161 | 0.5975 | **+68.6** | 同架构热启动 |
| gen_002 | `b8c768nbt3tf-s1368251-d28752726` | 214–186 | 0.5350 | **+24.4** | 继续热启动 |
| gen_002a | `b8c768nbt3tf-uncertainty-s1368251-d28752726` | vs gen_002（uncertainty 加权） | 0.54 | **+28** | 版本 9 的首个试验快照 |
| gen_003 | `b8c768nbt3tf-uncertainty-s1383787-d29276271` | vs gen_002a 231–169 | 0.5775 | **+54.3** | 读取时榜首 |

证据：附录 C；[`runs/training/b8c768nbt3tf-nopass-20261215/generations.jsonl`](../../runs/training/b8c768nbt3tf-nopass-20261215/generations.jsonl)、
[`runs/training/b8c768nbt3tf-uncertainty-nopass-20261215/generations.jsonl`](../../runs/training/b8c768nbt3tf-uncertainty-nopass-20261215/generations.jsonl)、
[`gen_002a/arena_vs_gen_002.json`](../../runs/training/b8c768nbt3tf-nopass-20261215/gen_002a/arena_vs_gen_002.json)。

### 5.3 搜索价值、误差头与不确定性（版本 9）

2026-12-16 的提交加入了 **root search value 辅助头**，随后又加入 **search error**
头（价值误差的平方预测）。训练目标是自对弈写入的 `rootValue` 的 MSE 及残差平方；
仅嵌套 Transformer + A 条件化模型可用（[`training/train_model.py`](../../training/train_model.py)
的 `--search-value-weight` / `--search-error-weight`，导出逻辑见
[`training/arch_nbtft.py`](../../training/arch_nbtft.py) 的 `SEARCH_ERROR_VERSION`）。
搜索侧的对应改动：

- **动态 PUCT**（默认开启）：按子边价值/效用样本的离散程度缩放探索常数；
  见 `engine/include/shuyi/search_weights.h`、`engine/src/mcts.cpp` 与 `config/shuyi.cfg`。
- **误差加权**：`searchErrorWeight = clamp(reference / (floor + sqrt(error)), min, max)`，
  `search.uncertainty_weight` 默认 **false**，只有配置或自对弈实验开关打开时使用 v9 的
  误差头。
- 界面/协议把搜索的胜率不确定度（按有效样本计算）写进分析记录；对应提交
  `7f36c41`、`fe80d83`、`d74e747`，字段说明见 [`protocol/ENGINE_PROTOCOL.md`](../../protocol/ENGINE_PROTOCOL.md)。

v9 的强度证据只在打开 uncertainty 加权的对照赛里（gen_002a vs gen_002、gen_003 vs gen_002a），
不能直接等同于“默认引擎配置下的 +28/+54”。默认配置与未决项见 §10。

---

## 6. 搜索策略变化通史

### 6.1 预算与终局（2026-11-22 → 2026-11-24）

1. **时间预算 → visits 预算**：最初 10 ms/手 ≈ 11 次模拟，而合法着法约 347，自对弈目标
   几乎不携带信息；改写为批量 GPU MCTS + 访问次数预算，并用 `root_k` / `top_k`
   限制搜索宽度。理由和证据：[`DIAGNOSIS_2026-11-22.zh-CN.md`](DIAGNOSIS_2026-11-22.zh-CN.md)。
2. **终局求解**：终局节点按精确值回传（MCTS-Solver），后来升级为剩余 ≤10 手时渐进式
   negamax（`engine/src/endgame.cpp`）；已证明节点不再被网络评估覆盖。证明值与网络
   估计分开，`proven=true` 的目差来自精确求解，未解出时界面显示 `--`。
   证据：[`ENGINE_ARCHITECTURE.zh-CN.md`](../ENGINE_ARCHITECTURE.zh-CN.md) §3、§10。
3. **去掉隐藏的树大小上限**：3.5 万 visits 时未终局叶子曾被当终局，产生假的 100% 胜率；
   停止条件只保留访问预算、墙钟（仅落子）和 `stop`（[`engine/README.md`](../../engine/README.md)）。
4. **对称与根宽度**：对称轨道共享访问；根节点渐进展宽（初始 8 个候选，之后每约 16 次
   访问多开 1 个，上限 `search.root_children`），避免短时限把预算摊成“每格 1 次”。
   证据：[`ENGINE_ARCHITECTURE.zh-CN.md`](../ENGINE_ARCHITECTURE.zh-CN.md) §4。
5. **预算语义修正**（2026-12-07）：`analyze N` / `set_visits` 是“该局面根节点的总访问数”，
   不是本次新增；`report` 只发布已有树、不花访问；自动分析沿主干 `play` 复用树；只有改变
   局面的操作才停止自动分析。证据：协议 [`ENGINE_PROTOCOL.md`](../../protocol/ENGINE_PROTOCOL.md)、
   [`ui/README.md`](../../ui/README.md)。

### 6.2 效用函数与探索常数（2026-12-01 → 2026-12-05）

- 引擎专家配置从 `winloss` 扩成 `winloss` / `score` / `mixed`，`mixed` 默认：
  `u = (W·winrate + S·(0.5 + 0.5·tanh(margin/scale))) / (W+S)`，`W=1.0`、`S=0.35`、
  `scale=3.0`。原因：接近饱和的胜率分不开着法，目差项还能区分。实现与实测见
  [`docs/UTILITY.md`](../UTILITY.md)、[`config/shuyi.cfg`](../../config/shuyi.cfg)。
- cpuct 0.25 对 1.5 的 400 局 241:159（+72 Elo）；但 0.75–10 深度平坦，说明它调的是
  “价值 vs 先验”的权重而非搜索深度。证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §9.1。
  注意这条是旧评估器/旧主干时代的结论；b12c336 开始自对弈链条改用 cpuct 1.5，理由与
  变化见 [`FINDINGS.md`](../../conclusions/FINDINGS.md) §14、[`B12C336_RUN.zh-CN.md`](B12C336_RUN.zh-CN.md)。

### 6.3 强制首访与宽度截断（2026-12-05，最大的单条修复）

- 旧搜索：未试过的走法给 `1e9+prior`（保证每个候选先试一次）、根/内部按固定个数截断
  （根 32、内部 16）。256 visits 下访问加权平均深度只有 **2.01**，最大 11。
- 新搜索：未试走法不压过已搜索走法，宽度不截断（`--no-forced-first --root-k 0 --top-k 0`）；
  同模型 256 visits 平均深度 **2.96**、最大 17，对旧搜索 **350:50 (+338 Elo)**；
  之后 gen_017/018 对父代 +54.3/+38.4。证据：
  [`FINDINGS.md`](../../conclusions/FINDINGS.md) §8；
  实现开关见 [`tools/selfplay/selfplay_gpu.cpp`](../../tools/selfplay/selfplay_gpu.cpp) 的
  `--no-forced-first`、`--root-k`、`--top-k`。
- 按先验质量剪枝（保留累计先验 95% 的着法）对全宽没有优势（400 局 203:197，噪声内），
  所以宽度仍按“不截断”处理。

> **边界**：这组新搜索形状主要落在自对弈/`--mode match` 工具里；主线 `engine/src/mcts.cpp`
> 至今仍有 `chooseUntried` 强制首访逻辑，且自对弈默认宽度（32/16）与判据默认不同。
> 详见 §10。不要说“主引擎已完全切到新搜索形状”。

### 6.4 树复用、两档自对弈与残局监督（2026-12-10 → 2026-12-12）

- **两档自对弈**：25% 局面 800 visits 写入、75% 100 visits 只走不写；已定局后进一步降比例；
  2.5% 非常规着法走“错着分支”并让下一局面满算。目的不是让每一行更便宜，而是把预算
  集中到更少但更新鲜、目标搜索更深的局面上。实测 0.438 局/秒、约 9–10 行/局；代价是
  一代更贵（[`FINDINGS.md`](../../conclusions/FINDINGS.md) §21）。
  注意这项能力虽已进入 `training/oneway_step.sh`（`TIER_ARGS` 默认开启），但现有 b8
  run 的自对弈日志和训练台账都显示约 83–86 行/局（6000 局约产 52.3–52.6 万行），与两档
  试验的约 9–10 行/局不符，看起来仍是每步按 `--visits 256` 全量写入。因此本报告只把两档
  记为当时已验证的能力与历史试验配方，不把它写成 b8 的既定训练方式；差异见 §10。
- **树复用 + maxVisits**：`Tree::promote` 保留子树统计；根累计访问有限（`maxVisits`），
  提根后先验重新扰动；策略目标 = 根累计访问分布。第一版把节点计数清零的 bug 在 gen_009
  修复后，gen_009 对 gen_008 +38.4。证据：§21.1、§22.5–§22.6。
- **错着分支与精确残局**：2.5% 分支写入独立目标；≤5 子且求解成功时用精确最优着法目标。
  实现于自对弈工具；主线引擎的终局求解是同一套 negamax 思路，但自对弈选项和引擎
  搜索是分别维护的。

### 6.5 界面一致性：选点、主变与 report（2026-12-05 → 2026-12-07）

- 界面“选点”原按 Wilson 95% 下界排序，而引擎落子按访问数；130/130 的分歧中面板选了
  访问更少但下界更高的点（平均胜率差 +8.1pp、平均访问差 −94）。修复后选点按访问数，
  已解算优先、胜率只作 tiebreak，悬停主变用同一规则。证据：
  [`FINDINGS.md`](../../conclusions/FINDINGS.md) §10、提交 `c0f4b07`。
- 界面显示引擎报回的胜率（不再套下界）；求解值只在真正求解后显示，网络采样分不冒充
  精确值；悬停/ownership 等语义见 [`ui/README.md`](../../ui/README.md) 与
  [`ENGINE_ARCHITECTURE.zh-CN.md`](../ENGINE_ARCHITECTURE.zh-CN.md) §5。

### 6.6 动态 PUCT、误差加权与不确定性（2026-12-16 → 2026-12-17）

- 动态 PUCT 默认开启：用子边样本的效用方差缩放探索；`search.dynamic_cpuct=true`
  （`config/shuyi.cfg`、`engine/src/mcts.cpp`、`engine/include/shuyi/search_weights.h`）。
- 误差加权：v9 模型预测“短程价值误差”的平方，搜索按
  `clamp(reference/(floor+sqrt(error)), min, max)` 降权不确定性高的叶子；
  `search.uncertainty_weight` 默认 false，需配置/实验显式打开。
- 分析输出新增 `value_uncertainty`（按有效样本数估计的胜率标准误）；界面/协议字段见
  [`protocol/ENGINE_PROTOCOL.md`](../../protocol/ENGINE_PROTOCOL.md)。
- 现有证据：gen_002a 对 gen_002（A 侧开 uncertainty weighting）**+28**，gen_003 对
  gen_002a **+54.3**；但 v9 头只在模型/warm-start 条件下可用，且默认配置没有打开
  误差加权，所以强度收益与配置强相关。

### 6.7 搜索侧尚未统一的点

1. **主引擎搜索**：`engine/src/mcts.cpp` 仍有 `chooseUntried` 强制首访；自对弈/判据工具
   的“不强制首访 + 不截断”不是主引擎默认路径。`config/shuyi.cfg` 的
   `search.utility=mixed`、`search.cpuct=0.25` 与自对弈脚本常用的
   `winloss`、`cpuct=1.5` 也不同（脚本/进程参数以实际命令为准）。
2. **v9 搜索价值头**：训练与导出都带 `search_value_head` / `search_error_head`；C++ 加载
   后者用于误差加权，前者在读入后未进入搜索/输出路径（`engine/src/nn_v5.cpp` 读入
   `searchValue` 后不再使用；`NnOutput` 只有 `searchError`）。
3. **默认 A**：界面 0.5、训练/评测 nopass 0.5、引擎未收到 `set_a` 时 1.0、`shuyi_prob`
   1.0、ONNX 对照赛 1.0，见 §1/§7；跨引擎比较时必须写明。

---

## 7. A 值（komi）结论专章

### 7.1 规则层与连续量是两件事

- 终局只看 `sign(P+A)`，`P` 为整数。**同一开区间 `(k,k+1)` 内所有 A 对每一局等价**；
  整数 A 才会出现 `T=0` 的平局。见 §1 与 [`RULES.zh-CN.md`](../RULES.zh-CN.md) §4.4。
- 因此“目差拟合得到 A*=+0.743”里的 0.743 是**连续预期目差为 0 的点**，不是规则层一个
  新的可选平衡档；规则层的 A 在 0.5 与 1.0 之间的所有值都等价于 0.5（例：0.5 与 0.75
  对每局胜负完全相同）。报告或界面里不要把连续拟合值当成“A=0.75 的规则改动”。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §20 与 §5 的数学事实。

### 7.2 历次标定

| 时间 | 模型/条件 | 结果 | 证据 |
| --- | --- | --- | --- |
| 2026-11-22 | srv1 的 b4c32 gen2，classic，512 visits，160 局 | komi 0 红胜 52.4%，komi −5 红胜 10.9% ⇒ 公平值约 −0.3；默认由 −5 改 −0.5 | [`SRV1_RUN.zh-CN.md`](SRV1_RUN.zh-CN.md) |
| 2026-11-24 | A-blind v3 `b4c32-s34760`，nopass，64 visits，每点 150–200 局 | A*=+0.55±0.17；半整数 A 无和棋 | [`RULES.zh-CN.md`](../RULES.zh-CN.md) §4.4 |
| 2026-11-24 | 同一局面的 v4 模型 `b6c96-s13520`（A 是输入） | A*≈−0.18：模型会按 A 调整着法；标定必须注意 A-blind / 条件化模型 | 同上 |
| 2026-11-25 | `b6c96-s179866`，nopass，1024 visits，A=0/0.5/1 各 200 局 | A*=+0.48，95% [+0.30,+0.67] | [`A_VALUE_ANALYSIS.zh-CN.md`](../A_VALUE_ANALYSIS.zh-CN.md) 末节 |
| 2026-12-01 | blocking，b4c32 gen_005，192 visits，各 240 局 | A*=+1.26（SE 0.22）；这是阻挡规则的标定，不可用于 nopass | [`training/README.md`](../../training/README.md) §8 |
| 2026-12-05 | `s746923`，新搜索形状，512 visits，A=0.5/1.0 各 400 局 | 红得分 0.410/0.555；A=1.0 有 24.5% 和棋；0.5→1.0 的变化几乎全是 `P(raw=−1)` 翻转的规则效应 | [`FINDINGS.md`](../../conclusions/FINDINGS.md) §9.3 |
| 2026-12-10 | `tf2-b12c336nbt2-s1039851`，512 visits，A=0/0.5/1 各 100 局 | 目差拟合 +0.743±0.198；胜率拟合 +0.815±0.696；连续公平点约 +0.74 | [`FINDINGS.md`](../../conclusions/FINDINGS.md) §20 |

### 7.3 默认值与取舍

- 联赛/判据表（nopass）长期用 **A=0.5**：它让对局无和棋、跨代可比；A=1.0 更接近
  当时模型的 50/50 但约四分之一对局和棋，且和棋对胜负/价值训练的影响需要单独评估。
- 代码默认值见 §1；自对弈命令行用 `--komi 0.5`、`--a-values 0.5,1.5,-0.5`，
  训练时重抽 A 并按终局分重算 value 标签（[`training/oneway_step.sh`](../../training/oneway_step.sh)、
  [`training/train_model.py`](../../training/train_model.py)）。
- A=1.0 的“最接近 50/50”是 `s746923` 在 2026-12-05 的测量，不是对所有未来模型成立的
  定律；固定用 A=0.5 做相对评估仍有效，因为颜色交替使相对 Elo 对颜色偏差不敏感。

---

## 8. 评测方法与工程教训

### 8.1 评测规则（为什么数字能信）

- **预算按 visits**，不用墙钟时间做实验变量；一个“visit”在 GPU/CPU/MCTS/传统引擎中的
  实现不同，但同一张表必须一致。预算常量在 [`training/evalconfig.py`](../../training/evalconfig.py)
  （`EVAL_VISITS=512`）。见 [`ELO_METHODOLOGY.zh-CN.md`](../ELO_METHODOLOGY.zh-CN.md)。
- **每一局独立**：固定 `search.seed` 会把 400 局变成同一局重放；之后每局换开局/seed，
  颜色交替。证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §6。
- **Elo 拟合**：[`training/elo.py`](../../training/elo.py) / [`training/leaderboard.py`](../../training/leaderboard.py)：
  random=0 锚点、Bradley–Terry/Logistic、收敛判据（位移 <0.02 Elo）、大先验 σ、200 次
  bootstrap 的 95% CI；只给含锚点的连通分量定分。见 [`ELO_METHODOLOGY.zh-CN.md`](../ELO_METHODOLOGY.zh-CN.md)。
- **可分辨度**：400 局 @512、五五开附近约 ±17.4 Elo（1σ）；单代几十 Elo 的差异常落在区间内，
  判一代好坏优先看它与父代的直接对局；要分辨更小差距需要多代/更多局。
- **不能跨边界比较**：不同 visits、不同 A/规则、不同评估器版本、不同搜索形状之间的
  数字不能直接相减。典型边界：2026-12-07 的 CUDA 注意力 bias 修复（gen_023 之前/之后）、
  2026-12-05 的新搜索形状（gen_019 之前/之后）。证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §8/§9.5/§12/§13。
- **一次只改一个变量**：l/r、轮数、visits、搜索宽度和效用常被混在一起；b10c128 的三轮
  对照（60 遍 vs 28 遍、2,332 局 vs 4,285 局）和 3080 试跑是最典型的反例与纠正。

### 8.2 主要障碍与解决方式

| 障碍 | 症状/证据 | 解决与结果 |
| --- | --- | --- |
| 自对弈目标不可学 | 10 ms≈11 次模拟、合法着法 347；目标熵恒 2.484、top1≈2.4%（[`DIAGNOSIS_2026-11-22.zh-CN.md`](DIAGNOSIS_2026-11-22.zh-CN.md)） | GPU 批量 MCTS + visits 预算 + root/top-k；一层全宽扫描 bootstrap；停止用固定弱教师蒸馏 |
| 固定 seed/对局不独立 | “200 局”其实是 2 局重放，假 +190 Elo（[`FINDINGS.md`](../../conclusions/FINDINGS.md) §6） | 每局换 seed/开局、颜色交替、独立开局集 |
| 热启动摧毁折叠 BN | 载入后 `model.train()` 用 batch 统计二次归一化，同一代 0.4075→0.7025；lr 2e-4 的旧结论作废（[`training/README.md`](../../training/README.md) §6） | `--freeze-bn`：训练时让 BN 留在 eval；重测学习率 |
| CUDA 与 CPU 前向不一致 | 注意力 QKV bias 未加、bias 下标 `idx/n` 用错；policy/value/score 最大差 1.505/1.07e-2/0.348（[`FINDINGS.md`](../../conclusions/FINDINGS.md) §12） | 修 `engine/src/nn_cuda_v5.cu`；真实特征对拍（非均匀随机数）；修后 5.2e-5/2.2e-6/1.0e-5（关 TF32） |
| 学习率过大 | b6c96 首跑三代 −53/−71/−78；b12 首代 lr1e-4 −40.1；但预测指标更好（[`RUN_3080_TRIAL.zh-CN.md`](RUN_3080_TRIAL.zh-CN.md)、[`B12C336_RUN`](B12C336_RUN.zh-CN.md)） | 热启动 lr 2e-5；短对照臂先测；BN 修复后重测 |
| 数据重复与复用错误 | 635,999 行只有 523,993 个不同棋盘（17.6% 跨代重复）；三代合训掉 23 Elo（[`FINDINGS.md`](../../conclusions/FINDINGS.md) §19） | 每代单向新语料、只训一次；去重/统计工具；避免 replay 混训 |
| val–loss 与棋力脱节 | 32 轮 vs 4 轮 val 不变但 +45；同一从零模型 ep19 比 ep48 +63；gen_001 lr 1e-4 预测更好但 −40（[`FINDINGS.md`](../../conclusions/FINDINGS.md) §3/§16.1） | loss 只用于拟合与挑快照候选；强度只认直接对局 |
| 容量/形状归因错误 | b10c128 首轮 60 遍导致 −62，被误归因于“容量无用”；ONNX 18.6M 却 6–0 击败榜首（[`B10C128_RECIPE`](B10C128_RECIPE.zh-CN.md)、[`NUMERITH_ONNX_MODEL`](NUMERITH_ONNX_MODEL.zh-CN.md)） | 做对照臂（遍数、局数、教师）；换 NBT+注意力；用真实对局选型 |
| 服务器/续训事故 | gen_007 只收到约 1/3 数据；重启后 4 个空代目录；checkpoint 与 CSV 不同步（[`FINDINGS.md`](../../conclusions/FINDINGS.md) §22.2/§22.5） | 分块每 64 局落盘、resume 校验 init/a_cond、systemd 恢复、按 checkpoint 续训；以进程命令行和日志头部核对配方 |
| 计数/同步 bug | 分片头 20 字节却按 64 扣、模式白名单不识别新版本、服务器排行榜旧代码 +2223 vs 本地 +2980（[`FINDINGS.md`](../../conclusions/FINDINGS.md) §22.2、[`training/README.md`](../../training/README.md)） | 按实际头部计数、读任意 `SYSELF<N>`、同步后同代码复算；修脚本 |
| 搜索宽度/首访 | 旧“强制首访 + 固定宽度”让 256 visits 平均深度 2.01；根宽度按请求预算被一次摊开（[`FINDINGS.md`](../../conclusions/FINDINGS.md) §8、[`ENGINE_ARCHITECTURE`](../ENGINE_ARCHITECTURE.zh-CN.md) §4） | 自对弈/判据：不强制首访、不截断；根渐进展宽；引擎仍有遗留，见 §10 |
| GPU 共享资源 | 同一张卡并发两个对局进程各慢约 10 倍；重编二进制不改变正在运行进程的映像 | 一个 CUDA 任务串行；改代码后重启进程；停实验前保留分块（[`FINDINGS.md`](../../conclusions/FINDINGS.md) §9.2、§21） |

---

## 9. 旁支路线

### 9.1 shuyi_prob（传统引擎，V0/V4/V4-E/V5）

- 独立于主线：概率领地估值 + 严格高低数字阵型协同，Negamax/Alpha-Beta/迭代加深/根
  top-K/对称性/置换表；解释与公式见 [`shuyi_prob/docs/MODES.zh-CN.md`](../../shuyi_prob/docs/MODES.zh-CN.md)
  与 [`DESIGN.zh-CN.md`](../../shuyi_prob/docs/DESIGN.zh-CN.md)。
- V4（严格高低阵型）对 `b4c32` 纯策略 argmax 38–1–1（300 ms/步，40 局），但对更强的
  `b6c96` 策略 argmax 0–1–9；V4 对 V0 20–0–1 一类结果只说明它强于 V0，不说明它强于
  神经网络。V5 在 2026-12-16 成为默认模式（提交 `2e139b6`、`0c2fbeb`）；V5 对 V4
  100 ms/步、40 局 37–0–3（V4 得分 0.075），300 ms/步、20 局 13–4–3（V4 得分 0.25）。
  证据：[`shuyi_prob/README.md`](../../shuyi_prob/README.md) 的实测摘要（历史快照）、
  [`shuyi_prob/docs/MODES.zh-CN.md`](../../shuyi_prob/docs/MODES.zh-CN.md) §4。
- 产品化：`shuyi_prob_engine.exe` 说协议 v2，界面「引擎 → 传统引擎」列出 V0/V4/V4-E/V5；
  1.7 发布包加入 `engine-prob.zip`（[`release/NOTES-1.7.md`](../../release/NOTES-1.7.md)）。

### 9.2 shuyi_nnue（模式码本 + PVS α-β）

- 思路来自 Rapfi 五子棋论文：把强网络蒸馏成每节点微秒级的局部模式码本评估器 + 深度优先
  α-β；利用数弈只读半径 1 十字的规则特点。设计与诊断见
  [`shuyi_nnue/docs/DESIGN.zh-CN.md`](../../shuyi_nnue/docs/DESIGN.zh-CN.md)、
  [`DIAGNOSIS.zh-CN.md`](../../shuyi_nnue/docs/DIAGNOSIS.zh-CN.md)。
- 历史快照（2026-12-13）：单线程约 301–313k nodes/s（depth 5、v2、笔记本）；1.57M 局面
  模型对 `mcts_nn` + b4c32 @512 visits 0 胜 5 负，说明仍落后于主线网络（分差见
  [`PLAN_TRAINING.zh-CN.md`](../../shuyi_nnue/docs/PLAN_TRAINING.zh-CN.md) §7.4）。后续
  v5/v6 空间主干、共享参数映射等提交在 `shuyi_nnue` 目录，未改变“独立 CPU 路线”的定位。
- 它也说协议 v2，可被训练/对局工具驱动，但不是主界面默认发现的引擎；快速命令与目录见
  [`shuyi_nnue/README.md`](../../shuyi_nnue/README.md)。

### 9.3 numerith_onnx（外部 ONNX 分数网络）

- `numerith_onnx/` 是一条独立的 ONNX 推理路线：外部 18.6M 参数 `tf3-b7c192nbt` 模型，
  score-only PUCT（`cpuct=0.25`，Q 为预期终局分/10），`capabilities` 报
  `engine=numerith_onnx`；模型没有 A 输入，A 只在外部做显示/终局比较。见
  [`numerith_onnx/README.md`](../../numerith_onnx/README.md)。
- 2026-12-01 早期 6 局基线 6–0 击败当时主线的 b10c128（当时 ONNX 只有 CPU EP，主线用
  CUDA；条件不同，只作信号）。主线追上后，[`MAINLINE_VS_ONNX_MATCHES`](MAINLINE_VS_ONNX_MATCHES.zh-CN.md)
  记录到 2026-12-14 主线 64v 17–2–1、128v 19–1–0（20 局 sanity check，不是 Elo 标定）。
- 主要局限：无批叶收集（CUDA 前进受 batch 1 限制）、无对称去重、模型无规则集输入、
  需要自备 ONNX Runtime（包内不含）。见该 README 的“Known limitations”。

---

## 10. 未决问题（截至 2026-12-17）

1. **读取时榜首与默认配置不完全等价**：`b8c768nbt3tf-uncertainty` 的 +4210 来自
   `runs/leaderboard/matches_512.csv`；它的 gain 试验在 `gen_002a/gen_003` 用的是
   `--uncertainty-weight`（见 [`training/search_value_trial.py`](../../training/search_value_trial.py)），
   而 `config/shuyi.cfg` 的 `search.uncertainty_weight=false`。因此“榜首模型”在不开
   误差加权的默认引擎里，实际强度不能直接由这个 Elo 推出；对外比较时要写明搜索配置。
2. **主引擎与自对弈的搜索形状未统一**：`engine/src/mcts.cpp` 的 `chooseUntried`
   仍保证每个候选先试一次；自对弈/判据工具用 `--no-forced-first` 配合
   `--root-k 0 --top-k 0` 才是“不强制首访 + 不截断”。主引擎的默认
   `search.utility=mixed`、`search.cpuct=0.25` 也与较新自对弈脚本的
   `winloss`/`cpuct=1.5` 不同。做对局时以进程命令行/配置文件为准，不能只看默认值。
3. **版本 9 的 search value 头未进入推理搜索**：`engine/src/nn_v5.cpp` 读入
   `searchValue` 后没有存入 `NnOutput`/参与搜索；实际使用的是 `searchError` 头。
   若要让搜索价值头影响落子，需要把它接进 MCTS/输出路径。
4. **A 的连续拟合与规则离散性**：见 §7.1。不要把 `A*=+0.743` 写成“规则应改成 A=0.75”；
   它表示连续预期目差为零的位置，而 0.5 与 0.75 在规则层完全等价。
5. **榜单生成方式的注意事项**：`runs/leaderboard/leaderboard.md` 头部有
   “历史榜（原表，评测条件未经复核）”的标记，而其中已经包含 2026-12-17 的 512 visits
   对局；这是 `training/leaderboard.py` 在找不到按规则分目录时回退到根表的显示文本
   （见 `training/leaderboard.py` 与 `training/evalconfig.py` 的 `board_directory`）。
   使用这张表的数字前，先确认其实际规则/A/visits 来源（`matches_512.csv.sources.json`）。
6. **`lineage.md` 只覆盖到 b4c128nbt gen_021**（2026-12-06 前后生成），不含 b12/b8；
   代际接续要看各 run 的 `generations.jsonl`/appendix。
7. **模型文件与工作树尺寸**：b8 权重约 104 MB，v9 额外 1,026 个参数；这些权重不在
   Git 中，发布和同步依赖外部产物。
8. **b8 的实际采样配方与脚本默认值不一致**：`training/oneway_step.sh` 默认开启两档
   （`--full-visits 800 --fast-visits 100 --full-prob 0.25`），但 b8 两个 run 的自对弈
   日志和台账都约为 83–86 行/局（例如 64 局约 5300–5500 条 positions、6000 局约
   52.3–52.6 万行），接近每步全写，而不是两档的约 9–10 行/局。单靠
   `generations.jsonl` 里的 `visits: 256` 判断不出是否用了两档。重建或继续训练前，
   应核对当时进程的命令行；现有记录更支持 b8 用的是每步全写的 256 visits 配方。

---

## 11. 证据索引与复现

| 想看什么 | 看哪里 |
| --- | --- |
| 全部对局与 Elo 排名 | [`runs/leaderboard/leaderboard.md`](../../runs/leaderboard/leaderboard.md)、`matches_<visits>.csv`、`matches_512.csv.sources.json`（本地） |
| 每一代的模型/分数/Elo | 各 run 的 `generations.jsonl`、`manifest.json`、`arena_vs_parent.json`（本地） |
| 用对局测出的结论与原始路径 | [`conclusions/FINDINGS.md`](../../conclusions/FINDINGS.md)（按时间追加）、[`SYNC.md`](../../conclusions/SYNC.md)（2026-12-09 快照校验） |
| 训练原则、配方、改进记录 | [`training/README.md`](../../training/README.md)（尤其 §3.5、§4、§6） |
| 规则与 A 值数学 | [`docs/RULES.zh-CN.md`](../RULES.zh-CN.md)、[`A_VALUE_ANALYSIS.zh-CN.md`](../A_VALUE_ANALYSIS.zh-CN.md) |
| 评测方法与置信区间 | [`ELO_METHODOLOGY.zh-CN.md`](../ELO_METHODOLOGY.zh-CN.md) |
| 网络格式与实现 | [`engine/src/nn_v5.cpp`](../../engine/src/nn_v5.cpp)、[`training/arch_nbtft.py`](../../training/arch_nbtft.py)、[`training/tests/test_arch_nbtft.py`](../../training/tests/test_arch_nbtft.py)、[`docs/MODELS.zh-CN.md`](../MODELS.zh-CN.md) |
| 搜索实现与 MCTS | [`engine/src/mcts.cpp`](../../engine/src/mcts.cpp)、[`ENGINE_ARCHITECTURE.zh-CN.md`](../ENGINE_ARCHITECTURE.zh-CN.md)、[`protocol/ENGINE_PROTOCOL.md`](../../protocol/ENGINE_PROTOCOL.md) |
| 自对弈与判据工具 | [`tools/selfplay/selfplay_gpu.cpp`](../../tools/selfplay/selfplay_gpu.cpp)、[`training/oneway_step.sh`](../../training/oneway_step.sh)、[`training/evalconfig.py`](../../training/evalconfig.py) |
| 历次运行报告 | [`docs/reports/`](.) 下的 `SRV1_RUN`、`RUN_20261125C/26A/27A`、`B10C128_*`、`B12C336_RUN`、`WIDE_NBTFT_ARCHITECTURE`、`MAINLINE_VS_ONNX_MATCHES` 等 |
| 旁支 | [`shuyi_prob/README.md`](../../shuyi_prob/README.md)、[`shuyi_nnue/README.md`](../../shuyi_nnue/README.md)、[`numerith_onnx/README.md`](../../numerith_onnx/README.md) |
| 发布与模型分发 | [`release/build_packages.py`](../../release/build_packages.py)、[`release/NOTES-*.md`](../../release/) |

**可复现的基本命令**（在仓库根）：

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
ctest --test-dir build --output-on-failure
python training/leaderboard.py --legacy        # 旧根表；按规则/A 分的表用对应参数
python training/leaderboard.py --visits 512    # 具体作用域以本地目录/来源账本为准
```

上面命令生成的是本地可重算的榜单；若目录里缺少按 `(ruleset, komi)` 分的表，
`leaderboard.py` 会回退到历史根表并打印警告（这是 §10 第 5 条所说的情况）。

---

## 附录 A：tf2-b4c128nbt 逐代记录

数据来自本地两个 run 的 `generations.jsonl`（`gen_022`/`gen_025` 的分数来自同目录
`arena_vs_parent.log`）；每代对父代 400 局 @512 visits，Elo 是该场直接换算
（约 `173.7 × ln(p/(1-p))`，不是榜单联合拟合值）。`gen_012` 只有自对弈日志，没有模型。
模型列只写 s/d 后缀，完整前缀是 `tf2-b4c128nbt-`。

| 代 | 模型（s-d） | score_a | 对父代 Elo |
| --- | --- | ---: | ---: |
| gen_003 | `s519559-d6858364` | 0.6200 | +85.0 |
| gen_004 | `s525503-d7258413` | 0.5275 | +19.1 |
| gen_005 | `s531447-d7658462` | 0.5850 | +59.6 |
| gen_006 | `s537391-d8058496` | 0.5300 | +20.9 |
| gen_007 | `s543335-d8458516` | 0.5175 | +12.2 |
| gen_008 | `s549279-d8858527` | 0.4675 | −22.6 |
| gen_009 | `s550851-d9070198` | 0.6725 | +125.0 |
| gen_010 | `s552427-d9282430` | 0.4725 | −19.1 |
| gen_011 | `s555399-d9682450` | 0.5625 | +43.7 |
| gen_013 | `s599979-d10082471` | 0.5550 | +38.4 |
| gen_014 | `s623755-d10482516` | 0.5375 | +26.1 |
| gen_015 | `s647531-d10882563` | 0.5250 | +17.4 |
| gen_016 | `s671307-d11282604` | 0.5375 | +26.1 |
| gen_017 | `s696491-d11706593` | 0.5775 | +54.3 |
| gen_018 | `s721707-d12131068` | 0.5550 | +38.4 |
| gen_019 | `s746923-d12555489` | 0.5350 | +24.4 |
| gen_020 | `s800459-d13456780` | 0.5125 | +8.7 |
| gen_021 | `s825675-d13881003` | 0.5375 | +26.1 |
| gen_022 | `s850859-d14305071` | 0.5225 | +15.6 |
| gen_023 | `s876043-d14729109` | 0.4825 | −12.2 |
| gen_024 | `s901259-d15153469` | 0.5250 | +17.4 |
| gen_025 | `s926475-d15577601` | 0.5175 | +12.2 |

注：`gen_022` 及之前部分模型的 Elo 是用**有偏 CUDA 前向**判出的；`gen_024` 起是修复
bias 后的评估器。这条边界见 [`FINDINGS.md`](../../conclusions/FINDINGS.md) §12–§13。
证据目录：[`runs/training/tf2-b4c128nbt-nopass-20261202/`](../../runs/training/tf2-b4c128nbt-nopass-20261202/)
、[`tf2-b4c128nbt-nopass-20261204/`](../../runs/training/tf2-b4c128nbt-nopass-20261204/)。

## 附录 B：tf2-b12c336nbt2 逐代记录

每代对父代 400 局 @512 visits。`gen_000`/`gen_001` 的命名曾有历史修正（`gen_000`
最初写作 `s56688-d636064`，后按累计口径改为 `s983163-d16213665`）；`gen_001` 有两条
同数据训练臂：主线 16 轮 lr 2e-5（`s1027243`，+88.7，384 局）与反面臂 24 轮 lr 1e-4
（`s1030395`，−40.1）。完整前缀是 `tf2-b12c336nbt2-`。

| 代 | 主线模型（s-d） | score_a | 对父代 Elo | 备注 |
| --- | --- | ---: | ---: | --- |
| gen_000 | `s983163-d16213665` | 0.4275 | −50.7 | 从零 48 轮；ep19 比它 +63.2 |
| gen_001 | `s1027243-d17273319` | 0.6250 | +88.7 | 384 局；lr 2e-5×16 |
| gen_002 | `s1033547-d17485355` | 0.5725 | +50.7 | 加宽探索（temp-moves 24、noise 0.35） |
| gen_003 | `s1039851-d17697474` | 0.5225 | +15.6 | |
| gen_004 | `s1042299-d17779657` | 0.4650 | −24.4 | 两档搜索 8000 局@800/100 |
| gen_005 | `s1051739-d18097645` | 0.5175 | +12.2 | 6000 局/代起 |
| gen_006 | `s1061179-d18415452` | 0.5150 | +10.4 | |
| gen_007 | `s1064395-d18523680` | 0.4775 | −15.6 | 只收到约 1/3 数据 |
| gen_008 | `s1065211-d18550704` | 0.5175 | +12.2 | 512 局恢复 |
| gen_009 | `s1074651-d18868648` | 0.5550 | +38.4 | 树复用修复后；评测逐手清树 |
| gen_010 | `s1084107-d19186842` | 0.5450 | +31.4 | |
| gen_011 | `s1093547-d19504662` | 0.5575 | +40.1 | |
| gen_012 | `s1103003-d19822741` | 0.5325 | +22.6 | |
| gen_013 | `s1112427-d20140049` | 0.5075 | +5.2 | |
| gen_014 | `s1121867-d20457716` | 0.5175 | +12.2 | |
| gen_015 | `s1131307-d20775609` | 0.4725 | −19.1 | |
| gen_016 | `s1140763-d21093648` | 0.5150 | +10.4 | |
| gen_017 | `s1150203-d21411597` | 0.5050 | +3.5 | |
| gen_018 | `s1165979-d21943405` | 0.5175 | +12.2 | 起启用错着分支与精确残局（部分生效） |
| gen_019 | `s1181419-d22463501` | 0.5225 | +15.6 | |
| gen_020 | `s1196955-d22986006` | 0.5425 | +29.6 | |
| gen_021 | `s1212587-d23511651` | 0.5325 | +22.6 | |
| gen_022 | `s1228315-d24040904` | 0.5650 | +45.4 | |
| gen_023 | `s1243883-d24565500` | 0.5175 | +12.2 | 读取时榜该家族最高 +4100 |
| gen_024 | `s1259387-d25087317` | 0.4925 | −5.2 | |
| gen_025 | `s1274971-d25612554` | 0.4850 | −10.4 | |
| gen_026 | `s1290507-d26135714` | 0.5025 | +1.7 | |
| gen_027 | `s1305915-d26655106` | 0.5050 | +3.5 | |
| gen_028 | `s1321483-d27179457` | 0.5100 | +6.9 | 被 plan A/B 用作 teacher |

证据：[`runs/training/tf2-b12c336nbt2-nopass-20261208/generations.jsonl`](../../runs/training/tf2-b12c336nbt2-nopass-20261208/generations.jsonl)
与 [`FINDINGS.md`](../../conclusions/FINDINGS.md) §14–§22。

## 附录 C：宽架构代际记录（2026-12-15 → 2026-12-17）

| 代 | 模型 | score_a / 比分 | 对父代 Elo | 备注 |
| --- | --- | ---: | ---: | --- |
| tf3-gen_029 | `tf3-b15c512nbt2-s1337051-d27703703` | 0.4425 | −40.1 | 方案 A，25.2M，冷启动（教师 gen_028） |
| b8-gen_000 | `b8c768nbt3tf-s1337051-d27703703` | 0.4125 | −61.4 | 方案 B，约 26.08M，冷启动（同一教师语料；实际 320/400 局） |
| b8-gen_001 | `b8c768nbt3tf-s1352603-d28226716` | 0.5975 | +68.6 | 同架构热启动（239–161） |
| b8-gen_002 | `b8c768nbt3tf-s1368251-d28752726` | 0.5350 | +24.4 | 同架构热启动（214–186） |
| b8-gen_002a | `b8c768nbt3tf-uncertainty-s1368251-d28752726` | 216–184 | +28 | 版本 9；开 uncertainty 加权，对 gen_002 |
| b8-gen_003 | `b8c768nbt3tf-uncertainty-s1383787-d29276271` | 0.5775 | +54.3 | 版本 9；对 gen_002a（231–169），读取时榜首 |

证据：[`runs/training/tf3-b15c512nbt2-nopass-20261208/generations.jsonl`](../../runs/training/tf3-b15c512nbt2-nopass-20261208/generations.jsonl)、
[`runs/training/b8c768nbt3tf-nopass-20261215/generations.jsonl`](../../runs/training/b8c768nbt3tf-nopass-20261215/generations.jsonl)、
[`runs/training/b8c768nbt3tf-uncertainty-nopass-20261215/generations.jsonl`](../../runs/training/b8c768nbt3tf-uncertainty-nopass-20261215/generations.jsonl)、
[`runs/training/b8c768nbt3tf-nopass-20261215/gen_002a/arena_vs_gen_002.json`](../../runs/training/b8c768nbt3tf-nopass-20261215/gen_002a/arena_vs_gen_002.json)。
