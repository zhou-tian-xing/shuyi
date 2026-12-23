# 数弈：模型、搜索与结论演进日志

本文按日期从早到晚排列，新条目加在文末。每个日期条目只记录该日期发生或测得的事；
后来的重测、回退、参数调整和结论更新另起条目，不回改旧条目。条目中的 Elo、排名、
默认值、配方和已知边界只属于该条日期。

## 2026-11-22

- **b2c16 / onehour**：2 个残差块 × 16 通道，约 1.3 万参数；30 ms/手平均只做约 11 次模拟，
  合法着法约 347。value 在降但强度不单调，20 局晋升门的噪声很大。
  证据：[`ONE_HOUR_RUN.zh-CN.md`](ONE_HOUR_RUN.zh-CN.md)。
- **b10c128 三小时（classic）**：固定 b2c16 当教师，策略目标熵恒 2.484、top1≈2.4%；
  结论是“目标不可学”，不是容量不足，固定弱教师蒸馏路线被否定。
  证据：[`B10C128_3H_RUN.zh-CN.md`](B10C128_3H_RUN.zh-CN.md)、
  [`DIAGNOSIS_2026-11-22.zh-CN.md`](DIAGNOSIS_2026-11-22.zh-CN.md)。
- **v3fix**：修 37 平面特征布局；把 10 ms MCTS 教师换成 GPU 批量的一层全宽扫描后，
  同网络、同特征的学生胜率 0.308→0.667，确认瓶颈在目标而不在网络。
  证据：[`V3FIX_RUN.zh-CN.md`](V3FIX_RUN.zh-CN.md)。
- **srv1**：b4c32、7 代全 GPU 自对弈+训练；gen1 对 gen0 0.988、gen2 对 gen1 0.838，
  之后平台；komi=-5 让六成对局开局即定色，公平值实测约 −0.3，默认因此改为 −0.5。
  val 指标下降但胜率不涨，确立“强度只认对局”。
  证据：[`SRV1_RUN.zh-CN.md`](SRV1_RUN.zh-CN.md)、
  [`training/README.md`](../../training/README.md) §6。
- **A 值标定（classic）**：srv1 的 b4c32，512 visits、160 局，komi 0 红胜 52.4%，
  komi −5 红胜 10.9%，平衡点约 −0.3。
  证据：[`SRV1_RUN.zh-CN.md`](SRV1_RUN.zh-CN.md)。
- **搜索预算**：把 10 ms/手的时间预算改为批量 GPU MCTS + visits 预算，并用
  `root_k`/`top_k` 控制宽度。证据：
  [`DIAGNOSIS_2026-11-22.zh-CN.md`](DIAGNOSIS_2026-11-22.zh-CN.md)。
- **测量独立**：固定 `search.seed` 会把“200 局”变成同一局重放，产生约 +190 Elo 的
  假信号；之后每局换种子/开局并颜色交替。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §6。

## 2026-11-23

- **阻挡规则与首跑**：加入 blocking；b4c32 的阻挡链 gen3 对 gen2 0.912，池内 Elo 继续
  向上，但逐代增益递减。证据：[`PLAN_BLOCK_RULE.zh-CN.md`](../plans/PLAN_BLOCK_RULE.zh-CN.md)、
  [`training/README.md`](../../training/README.md) §8。
- **阻挡规则的 A 标定**：b4c32 gen_005，阻挡规则，192 visits，每个 komi 240 局；
  A=0 红方得分 0.344，拟合 A* = +1.26（SE 0.22）。整数 A 下有 9–11% 和棋，非整数 A
  在规则上排除和棋。证据：[`training/README.md`](../../training/README.md) §8。
- **A 成为网络输入（v4）**：`SHUYINN4` 的 24 维全局量加入 `A/10` 与 `|A|/10`，价值目标
  按终局分重算；v3→v4 热启动的 gen0 对原模型 0.675（120 局 @3000，约 +128 Elo），
  但同一批权重在低 visits 的池内 Elo 没有稳定爬升。证据：
  [`training/README.md`](../../training/README.md) §6 的 2026-11-23/24 记录。
- **搜索基础设施**：去掉会制造假 100% 胜率的隐藏树大小上限（3.5 万 visits 时未终局叶子
  曾被当终局）；对称轨道共享访问；根宽度由访问预算决定。证据：
  [`ENGINE_ARCHITECTURE.zh-CN.md`](../ENGINE_ARCHITECTURE.zh-CN.md) §4、
  [`../../engine/README.md`](../../engine/README.md)。

## 2026-11-24

- **nopass 成为默认规则**：落子限制同 blocking，无合法着法立即终局；实测只有约
  0.3–0.5% 的局会在 54 手前结束，阻挡模型可直接用于 nopass。
  证据：[`RULES.zh-CN.md`](../RULES.zh-CN.md) §7、[`training/README.md`](../../training/README.md) §6。
- **A 离散档位与 score head 接入**：A 以离散档位参与训练，终局分标签按实际 A 重算；
  分数头接入训练目标。证据：[`training/README.md`](../../training/README.md) §6。
- **nopass 的 A 标定**：A-blind 的 v3 `b4c32-s34760` 在 nopass、64 visits 下，每个 A 点
  150–200 局，拟合 A* = +0.55 ± 0.17；换成看得见 A 的 v4 `b6c96-s13520` 后变成
  −0.18，说明模型会按 A 调整着法，标定必须用 A-blind 模型。
  证据：[`RULES.zh-CN.md`](../RULES.zh-CN.md) §4.4。
- **b6c96 首跑**：b6c96-nopass 起步 5 代，每代都强于上一代（0.917 / 0.642 / 0.808 /
  0.725，120 局 @1024 visits），池内 Elo 从 −401 升到 +321；每代 700 局、1024 visits。
  证据：[`../../runs/training/b6c96-nopass-20261124/`](../../runs/training/b6c96-nopass-20261124/)。
- **终局精确求解**：终局节点按精确值回传（MCTS-Solver）；已证明节点不再被网络评估
  覆盖，证明值与网络估计分开，未解出时界面显示 `--`。证据：
  [`ENGINE_ARCHITECTURE.zh-CN.md`](../ENGINE_ARCHITECTURE.zh-CN.md) §3。

## 2026-11-25

- **nopass 的 A 再标定**：`b6c96-s179866`，nopass，1024 visits，A=0/0.5/1 各 200 局，
  A* = +0.48，95% 区间 [+0.30, +0.67]。
  证据：[`A_VALUE_ANALYSIS.zh-CN.md`](../A_VALUE_ANALYSIS.zh-CN.md) 末节。
- **A 的规则层事实**：`P` 是整数且所有 `P∈[-73,73]` 可达，共 147 个值；胜负只看
  `sign(P+A)`，所以同一开区间 `(k,k+1)` 内的 A 对每一局等价（例如 0.5 与 0.75），
  整数 A 才会出现 `T=0` 的和棋。连续目差拟合得到的平衡点不是新的规则档位。
  证据：[`RULES.zh-CN.md`](../RULES.zh-CN.md) §4.4、
  [`A_VALUE_ANALYSIS.zh-CN.md`](../A_VALUE_ANALYSIS.zh-CN.md)。
- **旧的阻塞式证明器**：`proveBestMoves` 开始同步求解搜索喜欢的根着法，把已解出的
  子节点标成 `proven`；它后来只保留为实验选项，2026-12-18 起默认关闭。
  证据：[`ENGINE_ARCHITECTURE.zh-CN.md`](../ENGINE_ARCHITECTURE.zh-CN.md) §10.1。

## 2026-11-27

- **512 visits 第二张榜**：64 visits 的排序可以粗用但顶端不可靠；同一模型从 64 增到
  512 visits 时，绝对分中位可移动约 +220，报数必须带预算；同时修了排行榜在断开图上
  计算 Elo 的错误。证据：[`LADDER_512.zh-CN.md`](LADDER_512.zh-CN.md)、
  [`ELO_METHODOLOGY.zh-CN.md`](../ELO_METHODOLOGY.zh-CN.md)。

## 2026-11-29

- **容量归因纠正**：b10c128 同窗口 60 遍得 −62 Elo、28 遍得 +9 Elo，差 71 Elo；真正的
  悬崖在 8 遍→28 遍。之前“容量不是瓶颈”的结论被 60 遍设置污染，容量在正确配方下
  可以换到棋力。证据：[`B10C128_RECIPE.zh-CN.md`](B10C128_RECIPE.zh-CN.md)。
- **b6c96 追平 b10c128**：b6c96 用 9 小时走到 485 万局面，对 random 最好 +3033；
  b10c128 第三轮最好 +3051，相差 18 Elo、95% 区间重叠；b6c96 局面吞吐是 b10c128 的
  约 1.85 倍。证据：[`RUN_B6C96_20261129.zh-CN.md`](RUN_B6C96_20261129.zh-CN.md)。

## 2026-12-01

- **学习率过大**：3080 试跑 3 代分别掉 53/71/78 Elo；把 8 遍→28 遍和 lr 2e-4→2e-5
  分开做对照后，问题是学习率，不是数据量；训练前先用 `preflight.py` 做小对照。
  证据：[`RUN_3080_TRIAL.zh-CN.md`](RUN_3080_TRIAL.zh-CN.md)。
- **外部 ONNX 模型的冲击**：18.6M 参数的 `tf3-b7c192nbt` 带分差头与 score PUCT；
  64 visits 和 1000 ms 两组各 6 局、6–0 击败当时 b10c128 的榜首，推翻“容量不是瓶颈”
  的旧结论，转向 NBT+注意力、KataGo 风格形状。证据：
  [`NUMERITH_ONNX_MODEL.zh-CN.md`](NUMERITH_ONNX_MODEL.zh-CN.md)、
  [`MAINLINE_VS_ONNX_MATCHES.zh-CN.md`](MAINLINE_VS_ONNX_MATCHES.zh-CN.md)。
- **训练栈开始替换为 KataGo（第一步）**：`training/katago/` 引入 KataGo 的 `train.py`、`shuffle.py`
  和训练包，只改棋盘/动作/特征/损失下标四处“游戏形状”；后续移植的清单见
  [`KATAGO_PORT.zh-CN.md`](../plans/KATAGO_PORT.zh-CN.md)。

## 2026-12-02

- **b4c128nbt 换代**：4 个瓶颈卷积块 + 2 个注意力块交替，主通道 256、瓶颈 128；价值出口
  改为 128 通道 × 5 路池化；全局量在输入层和每个注意力块注入。约 2.84M 参数、49 层、
  225M MAC，族名 `tf2-b4c128nbt-...`，仍用 `SHUYINN5` 头。
  证据：[`ARCH_V5_SPEC.zh-CN.md`](ARCH_V5_SPEC.zh-CN.md)、
  [`training/arch_nbtft.py`](../../training/arch_nbtft.py)、
  [`engine/src/nn_v5.cpp`](../../engine/src/nn_v5.cpp)。
- **动机与启动方式**：直接动机是外部 18.6M 模型用注意力+瓶颈卷积击败 b10c128；历史语料
  已丢失，所以先由旧模型的蒸馏数据 bootstrap，再自对弈。每代 4000 局 × 256 visits、
  32 epochs、lr 2e-5→2e-6，数据为上一代 + 本代，约 21 万局面/代。
  证据：[`training/README.md`](../../training/README.md) §6 的 2026-12-02 记录。

## 2026-12-03

- **热启动毁掉折叠 BatchNorm**：`model.train()` 用 batch 统计再次归一化，覆盖了导出时
  折叠进权重的 running stats；同一代、同一数据只加 `--freeze-bn`，对局从 0.4075 变
  0.7025（400 局 @512）。此前“lr 2e-4 必掉、只能用 2e-5”的结论随之作废。
  证据：[`training/README.md`](../../training/README.md) §6 的 2026-12-03 记录。
- **b4c128 首夜**：gen_003–008 对父代分别 +85.0、+19.1、+59.6、+20.9、+12.2、
  −22.6（每代 400 局 @512；这时的 Elo 仍是在有偏 CUDA 前向上量的）。
  证据：[`../../runs/training/tf2-b4c128nbt-nopass-20261202/`](../../runs/training/tf2-b4c128nbt-nopass-20261202/)。

## 2026-12-04

- **价值池化简化**：value 头从多路池化改成均值池化，模型格式升到版本 6；约 84% 的
  子节点价值抖动来自多余池化。gen_009 对父代 +125，但同热启动的 v5 对照也有 +93，
  新头本身只证出约 +17（σ 内），主要收益是补齐欠训练；不能当作“新头已证明更强”。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §3/§15、提交 `e4d7f13`。
- **b4c128 同日后续**：gen_010 −19.1、gen_011 +43.7（对父代，400 局 @512）。
  证据：[`../../runs/training/tf2-b4c128nbt-nopass-20261204/`](../../runs/training/tf2-b4c128nbt-nopass-20261204/)。

## 2026-12-05

- **强制首访与宽度截断（搜索形状修复）**：旧搜索给未试走法 `1e9+prior`，根/内部按固定
  个数截断（根 32、内部 16），256 visits 的访问加权平均深度只有 2.01、最大 11；
  改成不强制首访、不截断后深度 2.96、最大 17。同模型 256 visits 新搜索以 350:50
  （+338 Elo）胜旧搜索；随后 gen_017 +54.3、gen_018 +38.4。按先验质量剪枝（保留累计
  先验 95%）对全宽没有优势（400 局 203:197，噪声内）。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §8。
- **边界**：这组新搜索形状主要落在自对弈/`--mode match`；主引擎
  `engine/src/mcts.cpp` 当时仍保留 `chooseUntried` 强制首访，默认 utility/cpuct 也与
  自对弈脚本不同，不能把自对弈结果当成主引擎默认配置的结果。
  证据：[`engine/src/mcts.cpp`](../../engine/src/mcts.cpp)、[`config/shuyi.cfg`](../../config/shuyi.cfg)。
- **A=0.5 与 A=1.0**：同一模型各 400 局 @512，红方得分 0.410 对 0.555；A=1.0 有
  24.5% 和棋；0.5→1.0 的变化几乎全是 `P(raw=−1)` 的规则翻转。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §9.3。
- **cpuct、宽度与预算**：cpuct 0.25 对 1.5 为 241:159（约 +72 Elo），0.75–10 深度
  平坦；128 visits × 8000 局的对照里，16 轮 +12、32 轮 +38.4，瓶颈在训练侧。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §9.1/§9.4。
- **效用函数与界面选点**：100 局级对照里 winloss > mixed > score，量级测不准；
  界面选点原来按 Wilson 95% 下界而非引擎落子的访问数排序，130/130 个分歧点都选了
  更少访问、更高下界的点；修复后选点、悬停主变与引擎同规则。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §4/§10、提交 `c0f4b07`。
- **b4c128 逐代**：gen_013–019 对父代 +38.4、+26.1、+17.4、+26.1、+54.3、+38.4、
  +24.4。证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §8/§11。

## 2026-12-06

- **mixed 配方在新搜索上到顶**：自对弈用新搜索，但判据仍用默认 cpuct=1.5；gen_020
  +8.7、gen_021 +26.1、gen_023 −12.2，链条开始回退。换成 winloss 自对弈后，其子代与
  mixed 子代直接对局为 195:205（−5.7，噪声内），换效用没有让链条重新上涨；400 局
  判据在 ±17.4 Elo 内分不清单代小差异，后续比较需要更多局。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §11。

## 2026-12-07

- **CUDA 注意力块偏差 bug**：QKV 的 bias 没有加上；`biasActKernel` 用卷积的 `idx/n`
  下标给 token-major 缓冲区加偏置。真实局面上 CPU/CUDA 的 policy logits 差 1.505、
  value 差 1.07e-2、score 差 0.348；修复后（关闭 TF32）分别降到 5.2e-5、2.2e-6、
  1.0e-5。此前所有 CUDA 评出的 Elo 都在有偏评估器上量，gen_023 与 gen_024 之间因此
  存在评估器边界。证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §12–§13。
- **b4c128 修复前后**：gen_022 +15.6、gen_024 +17.4（gen_024 起用修复后的评估器）。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §13。
- **分析预算语义**：`analyze N` / `set_visits` 指根节点累计访问数，不是本次新增；
  `report` 只发布已有树、不花访问；自动分析沿主干复用树。
  证据：[`ENGINE_PROTOCOL.md`](../../protocol/ENGINE_PROTOCOL.md)、
  [`ui/README.md`](../../ui/README.md)。

## 2026-12-08

- **b4c128 末代**：gen_025 +12.2，模型 `s926475` 成为这条链的末代。证据：
  [`../../runs/training/tf2-b4c128nbt-nopass-20261204/`](../../runs/training/tf2-b4c128nbt-nopass-20261204/)。
- **b12c336nbt2 换代**：12 块、336 通道、bottleneck 168、8 头注意力；
  `nbt2 nbt2 nbt2 tf` 重复 3 次，8.78M 参数、约 35.1 MB，`SHUYINN5` 版本 6。
  证据：[`B12C336_RUN.zh-CN.md`](B12C336_RUN.zh-CN.md)、
  [`training/arch_nbtft.py`](../../training/arch_nbtft.py)、
  [`engine/src/nn_v5.cpp`](../../engine/src/nn_v5.cpp)。
- **从零冷启动的第一代**：没有父权重，训练器在 3080 上从零跑；数据仍由旧链强模型作
  teacher 生成。gen_000 计划 96 轮，48 轮时 val−loss 从 19 轮的 1.7935 回升到 1.88，
  明确过拟合；48 轮模型对 gen_025 为 −50.7 Elo，而 19 轮模型对 48 轮模型为 +63.2，
  `val` 最优点在这个场景有意义。证据：
  [`FINDINGS.md`](../../conclusions/FINDINGS.md) §14–§16。

## 2026-12-09

- **单向循环确立**：每代由上一代模型采 4000 局 × 256 visits（约 211k 局面），只拿这一份
  热启动训练，不再 replay 旧语料；实现见
  [`training/oneway_step.sh`](../../training/oneway_step.sh)。
- **训练幅度的对照**：同一语料，gen_001 主线 16 轮 lr 2e-5 为 +88.7（384 局中断），
  反面 24 轮 lr 1e-4 为 −40.1；后者预测指标更好（policy CE 1.909→1.809、
  value MSE 0.180→0.081）却更弱，原因是策略被锐化、把 256 visits 的高方差搜索值记得
  太死。证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §16。
- **探索加宽**：gen_002 用 `--temp-moves 24`、`--noise 0.35`，对父代 +50.7；目标熵
  1.3858→1.5696、support 21.7→29.3，子代校准反而变好；“更尖”不是目标，“尖且准”
  才是。gen_003 +15.6。证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §17。
- **预算的收益**：同一模型 512 visits 比 256 visits 强 137 Elo；这条测量后来成为
  “报 Elo 必须带 visits”的依据。证据：
  [`FINDINGS.md`](../../conclusions/FINDINGS.md) §18。

## 2026-12-10

- **A 值的连续公平点**：`tf2-b12c336nbt2-s1039851`，512 visits，A=0/0.5/1 各 100 局；
  目差拟合 A* = +0.743 ± 0.198，胜率拟合 +0.815 ± 0.696；连续预期目差为零的位置约
  +0.74，这不是规则层新档位（0.5 与 0.75 在规则上等价）。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §20。
- **重复语料与合训**：三代语料合训在同样训练步数下掉 23 Elo；635,999 行只有
  523,993 个不同棋盘，跨代重复率 17.6%。从这条起每代只训一次新语料。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §19。
- **两档自对弈**：仿 KataGo playout cap randomization，25% 局面 800 visits 写入、
  75% 局面 100 visits 只走棋不写，定局后进一步降比例；2.5% 走非常规分支并使下一局面
  满算。实测约 0.438 局/秒、9–10 行/局，代价是一代更贵。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §21。
- **两档第一次落地的事故**：gen_004 的命令行既没有两档开关又带着 `--visits 800`，
  实际跑成每步 800 visits、每个局面都写；7.1 小时才发现，事后改为核对进程命令行与
  日志头部。证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §21。
- **树复用 + maxVisits**：`Tree::promote` 保留子树统计，根累计访问受 `maxVisits`
  限制；策略目标是根累计访问分布，提根后重新扰动先验。第一版把节点计数清零的 bug
  后来在 gen_009 修复。证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §21.1/§22.5。
- **b12 该日的代**：gen_004 用两档搜索 8000 局 @800/100（见
  [`B12C336_RUN`](B12C336_RUN.zh-CN.md)），对父代 −24.4。
  证据：[`../../runs/training/tf2-b12c336nbt2-nopass-20261208/generations.jsonl`](../../runs/training/tf2-b12c336nbt2-nopass-20261208/generations.jsonl)。

## 2026-12-11

- **b12 连续几代**：gen_005 +12.2、gen_006 +10.4、gen_007 −15.6、gen_008 +12.2；
  gen_007 只收到约 1/3 的计划数据。证据：
  [`../../runs/training/tf2-b12c336nbt2-nopass-20261208/`](../../runs/training/tf2-b12c336nbt2-nopass-20261208/)。
- **服务器恢复与计数修正**：重启后出现 4 个空代目录；checkpoint 与 CSV 不同步，
  分片头按实际 20 字节计而不是按 64 字节扣；把每 64 局落一个分块、resume 时校验
  `init/a_cond`、恢复脚本按 checkpoint 续训。证据：
  [`FINDINGS.md`](../../conclusions/FINDINGS.md) §22.2/§22.5。
- **树复用修复与 gen_009**：gen_009 保留节点计数、提根后重算根先验并补足根宽度，
  评测逐手清树/关噪声；gen_009 对父代 +38.4，随后 gen_010 +31.4、gen_011 +40.1。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §21.1/§22.5–§22.6。
- **与外部 ONNX 的对局**：b12 gen_010 在 64v64 对 ONNX 14–4–2（0.800）、1000 ms
  11–6–3（0.700）；这是固定 20 局的 sanity check，不是 Elo 标定。证据：
  [`MAINLINE_VS_ONNX_MATCHES.zh-CN.md`](MAINLINE_VS_ONNX_MATCHES.zh-CN.md)。

## 2026-12-12

- **独立错着分支与精确残局**：从 gen_018 起，自对弈主线每手以 2.5% 概率走一个访问数
  低于最高值的候选，分支内继续使用固定 visits，并写入独立的分支样本；分支点和之前
  的局面沿用主线终局。剩余至多 5 子时尝试精确解，成功则用最优着法作策略标签；求解
  预算每段 4096 节点，失败则退回常规搜索。
  证据：[`FINDINGS.md`](../../conclusions/FINDINGS.md) §22.9。
- **b12 逐代**：gen_012 +22.6、gen_013 +5.2、gen_014 +12.2、gen_015 −19.1、
  gen_016 +10.4、gen_017 +3.5。
  证据：[`../../runs/training/tf2-b12c336nbt2-nopass-20261208/gen_012/`](../../runs/training/tf2-b12c336nbt2-nopass-20261208/)。

## 2026-12-13

- **NNUE 旁支**：单线程约 301–313k nodes/s（depth 5、v2、笔记本）；1.57M 局面模型对
  `mcts_nn` + b4c32 @512 visits 为 0 胜 5 负，仍落后于主线的神经网络路线。
  证据：[`shuyi_nnue/docs/PLAN_TRAINING.zh-CN.md`](../../shuyi_nnue/docs/PLAN_TRAINING.zh-CN.md) §7.4、
  [`shuyi_nnue/docs/DESIGN.zh-CN.md`](../../shuyi_nnue/docs/DESIGN.zh-CN.md)。
- **b12 逐代**：gen_018 +12.2、gen_019 +15.6、gen_020 +29.6、gen_021 +22.6。
  证据：[`../../runs/training/tf2-b12c336nbt2-nopass-20261208/`](../../runs/training/tf2-b12c336nbt2-nopass-20261208/)。
- **与 ONNX 的对局**：b12 gen_019 在 64v64 为 15–0–5（0.750），1000 ms 为
  16–4–0（0.900）。证据：[`MAINLINE_VS_ONNX_MATCHES.zh-CN.md`](MAINLINE_VS_ONNX_MATCHES.zh-CN.md)。

## 2026-12-14

- **shuyi_prob 产品线**：传统引擎以独立的概率领地估值 + 严格高低数字阵型协同接入
  V0 / V4 / V4-E，并支持协议与流式深度输出。V4（严格阵型协同）对 b4c32 纯策略
  argmax 38–1–1（300 ms/步，40 局），但对 b6c96 纯策略 argmax 0–1–9；它强于 V0
  不等于强于主线网络。证据：[`shuyi_prob/docs/MODES.zh-CN.md`](../../shuyi_prob/docs/MODES.zh-CN.md)、
  [`shuyi_prob/README.md`](../../shuyi_prob/README.md)。
- **b12 逐代**：gen_022 +45.4、gen_023 +12.2、gen_024 −5.2、gen_025 −10.4、
  gen_026 +1.7、gen_027 +3.5。证据：
  [`../../runs/training/tf2-b12c336nbt2-nopass-20261208/`](../../runs/training/tf2-b12c336nbt2-nopass-20261208/)。
- **与 ONNX 的对局**：b12 gen_024 在 64v64 为 17–2–1（0.900），128v128 为 19–1–0
  （0.975）。证据：[`MAINLINE_VS_ONNX_MATCHES.zh-CN.md`](MAINLINE_VS_ONNX_MATCHES.zh-CN.md)。

## 2026-12-15

- **b12 末代**：gen_028 +6.9，模型 `s1321483`；随后被宽架构方案 A/B 用作 teacher。
  证据：[`../../runs/training/tf2-b12c336nbt2-nopass-20261208/`](../../runs/training/tf2-b12c336nbt2-nopass-20261208/)。
- **宽主干方案 A（tf3-b15c512nbt2）**：12 个 nbt2 块 + 3 个注意力，512 通道/256 瓶颈，
  约 25.2M 参数、100.9 MB，`SHUYINN5` 版本 7；沿用 gen_028 的教师语料冷启动。
  gen_029 对 gen_028 为 −40.1（400 局 @512）；只有一代，不能据此判定整个宽架构失败，
  但冷启动代价和数据规模明显是当时的限制。证据：
  [`WIDE_NBTFT_ARCHITECTURE.zh-CN.md`](WIDE_NBTFT_ARCHITECTURE.zh-CN.md)、
  [`../../runs/training/tf3-b15c512nbt2-nopass-20261208/generations.jsonl`](../../runs/training/tf3-b15c512nbt2-nopass-20261208/generations.jsonl)。
- **方案 B（b8c768nbt3tf）启动**：8 个 768→256→768 外层残差块，每块 3 层
  Pre-RMSNorm/SwiGLU Transformer（共 24 层）；40 输入平面、24 维全局量、三分类
  ownership；普通模型 `SHUYINN5` 版本 8，带搜索价值/误差头的 uncertainty 版为版本 9，
  约 26.08M 参数、104 MB。首个冷启动模型 gen_000 用教师语料、实际 320/400 局，
  对 gen_028 为 −61.4。证据：
  [`shuyi_architecture_plan_B.md`](../../shuyi_architecture_plan_B.md)、
  [`../../runs/training/b8c768nbt3tf-nopass-20261215/generations.jsonl`](../../runs/training/b8c768nbt3tf-nopass-20261215/generations.jsonl)。
- **渐进精确求解器**：根求解改成搜索循环内的 25k 节点/25 ms 切片，只花约五分之一
  已用分析时间的预算，单请求由 `endgame.time_ms=2000`、`endgame.nodes=4M` 封顶；
  `endgame.exact_plies=10` 是尝试门槛；持久置换表键包含局面、过手和规则，求解结果
  缓存在局面上，`search()`/`report()` 复用。同时引入单调性边界等安全剪枝。
  证据：[`ENGINE_ARCHITECTURE.zh-CN.md`](../ENGINE_ARCHITECTURE.zh-CN.md) §3、
  [`../../engine/src/endgame.cpp`](../../engine/src/endgame.cpp)、提交 `c7ac6a1`。

## 2026-12-16

- **b8 逐代**：gen_001 对父代 239–161、+68.6；gen_002 214–186、+24.4；gen_002a
  是版本 9 的首个试验模型（`b8c768nbt3tf-uncertainty-s1368251-d28752726`），在
  开启 uncertainty 加权的判据下对 gen_002 为 216–184、+28。
  证据：[`../../runs/training/b8c768nbt3tf-nopass-20261215/`](../../runs/training/b8c768nbt3tf-nopass-20261215/)。
- **版本 9 的搜索价值/误差头**：训练中加入 root search value 辅助头与 search error
  头（自对弈写入的 root value 的 MSE 与残差平方）；仅嵌套 Transformer + A 条件化
  模型可用。证据：[`training/train_model.py`](../../training/train_model.py)、
  [`training/arch_nbtft.py`](../../training/arch_nbtft.py)。
- **动态 PUCT 与不确定性试验**：在 12-16 的试验里把 search value 与 uncertainty
  一起评估，并加入独立的动态 PUCT；12-17 起动态 PUCT 成为默认。证据：
  [`FINDINGS.md`](../../conclusions/FINDINGS.md) 中 12-16 前后的搜索试验记录、
  [`training/search_value_trial.py`](../../training/search_value_trial.py)。
- **求解顺序与界面排序**：根求解改成逐个根着法、先解当前 AI 一选并立即发布，再继续
  其余点；候选表把已解算与估计点合并（已解算胜点在前、已解算点按胜率/目差排，估计点
  按访问数；已解算点按胜率插入估计点之间）。证据：
  [`ENGINE_ARCHITECTURE.zh-CN.md`](../ENGINE_ARCHITECTURE.zh-CN.md) §5、提交 `e6b7d8f`。
- **shuyi_prob V5**：概率领地修正（不放回抽样、锁定、中心/边路折扣、跨格相关与重合
  惩罚等）在 V5 中启用；V5 成为默认模式。它与 V4 的对局：100 ms、40 局为 37–0–3
  （V4 得分 0.075），300 ms、20 局为 13–4–3（V4 得分 0.25）。证据：
  [`shuyi_prob/docs/MODES.zh-CN.md`](../../shuyi_prob/docs/MODES.zh-CN.md) §4、
  [`shuyi_prob/README.md`](../../shuyi_prob/README.md)。

## 2026-12-17

- **b8 uncertainty 链的 gen_003**：`gen_003` 对父代 gen_002a 为 231–169、+54.3；
  模型是 `b8c768nbt3tf-uncertainty-s1383787-d29276271`。证据：
  [`../../runs/training/b8c768nbt3tf-uncertainty-nopass-20261215/generations.jsonl`](../../runs/training/b8c768nbt3tf-uncertainty-nopass-20261215/generations.jsonl)。
- **动态 PUCT 与不确定性显示**：动态 PUCT 默认开启；分析输出新增按有效样本计算的
  胜率不确定度；相关提交为 `d74e747`、`7f36c41`、`fe80d83`。证据：
  [`config/shuyi.cfg`](../../config/shuyi.cfg)、
  [`engine/include/shuyi/search_weights.h`](../../engine/include/shuyi/search_weights.h)、
  [`protocol/ENGINE_PROTOCOL.md`](../../protocol/ENGINE_PROTOCOL.md)。
- **已知边界（同日核对）**：gen_002a/003 的强度收益是在开启 `--uncertainty-weight`
  的判据下量的，`config/shuyi.cfg` 的 `search.uncertainty_weight` 默认 false；
  主引擎 `mcts.cpp` 仍有强制首访，与自对弈的搜索形状不同；v9 读入 `searchValue`
  后没有将其存入 `NnOutput` 或参与搜索。证据：
  [`../../config/shuyi.cfg`](../../config/shuyi.cfg)、
  [`../../engine/src/nn_v5.cpp`](../../engine/src/nn_v5.cpp)、
  [`../../engine/src/mcts.cpp`](../../engine/src/mcts.cpp)。
- **A 默认值核对**：界面 `kDefaultAValue = 0.5`；训练/评测按规则取
  classic −0.5 / blocking 1.26 / nopass 0.5；引擎协议未收到 `set_a` 时为 1.0，
  `shuyi_prob` 为 1.0，ONNX 对照赛曾固定 A=1。跨引擎比较必须写明 A。
  证据：[`../../ui/src/ui_win32.cpp`](../../ui/src/ui_win32.cpp)、
  [`../../training/evalconfig.py`](../../training/evalconfig.py)、
  [`../../engine/include/shuyi/engine.h`](../../engine/include/shuyi/engine.h)。
- **绝对拥有输入**：从 gen_004 开始，嵌套 Transformer 增加“严格领先且不会被后续落子
  追平”的绝对拥有分布与全局差值。初版把差值广播成 42 平面，随后改成空间平面 40 +
  全局量 24（即 41 平面、25 全局量），对应 `SHUYINN5` 特征版本 4；模型名加
  `-absolute-ownership`。从 40 平面热启动时新增权重初始化为零；接续 42 平面
  checkpoint 时保留逐格分布通道，丢弃广播差值卷积核，并将全局投影的新增列补零；
  `train_summary.json` 记录逐项置零验证。实现开销：每局面特征
  微基准低于 1 微秒；MX350、批量 512 下 40/42 平面约 108/107 局面/秒。
  证据：[`ABSOLUTE_OWNERSHIP.zh-CN.md`](../ABSOLUTE_OWNERSHIP.zh-CN.md)、
  [`training/README.md`](../../training/README.md) §3.5、
  [`training/arch_nbtft.py`](../../training/arch_nbtft.py)。

## 2026-12-18

- **判为“胜负已分”后发生逆转时的自对弈语料补采**：两档搜索使用
  `--full-visits` 时，旧的“已分”逻辑一旦置位就不再撤销，后续满算比例降到 5%、
  其余手只做 50 visits 快算且不写语料；盘面真的翻转时，最需要训练的回升段反而
  得不到满算目标。现在按红方视角要求同一领先方连续 5 手根胜率达到 95% 才进入
  “已分”（旧逻辑只看走子方的 `|v-0.5|`，不能保证连续几手是同一方领先）；
  原领先方胜率回落到 90% 或以下即触发复核，先补到复核预算
  （`REBOUND_VISITS=512`）与正常满算预算的较大值，每条主线或分支最多两次需要
  额外搜索的复核。复核后原领先方胜率仍未回到 90% 以上则确认，退出“已分”，
  当前局面写入复核后的足额搜索目标，紧前一手已有的满算样本再追加一条，每条路径
  最多增加 4 条；未保存的上一手快算目标不补写，短期 value 取复核后的根胜率。
  精确求解给出的赢家与“已分”判断不一致或结果为和棋时，也按同一上限给紧前一手
  补记。语料仍为 `SYSELF7`；`REBOUND` 日志记录候选、复核、确认、额外访问/样本
  和精确求解反例。训练目录写入 `rebound_surprise_from` 后启用，`REBOUND_VISITS=0`
  可关闭。证据：
  [`../../training/README.md`](../../training/README.md) 的 2026-12-18 记录、
  [`../../tools/selfplay/selfplay_gpu.cpp`](../../tools/selfplay/selfplay_gpu.cpp)、
  [`../../training/oneway_step.sh`](../../training/oneway_step.sh)。
- **b8 绝对拥有链的两代**：gen_004（`...-absolute-ownership-s1399387-d29802233`）对
  gen_003 为 0.5575、+40.1；gen_005（`...-s1415051-d30328966`）对 gen_004 为
  0.5075、+5.2。两代均为 6000 局 × 256 visits、16 epochs，训练行数 525,962 /
  526,733；判据均开启 `uncertainty_weight=true` 与 `dynamic_cpuct=true`。证据：
  [`../../runs/training/b8c768nbt3tf-uncertainty-absolute-ownership-nopass-20261215/generations.jsonl`](../../runs/training/b8c768nbt3tf-uncertainty-absolute-ownership-nopass-20261215/generations.jsonl)。
- **b8 配方核对**：b8 各 run 的自对弈日志中，每 64 局约 5180–5500 条 positions
  （约 81–86 行/局）；训练台账为 6000 局约 52.3–52.7 万行（约 87–88 行/局），
  更接近每步按 256 visits 全量写入，而不是两档的 9–10 行/局；
  `oneway_step.sh` 的 `TIER_ARGS` 默认开启两档，但这些 b8 run 的日志与行数更支持
  每步全写的配方，没有找到当时命令行开启两档的记录。
  证据：[`../../training/oneway_step.sh`](../../training/oneway_step.sh)、
  [`../../runs/training/b8c768nbt3tf-nopass-20261215/`](../../runs/training/b8c768nbt3tf-nopass-20261215/)、
  [`../../runs/training/b8c768nbt3tf-uncertainty-nopass-20261215/`](../../runs/training/b8c768nbt3tf-uncertainty-nopass-20261215/)。
- **自对弈续跑**：`training/continue_selfplay.py` 从已完成的 `SYSELF7` 分块继续，
  校验 game ID 后合并为完整分片；`oneway_step.sh` 在存在 `selfplay/continue` 标记时
  使用它。证据：[`../../training/continue_selfplay.py`](../../training/continue_selfplay.py)、
  [`../../training/README.md`](../../training/README.md) 的 2026-12-18 记录。
- **关闭旧的阻塞式证明器**：`search.proof_top_moves` 设为 0；旧配置的 5 手/3M 节点/
  每次 1 s 会在剩余 8 手时阻塞 info 流约 1.46 s、剩余 7 手约 1.31 s，关闭后同局面
  最大 info 间隔约 59/56 ms；旧路径还会改变最佳着法（实测 i7:8→f3:8）。证明器 API 保留
  作显式实验。证据：[`ENGINE_ARCHITECTURE.zh-CN.md`](../ENGINE_ARCHITECTURE.zh-CN.md) §10.1、
  [`config/shuyi.cfg`](../../config/shuyi.cfg)。
- **访问预算不再截断精确求解**：`search.visits` 只限制 MCTS；访问用完后求解器仍按
  `endgame.time_ms`/`endgame.nodes` 的预算分片收尾并持续发布，直到解出或预算用完；
  已证明根的目差只能来自精确求解，不能把网络采样分标成精确值。新增 16-visit 上限、
  7 手局面的回归测试。证据：[`ENGINE_ARCHITECTURE.zh-CN.md`](../ENGINE_ARCHITECTURE.zh-CN.md) §3。
- **gen005 对原有三个控制平面的依赖**：在 1998 个局面（300 局）上分别置零原有三个控制平面；
  完整模型的终局胜率 MSE 为 0.1217。

  | 置零的平面 | 胜率平均绝对变化 | 分差平均绝对变化 | 策略首选变化 | 终局胜率 MSE |
  | --- | ---: | ---: | ---: | ---: |
  | 红方局部最大值（37） | 25.01 个百分点 | 4.25 分 | 82.48% | 0.260 |
  | 黑方局部最大值（38） | 70.12 个百分点 | 3.87 分 | 77.18% | 0.691 |
  | 当前控制（39） | 24.30 个百分点 | 1.16 分 | 63.26% | 0.245 |
  | 三个一起 | 28.41 个百分点 | 1.44 分 | 92.74% | 0.276 |

  证据：[`control_planes_impact.json`](../../runs/analysis/gen005-absolute-ownership/control_planes_impact.json)。
- **绝对拥有输入的置零敏感性（gen004 → gen005）**：同一组 1998 个局面（300 局）上，分别置零
  逐格绝对拥有和全局绝对拥有差值。

  | 分别置零的输入 | 胜率平均绝对变化，gen004 → gen005 | gen005 胜率变化 P95／最大 | gen005 分差平均绝对变化 | gen005 策略首选变化 |
  | --- | ---: | ---: | ---: | ---: |
  | 逐格绝对拥有 | 0.28 → 0.40 个百分点 | 1.62／6.96 个百分点 | 0.015 分 | 0.85% |
  | 全局绝对拥有差值 | 0.40 → 0.62 个百分点 | 2.66／25.93 个百分点 | 0.023 分 | 0.15% |

  证据：[`prediction_impact.json`](../../runs/analysis/gen005-absolute-ownership/prediction_impact.json)。

## 2026-12-19

- **尾盘“已分”误判：回升复核接入数据生成后的两代结果**：针对尾盘判为胜负已分后
  结果又不准的弱点，12-18 的复核从 s1415051（gen_005）生成 gen_006 数据时接入。
  gen_006 日志显示 `continuation preserved=2048/6000`，续跑的 3952 局才带
  `REBOUND` 统计并启用复核；gen_007 的 6000 局全部启用。gen_006 因此是部分复核
  语料，gen_007 才是全量复核语料。证据：
  [`gen_006/selfplay.log`](../../runs/training/b8c768nbt3tf-uncertainty-absolute-ownership-nopass-20261215/gen_006/selfplay.log)、
  [`gen_007/selfplay.log`](../../runs/training/b8c768nbt3tf-uncertainty-absolute-ownership-nopass-20261215/gen_007/selfplay.log)。
- **复核命中**：gen_006 续跑段候选 1142、复核 1074、确认 815、额外样本 1545 条、
  精确求解反例 6 次；gen_007 对应 1817、1715、1270、2396 条、10 次。复核前后
  根胜率对实际终局的绝对误差平均值（诊断量）从 0.1994 降到 0.1968（gen_006，
  `labeled_reviews=815`），从 0.2054 降到 0.2030（gen_007，`labeled_reviews=1270`）。
  证据：[`gen_006/selfplay.log`](../../runs/training/b8c768nbt3tf-uncertainty-absolute-ownership-nopass-20261215/gen_006/selfplay.log)、
  [`gen_007/selfplay.log`](../../runs/training/b8c768nbt3tf-uncertainty-absolute-ownership-nopass-20261215/gen_007/selfplay.log)。
- **两代 Elo**：修复接入后，gen_006 对 s1415051 为 206–194（+10.4），gen_007 对
  gen_006 为 213–187（+22.6）。榜上 s1415051、gen_006、gen_007 以 +4256、+4266、
  +4289 占据前三；从 s1415051 到 s1446507 的榜上 Elo 增加 33。

| 代 | 模型 | 对父代 | 对父代 Elo | 榜位 / Elo（95% CI） |
| --- | --- | --- | ---: | --- |
| gen_005 | `b8c768nbt3tf-uncertainty-absolute-ownership-s1415051-d30328966` | 203–197 | +5.2 | 3 / +4256 [+3929, +4566] |
| gen_006 | `b8c768nbt3tf-uncertainty-absolute-ownership-s1430795-d30859086` | 206–194 | +10.4 | 2 / +4266 [+3953, +4583] |
| gen_007 | `b8c768nbt3tf-uncertainty-absolute-ownership-s1446507-d31387482` | 213–187 | +22.6 | 1 / +4289 [+3986, +4610] |

  证据：[`generations.jsonl`](../../runs/training/b8c768nbt3tf-uncertainty-absolute-ownership-nopass-20261215/generations.jsonl)、
  [`gen_006/arena_vs_parent.json`](../../runs/training/b8c768nbt3tf-uncertainty-absolute-ownership-nopass-20261215/gen_006/arena_vs_parent.json)、
  [`gen_007/arena_vs_parent.json`](../../runs/training/b8c768nbt3tf-uncertainty-absolute-ownership-nopass-20261215/gen_007/arena_vs_parent.json)、
  [`leaderboard.md`](../../runs/leaderboard/leaderboard.md)。

- **绝对平衡平面**：已有的绝对拥有分布平面只给红/黑锁定格 `+1`/`−1`，保证一直平分的格没有单独进入模型。
  现新增空间平面 41（零基索引），二值标出绝对平衡格（`1`），其余为 0；新增代价较小，
  可能帮助模型。布局变为 42 平面 + 25 全局量，`SHUYINN5` 特征版本升到 5。
  gen_008 自对弈即将启用新输入特征（训练目录以 `absolute_balance_from` 标记生效）；
  从 41 平面父模型热启动时，新平面在 stem 的卷积核置零，其余权重直接复制。
  新平面的敏感度（置零消融）结果还没出，要等一段时间。
  证据：[`ABSOLUTE_OWNERSHIP.zh-CN.md`](../ABSOLUTE_OWNERSHIP.zh-CN.md)、提交 `fb72f52`、
  [`training/arch_nbtft.py`](../../training/arch_nbtft.py)、[`training/train_model.py`](../../training/train_model.py)。

## 2026-12-20

- **主引擎接入非强制首访与默认 uncertainty weighting**：NN 搜索的未访问边不再无条件抢下一次
  模拟，而是以父节点当前已访问边的加权平均价值作为 Q，与已访问边共同参加 PUCT；纯随机 rollout
  回退保留原首访逻辑。`EngineOptions` 和 `config/shuyi.cfg` 默认开启 uncertainty weighting，没有
  search error 头的旧模型仍使用单位权重；主引擎 `cpuct=0.25` 不变。新增两次访问回归测试，高先验
  低价值边与次先验未访问边的访问数必须为 2:0，旧强制首访会得到 1:1。`shuyi_tests`、v5 CPU 对拍、
  v5 引擎、协议和 visit 预算测试均通过。证据：[`engine/src/mcts.cpp`](../../engine/src/mcts.cpp)、
  [`engine/tests/test_engine.cpp`](../../engine/tests/test_engine.cpp)、
  [`config/shuyi.cfg`](../../config/shuyi.cfg)。
- **精确求解取消独立总限额并按 visits 及时落子**：移除 `EngineOptions::exactEndgameNodes` /
  `exactEndgameTimeMs` 和 `shuyi.cfg` 的对应项；旧配置键只为兼容而校验并忽略。求解仍按
  25k 节点／25 ms 分片、50 ms 间隔和约 1/5 占用比运行，由本次分析的 visits／时钟／`stop`
  统一控制。指定 visits 的搜索达到预算后立即返回，不再运行 12-18 版加入的求解收尾；纯时间或
  stop 驱动的分析在根提前证明后仍可用剩余分析时间完成精确目差。新增 16-visit 与重复预算
  回归，长时渐进精确解、引擎单测、v5 对拍、v5 引擎、协议和 visit 预算测试通过；CUDA 引擎
  由 MSVC 构建树实际编译链接。证据：[`engine/src/mcts.cpp`](../../engine/src/mcts.cpp)、
  [`config/shuyi.cfg`](../../config/shuyi.cfg)、[`ENGINE_ARCHITECTURE.zh-CN.md`](../ENGINE_ARCHITECTURE.zh-CN.md) §3。
- **困难局面复核方案**：把困难样本方向落实为“触发—原树补搜—修正 policy/rootValue—有限写入”，
  保留真实终局作为主 value 目标，不按终局误差重复加权，不恢复两档采样，也不要求为每个小参数做
  大规模 A/B。方案见 [`plans/HARD_SAMPLE_REVIEW.zh-CN.md`](../plans/HARD_SAMPLE_REVIEW.zh-CN.md)。
- **分歧复核第一版落地**：surprise 与 search error 同时达到分块 q90 的根进入候选，按二者乘积排序，
  每块最多 8 个；与回升复核共享每局两次付费上限，保留原树补搜，复核后重写 policy/rootValue，
  不改主 value 和精确终局标签，`SYSELF7` 格式不变。`HARD_REVIEW` 与 `DIVERGENCE` 记录预算、耗时、
  目标变化和 search error 异常。证据：[`tools/selfplay/selfplay_gpu.cpp`](../../tools/selfplay/selfplay_gpu.cpp)、
  [`training/README.md`](../../training/README.md) §6。
- **CUDA 短链路验证与无中断接管**：MSVC + nvcc 实际编译 CUDA 引擎和 `shuyi_selfplay_gpu`，
  `searchcheck`、v5 CUDA parity、引擎、协议和 visit 预算六项测试通过。真实 v9 模型 2 局触发 4 次
  分歧复核、增加 66 visits，训练器读取 104 行且 policy 行和均为 1；旧模型保持零分歧复核并生成精确尾盘行。
  服务器在独立目录构建并通过 `searchcheck`，独立看守服务等待 gen_008 的自对弈 PID 724053 自然退出后
  原子安装；训练链保持 active、`NRestarts=0`，没有提前覆盖活动二进制。此处只验证标签链路，不声称棋力收益。
- **绝对平衡平面的初期敏感度**：在 1998 个局面（300 局）上分别置零 gen008、gen009 的绝对平衡
  平面。

  | 屏蔽绝对平衡平面后的变化 | gen008 | gen009 |
  | --- | ---: | ---: |
  | 全部局面的胜率平均绝对变化 | 0.031 个百分点 | 0.068 个百分点 |
  | 有绝对平衡格的 627 个局面 | 0.100 个百分点 | 0.217 个百分点 |
  | 至少有 3 个绝对平衡格的 138 个局面 | 0.179 个百分点 | 0.401 个百分点 |
  | 样本内最大胜率变化 | 3.06 个百分点 | 3.41 个百分点 |
  | 全部局面的分差平均绝对变化 | 0.0012 分 | 0.0025 分 |
  | 策略首选改变 | 5 局面 | 3 局面 |

  证据：[`gen008-gen009-balance-impact.json`](../../runs/analysis/gen008-gen009-balance-impact.json)。
- **B 暂停于 gen_009，方案 A 以当前输入冷启动**：B 的 gen_010 部分自对弈分块原样保留但不进入本轮训练；
  新 A run 的 gen_000 复用 B gen_009 的完整 524,237 局面语料，不加载 B 权重，先跑 gen_000～gen_003 四代。
  A 恢复为 512 通道、12 个 NBT2 + 3 个 Transformer 的宽头结构，输入与当前 B 相同（42 平面 + 25 全局量），
  并同时训练 searchValue/searchError。带双搜索头的 A 使用 `SHUYINN5` v10，避免改变旧 v9 同时表示 B 主干的语义；
  训练导出、Python 加载、CPU/CUDA 推理和后续 uncertainty/分歧复核链路均已接通。
  gen_000 正式参数为 16 epochs、LR 1e-3、micro-batch 128，双搜索头权重各 0.25；服务已确认进入训练。
  随机模型 CUDA/CPU 对拍、真实语料两步短训练、26 项架构与训练测试、MSVC + nvcc 构建和引擎测试通过，
  尚无新一代对局结果，不声称棋力收益。证据：[`WIDE_NBTFT_ARCHITECTURE.zh-CN.md`](WIDE_NBTFT_ARCHITECTURE.zh-CN.md)、
  [`training/oneway_step.sh`](../../training/oneway_step.sh)、[`training/arch_nbtft.py`](../../training/arch_nbtft.py)。

## 2026-12-21

- **A 路线冷启动后的规则输入敏感度**：B 近期停滞，测试性换回原先的 A 路线 `tf3-b15c512nbt2`，使用新的
  输入输出特征；目前刚到冷启动后第一代，gen001 在 512 visits 榜上 +4270。用此前 B gen005 留出的
  300 局、1,998 个局面，逐项将输入置零，比较网络直接输出；当前分差是落子前的红黑控制格数差，
  绝对拥有差值只统计已锁定归属的格子。

  | 置零的输入 | 胜率平均绝对变化（百分点） A gen000 → gen001 | B gen009（百分点） | A gen001 分差平均变化 | A gen001 首选着法改变 |
  | --- | ---: | ---: | ---: | ---: |
  | 红方附近最大值 | 21.80 → 23.50 | 25.15 | 2.706 分 | 78.28% |
  | 黑方附近最大值 | 68.51 → 66.57 | 70.63 | 2.049 分 | 75.53% |
  | 当前 ownership（逐格控制） | 18.88 → 18.84 | 22.65 | 1.118 分 | 59.66% |
  | 当前分差（全局） | 14.06 → 14.85 | 16.31 | 0.576 分 | 5.66% |
  | 绝对拥有分布 | 10.08 → 9.23 | 0.91 | 0.371 分 | 17.17% |
  | 绝对拥有差值（全局） | 6.13 → 6.90 | 1.00 | 0.266 分 | 1.45% |
  | 绝对平衡 | 0.36 → 0.26 | 0.07 | 0.010 分 | 0.25% |

  证据：[`route-a-rule-input-impact.json`](../../runs/analysis/route-a-rule-input-impact.json)、
  [`generations.jsonl`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/generations.jsonl)、
  [`leaderboard.md`](../../runs/leaderboard/leaderboard.md)。
- **A gen001 明显更依赖绝对拥有信息**：同一批局面上，逐格绝对拥有的胜率敏感度约为 B gen009 的
  10 倍（9.23 对 0.91 个百分点），全局绝对拥有差值约 7 倍（6.90 对 1.00 个百分点）；这种差异在
  冷启动模型 gen000 就已出现（10.08 对 0.91、6.13 对 1.00）。
- **逐格绝对拥有同时影响胜率和选着**：屏蔽后 A gen001 的终局胜率 MSE 增加 0.0301，策略交叉熵
  增加 0.0871。
- **全局绝对拥有差值主要影响胜率**：屏蔽后胜率 MSE 增加 0.0288；在红黑锁定格数相差至少 15 格
  的 44 个局面里，胜率平均变化 47.63 个百分点。
- **绝对平衡已被使用，影响较小**：在有绝对平衡格的 627 个局面里，屏蔽它使 A gen001 的胜率
  平均变化 0.84 个百分点；整批样本上的胜率误差收益仍不明确。
- **解释与边界**：冷启动可能导致参数权重重新分布，新参数的敏感度较高；热启动只是缓慢调整新参数
  的权重，新参数敏感度缓慢上升。但也不排除是模型架构的差异。

- **A 路线整代比 B 快得多**：

  | 路线 | 自对弈 6,000 局 | 训练 16 epoch | 400 局评测 | 整代 |
  | --- | ---: | ---: | ---: | ---: |
  | A：tf3-b15c512nbt2 gen001 | 6 小时 15 分 | 1 小时 12 分 | 1 小时 05 分 | 8 小时 32 分 |
  | B：最近 gen006–gen009 | 约 9 小时 05–17 分 | 约 2 小时 18–21 分 | 约 1 小时 31–33 分 | 约 13 小时 |

  按实际代码实现的 MAC，A 约 1.99G（gen001 1,991,742,433）、B 约 2.08G（gen007 2,080,834,785），
  只差约 4.5%（MAC 口径不含归一化、激活、softmax 和数据搬运）。两者的绝对计算量十分接近，时间差距
  巨大是因为模型结构不同。可能原因：B 的
  attention 子层数是 A 的 8 倍（24 对 3），每一小层存在严格依赖链；81 个 token 让 attention
  矩阵很小，相比计算，kernel 启动、同步依赖及中间张量读写占比更大，吞吐量下降。A 的大量
  计算集中在卷积（前向和后向都是），卷积把相近的运算量组织成不同形状的矩阵乘法，能获得更高
  的 GPU 执行效率。还没有用相同输入、相同 batch 的逐算子 GPU profile 定量分摊这些原因。
  证据：[`WIDE_NBTFT_ARCHITECTURE.zh-CN.md`](WIDE_NBTFT_ARCHITECTURE.zh-CN.md) §6.4、提交 `d0854ad`、
  [`gen_001/selfplay.log`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_001/selfplay.log)、
  [`gen_001/train.log`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_001/train.log)、
  [`gen_001/arena_vs_parent.log`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_001/arena_vs_parent.log)、
  [`b8c768nbt3tf run`](../../runs/training/b8c768nbt3tf-uncertainty-absolute-ownership-nopass-20261215/)。
- **A gen001 与 B gen009 的数值拟合／复核对照**：以下为各自训练记录中的验证对照；A 是早期、
  B 是后期，应看趋势，后续可能补充更多数据。

  | 指标 | B gen009 | A gen001 | 解读 |
  | --- | ---: | ---: | --- |
  | 胜率标签 MSE | 0.1040 | 0.1218 | B 误差低约 15% |
  | 胜率 MAE | 0.2075 | 0.2335 | B 更贴近终局胜负标签 |
  | 分差 MAE | 0.747 点 | 0.736 点 | A 略好，差距约 0.011 点 |
  | 对搜索胜率目标的 MSE | 0.0111 | 0.0184 | B 误差低约 40% |

  “对搜索胜率目标的 MSE”是模型的 `search_value` 头对语料中 MCTS 根节点胜率标签的平方误差，
  反映对搜索目标的拟合程度。复核日志里 B gen009 的 `root_value_abs_change_sum` 为 137.59，
  A gen001 为 250.78；按 `DIVERGENCE` 的复核数（B 5,862、A 6,549）粗略归一，A 每次复核的
  根值绝对变化约 0.0383、B 约 0.0235，A 高约 63%。这说明 A 当前语料中被复核搜索推翻或明显
  修正的根值更多，和它较高的 `search_value` 验证误差方向一致。两者 `surprise_q90_mean` 接近
  （B gen009 0.398、A gen001 0.392），当前差别更像是搜索值误差尾部更重，而不是策略 surprise
  阈值整体变高。
  证据：[`gen_001/train_summary.json`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_001/train_summary.json)、
  [`gen_009/train_summary.json`](../../runs/training/b8c768nbt3tf-uncertainty-absolute-ownership-nopass-20261215/gen_009/train_summary.json)、
  [`gen_001/selfplay.log`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_001/selfplay.log)、
  [`gen_009/selfplay.log`](../../runs/training/b8c768nbt3tf-uncertainty-absolute-ownership-nopass-20261215/gen_009/selfplay.log)。
- **A gen002 补齐后的趋势**：A gen002 的数值指标已经明显接近 B 后期水平。

  | 指标 | A gen000 → gen001 → gen002 | B gen004 → gen009 |
  | --- | ---: | ---: |
  | 胜率 MSE | 0.1258 → 0.1218 → 0.1042 | 0.1124 → 0.1040，中间波动 |
  | 对搜索胜率的 MSE | 0.0226 → 0.0184 → 0.0115 | 0.0112 → 0.0111，大致稳定 |
  | 分差 MAE | 0.800 → 0.736 → 0.717 点 | 0.781 → 0.747 点，整体改善 |

  A gen002 的分差拟合略好于 B gen009；胜率和搜索胜率拟合已基本达到 B 后期量级，A 的搜索
  目标误差从 gen001 到 gen002 明显下降。复核日志里 A 的根节点值累计修正从 gen001 的 250.78
  降到 gen002 的 171.52；按 `HARD_REVIEW` 标记的复核数（A gen001 10,163、gen002 7,875；
  B gen009 7,597）折算，约从每次 0.0247 降到 0.0218（B gen009 约 0.0181），A 在改善。
  证据：[`gen_000/train_summary.json`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_000/train_summary.json)、
  [`gen_001/train_summary.json`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_001/train_summary.json)、
  [`gen_002/train_summary.json`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_002/train_summary.json)、
  [`gen_002/selfplay.log`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_002/selfplay.log)、
  [`gen_004`–`gen_009`](../../runs/training/b8c768nbt3tf-uncertainty-absolute-ownership-nopass-20261215/)。

## 2026-12-23

- **A gen005 同步与固定留出样本复测**：最新同步到本地的是 A gen005（`s1571419-d35593709`）。
  同一批 1,998 个固定留出局面复测了 gen001、gen002 和 gen005；这批是更早的留出局面，
  不一定比 gen005 更正确。

  | 固定样本指标 | gen001 | gen002 | gen005 |
  | --- | ---: | ---: | ---: |
  | Value 对终局胜负 MSE | 0.1223 | 0.1227 | 0.1175 |
  | Value 对终局胜负 MAE | 0.2264 | 0.2239 | 0.2156 |
  | Search value 对记录根值 MSE | 0.0176 | 0.0163 | 0.0148 |
  | Score 分差 MAE | 0.775 点 | 0.769 点 | 0.752 点 |

  各代自己的训练留出指标走势有起伏：gen002 的 Value MSE 是 0.1042，gen003–gen005 升到
  0.1085、0.1167、0.1209；Search value MSE 从 0.0115 升到 0.0128；分差 MAE 在 gen002 的
  0.717 点后也波动上升到 0.722 点。
  证据：[`gen_001/train_summary.json`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_001/train_summary.json)、
  [`gen_002/train_summary.json`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_002/train_summary.json)、
  [`gen_003/train_summary.json`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_003/train_summary.json)、
  [`gen_004/train_summary.json`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_004/train_summary.json)、
  [`gen_005/train_summary.json`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_005/train_summary.json)。
- **前向与搜索的一致性、搜索波动**：同一批固定局面上，`value` 头与 `search_value` 头的平均差从
  gen002 的 2.81 个胜率百分点降至 gen005 的 2.68 个百分点；网络原始 value 与记录的 MCTS 根值
  之间，MAE 从 7.92 降至 7.59 个百分点，方向上也是 gen005 更接近搜索标签。对 16 个可重放局面
  从 1 次访问加到 64 次、再加到 256 次：根胜率平均变化 gen002 为 3.10、0.82 个百分点，
  gen005 为 2.49、1.31 个百分点；64→256 次访问的变化中位数 gen002 为 0.50、gen005 为 1.24
  个百分点，最大值分别是 2.38 和 6.24 个百分点；64→256 次访问间首选着法各有 3/16 个局面
  变化。全代复核日志的高误差阈值继续下降：`search_error_q90_mean` 从 gen001 的 0.0261、
  gen002 的 0.0207 降到 gen003–gen005 的 0.0134、0.0124、0.0119。
  证据：[`gen_001/selfplay.log`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_001/selfplay.log)、
  [`gen_002/selfplay.log`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_002/selfplay.log)、
  [`gen_003/selfplay.log`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_003/selfplay.log)、
  [`gen_004/selfplay.log`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_004/selfplay.log)、
  [`gen_005/selfplay.log`](../../runs/training/tf3-b15c512nbt2-uncertainty-absolute-ownership-nopass-20261220/gen_005/selfplay.log)。
- **gen005 的规则输入敏感度**：在同一固定样本上把输入归零，比较 gen005 原预测的平均绝对变化。

  | 被屏蔽的输入 | Value 变化 | 分差预测变化 |
  | --- | ---: | ---: |
  | 当前原始分差 | 16.93 个百分点 | 0.666 点 |
  | 红方局部最大值平面 | 23.96 个百分点 | 3.93 点 |
  | 黑方局部最大值平面 | 68.14 个百分点 | 2.33 点 |
  | 绝对拥有分布平面 | 10.02 个百分点 | 0.369 点 |
  | 绝对拥有总差值 | 7.55 个百分点 | 0.285 点 |
  | 绝对平衡平面 | 0.24 个百分点 | 0.0085 点 |

  红黑方相关平面的权重差异巨大，提示红黑方策略有显著差异，未来新模型可能需要考虑拆分
  绝对拥有分布平面。这与近期观察到红黑方难度差异有一致的地方：`A=1` 时开局红方更好走，
  黑方更容易应对错误；黑方走对的难度从第五手就开始显著增加，红方难度则在 20 手才开始
  显著增加。
