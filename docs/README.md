# docs/ — 文档索引

维护者先看 [MAINTAINERS.zh-CN.md](MAINTAINERS.zh-CN.md)（文件地图：每个文件在哪、干什么）。

## 结论与证据

| 文档 | 内容 |
|---|---|
| [../conclusions/README.md](../conclusions/README.md) | 结论索引：对局结论、终局分数见证、ONNX 对照报告、同步校验 |

## 主线产品（界面与引擎）

| 文档 | 内容 |
|---|---|
| [../ui/README.md](../ui/README.md) | 界面：窗口布局、操作、棋谱树与分析累积规则 |
| [RECORD_FORMAT.zh-CN.md](RECORD_FORMAT.zh-CN.md) | 棋谱文件 `.syp` 的数据结构：着法树、路径、`#node`/`#cell`/`#cand`、兼容性与错误 |
| [../engine/README.md](../engine/README.md) | 引擎：目录与职责、三条硬规矩、协议入口 |

## 规则与数学

| 文档 | 内容 |
|---|---|
| [RULES.zh-CN.md](RULES.zh-CN.md) | 棋盘、落子、计分、A值、三套规则（现行/阻挡/无过手）的完整定义 |
| [A_VALUE_ANALYSIS.zh-CN.md](A_VALUE_ANALYSIS.zh-CN.md) | A值的平局可达性：`P ∈ [-73, 73]` 的证明与 147 个见证 |
| [plans/PLAN_BLOCK_RULE.zh-CN.md](plans/PLAN_BLOCK_RULE.zh-CN.md) | 阻挡规则的设计、实测数据、A值标定结果 |
| [MODELS.zh-CN.md](MODELS.zh-CN.md) | 模型的选型入口（`runs/training`、`runs/leaderboard`）与主线网络设计 |
| [ABSOLUTE_OWNERSHIP.zh-CN.md](ABSOLUTE_OWNERSHIP.zh-CN.md) | 绝对拥有输入：判据、41 平面 + 25 全局量的编码、热启动与诊断 |

## 引擎

| 文档 | 内容 |
|---|---|
| [../protocol/ENGINE_PROTOCOL.md](../protocol/ENGINE_PROTOCOL.md) | 协议 v2：命令、JSON 流式分析、错误与版本规则 |
| [ENGINE_ARCHITECTURE.zh-CN.md](ENGINE_ARCHITECTURE.zh-CN.md) | 数据结构、搜索流程、MCTS、网络与 CUDA 后端；§9 为 5000v 分支因子实测 |
| [ELO_METHODOLOGY.zh-CN.md](ELO_METHODOLOGY.zh-CN.md) | 评测协议与 Elo 拟合（含"预算必须按 visits"的硬规则） |
| [../shuyi_nnue/docs/DESIGN.zh-CN.md](../shuyi_nnue/docs/DESIGN.zh-CN.md) | NNUE 一期：十字码本、增量特征、PVS α-β、实测吞吐 |
| [../shuyi_nnue/docs/PLAN_TRAINING.zh-CN.md](../shuyi_nnue/docs/PLAN_TRAINING.zh-CN.md) | NNUE 训练计划与耗时方案 |

## 训练与评测

训练手册在代码旁边：[../training/README.md](../training/README.md)
（原则、数据来源、闸门、横评、规则隔离、改进记录）。这里只放计划和历史报告。

| 文档 | 内容 |
|---|---|
| [plans/SERVER_PLAN.zh-CN.md](plans/SERVER_PLAN.zh-CN.md) | 服务器预案：预算模型、visits 取值、质量闸门 |
| [plans/NEXT_STEPS.zh-CN.md](plans/NEXT_STEPS.zh-CN.md) | 棋力提升计划、固定参照、停滞诊断 |
| [plans/KATAGO_PORT.zh-CN.md](plans/KATAGO_PORT.zh-CN.md) | 完全仿照 KataGo 的移植计划：vendor 清单、数据格式、头与损失、里程碑 |
| [plans/HARD_SAMPLE_REVIEW.zh-CN.md](plans/HARD_SAMPLE_REVIEW.zh-CN.md) | 困难局面复核：触发器、标签修正、预算上限与分阶段实施 |
| [reports/NUMERITH_ONNX_MODEL.zh-CN.md](reports/NUMERITH_ONNX_MODEL.zh-CN.md) | 外部 ONNX 模型（tf3-b7c192nbt，18.6M）解构、6–0 对局记录、该抄什么 |
| [reports/KATAGO_TRAINING_GAP.zh-CN.md](reports/KATAGO_TRAINING_GAP.zh-CN.md) | 训练方法 vs KataGo：八处缺失、我们自己的实测、待办清单 |
| [reports/NETWORK_ARCH_GAP.zh-CN.md](reports/NETWORK_ARCH_GAP.zh-CN.md) | 网络架构 vs KataGo：逐层对照、五处缺陷、transformer/bottleneck 分阶段方案 |
| [reports/ARCH_V5_SPEC.zh-CN.md](reports/ARCH_V5_SPEC.zh-CN.md) | v5 架构规格：4 nbt + 2 attention 256/128、价值出口 3 路池化、47 层、格式与引擎改动清单 |
| [reports/EVOLUTION.zh-CN.md](reports/EVOLUTION.zh-CN.md) | 按日期追加的模型、搜索与 A 值演进日志 |
| [reports/LADDER_512.zh-CN.md](reports/LADDER_512.zh-CN.md) | 512 visits 阶梯：按不确定度分配局数、两表对比、断开图的坑 |
| [reports/RUN_20261127A.zh-CN.md](reports/RUN_20261127A.zh-CN.md) | 修复后首轮 4 代：提升只在 512/1024 visits 显现，64 visits 几乎不动 |
| [reports/SCALING_ANALYSIS.zh-CN.md](reports/SCALING_ANALYSIS.zh-CN.md) | 变慢归因：数据量–Elo 曲线、两轮对比、已修的三处训练缺陷、容量对照方案 |
| [reports/RUN_20261126A.zh-CN.md](reports/RUN_20261126A.zh-CN.md) | 十一小时 12 代：续训规模、固定参照竞技场、64 visits 补测新末代、四个观察 |
| [reports/RUN_20261125C.zh-CN.md](reports/RUN_20261125C.zh-CN.md) | 八小时 9 代：规模、逐代竞技场、三个观察（其中 Elo 一节已标为作废，见十二代报告） |
| [TRAINING_SERVER.zh-CN.md](TRAINING_SERVER.zh-CN.md) | 历史服务器训练流程（已被 plans/SERVER_PLAN 取代） |
| [reports/](reports/) | 历次运行报告（srv1、one-hour、b10c128、v3fix、诊断、ELO 报表等） |

## 历史运行报告

> `reports/` 下的报告按写入日期（或标题所标日期）记录当时的观察；其中的“当前/现在/最新/
> 最强”只描述当时。跨时间的结论以 [reports/EVOLUTION.zh-CN.md](reports/EVOLUTION.zh-CN.md)、
> [MODELS.zh-CN.md](MODELS.zh-CN.md) 和 [runs/leaderboard](../runs/leaderboard/leaderboard.md) 为准。

| 报告 | 是什么 |
|---|---|
| [reports/SRV1_RUN.zh-CN.md](reports/SRV1_RUN.zh-CN.md) | 3080 上 2h09m、7 代、b4c32（第一个有意义的长跑） |
| [reports/ONE_HOUR_RUN.zh-CN.md](reports/ONE_HOUR_RUN.zh-CN.md) | 1 小时 15 代（暴露了"20 局晋升门噪声太大"） |
| [reports/B10C128_3H_RUN.zh-CN.md](reports/B10C128_3H_RUN.zh-CN.md) | b10c128 容量实验 |
| [reports/V3FIX_RUN.zh-CN.md](reports/V3FIX_RUN.zh-CN.md) | 特征平面 v3 修复后的复跑 |
| [reports/DIAGNOSIS_2026-11-22.zh-CN.md](reports/DIAGNOSIS_2026-11-22.zh-CN.md) | 一次系统性诊断 |
| [reports/ELO_REPORT.md](reports/ELO_REPORT.md) | 早期循环赛的 Elo 报表（原始 CSV 已随 `runs/` 归档，不入库） |

> 报告里的命令路径可能还停留在旧目录结构（`tools/`、`training/`），
> 文件位置以 [MAINTAINERS.zh-CN.md](MAINTAINERS.zh-CN.md) 为准。
> 历史计划和报告里的 `models/...` 也是旧路径；训练权重在 `runs/training/`，选型看
> `runs/leaderboard/`，完整约定见 [MODELS.zh-CN.md](MODELS.zh-CN.md)。
