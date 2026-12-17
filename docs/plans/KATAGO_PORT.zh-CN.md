# 完全仿照 KataGo：移植计划

> **2026-12-01 定位**：这套 vendored KataGo 训练栈**不是主线**。主线保持数弈自定义架构与
> 自定义训练器（`training/train_model.py` + `runs/training/`）；ONNX 只作为引擎侧的推理通道
> （外部模型能在 engine 上用 CUDA EP 跑起来即可）。本文件的工作保留为可用实验与规格参考。

2026-12-01。用户定的方向：**不要模仿那个外部 ONNX 模型**（它只是存在性证据），
**胜率仍然是重要的一环**，做法是**完全照抄 KataGo 的训练流程和网络架构**。当初这个项目
本来应该直接改 KataGo 的代码，因为嫌复杂才自己实现——上面几份差距清单就是那次"自己实现"
的账单。

这份文件是移植计划：什么直接 vendor、什么必须自己写、按什么顺序验收。

---

## 0. 三个决定

1. **胜率不丢。** KataGo 的主价值头本来就是胜率——3 类 `{win, loss, noresult}` 交叉熵。
   分差（score mean / stdev / 分布）、lead、ownership 全是**辅助头**，不是替代。所以"完全
   照抄 KataGo"和"胜率重要"不冲突。
2. **A（komi）按 KataGo 的方式进网络**：作为全局输入特征（KataGo 的 komi 就是这么喂的）。
   我上一轮提的"用分数分布解析算 A"作废——那不是 KataGo 的做法。
3. **网络代码不再由我们维护。** 网络照 KataGo 的 `model_pytorch.py` 定义（vendored），
   推理走 ONNX Runtime（KataGo 自带 `dumponnx`，且 `numerith_onnx/` 已经证明 ORT 路线在
   本仓库能跑）。手写的 `nn.cpp` / `nn_cuda.cu` 停在这一代，不再跟着架构改——否则"嫌复杂
   所以自己实现"这件事会再发生一次。

## 1. 边界：vendor 什么，自己写什么

| 层 | 来源 | 说明 |
| --- | --- | --- |
| 网络定义 | **vendor** `python/katago/train/model_pytorch.py` + `modelconfigs.py` | 只改常量：棋盘 9×9、policy 每个格子 9 个数字 |
| 训练循环 | **vendor** `python/train.py` + `trainloop_helpers.py` | 不改逻辑；用 `-max-epochs-this-instance` / 单卡跑 |
| 损失 | **vendor** `metrics_pytorch.py` | 全部头、全部系数原样 |
| 数据管线 | **vendor** `python/shuffle.py` + `data_processing_pytorch.py` | 吃 KataGo 的二进制自对弈数据 → npz |
| 自对弈 | **自己写**（我们已有） | 但输出必须是 KataGo 的二进制训练数据格式 |
| 训练目标生成 | **移植** `cpp/dataio/trainingwrite.cpp` 的写入半边 | value 5 档、score 分布、ownership、Q、policy 权重 |
| 特征编码 | **自己写**（22 平面 + 19 全局，宽度照 KataGo） | 语义用数弈的，模型不在乎语义 |
| 推理 | **自己写**（ONNX Runtime + 现有引擎外壳） | 复用 `numerith_onnx/src/` 的 batched backend |

关键认识：**模型只认张量形状，不认语义。** 只要我们的 22 张平面 / 19 个全局量 / 729 维
policy / 各头的目标在"自对弈写盘"和"引擎推理"两边一致，KataGo 的 Python 一行都不用改。

## 2. 数据格式（直接采用 KataGo 的 npz）

`shuffle.py` 会校验 8 个键：

```
binaryInputNCHWPacked   uint8   位打包的 22 平面
globalInputNC           float16/32  [N, 19]
policyTargetsNCMove     int16    [N, C, 729]      C = 1 或 2（乐观 policy）
globalTargetsNC         float32  [N, 80]
scoreDistrN             float16/32 [N, 841]    分数分布，覆盖 ±(面积+60)；19×19 是 841，9×9 我们取 281（±141）或 163（±81）
valueTargetsNCHW        int8     [N, 4, 9, 9]     所有权/终局区域等 4 通道（19×19 时是 [N,4,19,19]）
metadataInputNC         (可选)   [N, ...]
qValueTargetsNCMove     (可选)   int16 [N, 3, 729]
```

`globalTargetsNC` 的 80 个通道里，我们要填的（与 `trainingwrite.cpp` / `metrics_pytorch.py`
对齐）：

| 通道 | 含义 | 我们的来源 |
| --- | --- | --- |
| 0–3 | value 档 0（λ=0，即时 MCTS 价值）win/loss/noresult/权重 | 该手搜索根值 |
| 4–15 | 另 3 档 λ（1/(1+0.176·81)、1/(1+0.056·81)、1/(1+0.016·81)） | 后续手根值的指数加权 |
| 16–19 | 主价值档（λ=1，**最终胜负**） | 终局结果 |
| 20 | ownership 权重 | 有终局棋盘就有 |
| 21 / 29 | score mean 目标 / 权重 | 终局分差 |
| 22 | variance time | 后续胜负方差的到达时间 |
| 27–28 | 第二套 policy 的权重 | 默认 |
| 30–32 | policy surprise / 熵（统计用） | 搜索先验与目标算 KL |
| 35 | value 权重（soft resignation 降权） | 见 §4 |
| 36–40 | 历史包含标记 | 由训练器随机掉历史 |
| 47 | komi（= 我们的 A） | 配置 |

`valueTargetsNCHW` 的 4 个通道：ownership（每格归谁）、最终区域、scoring、以及"是否启用"
—— 对应 KataGo 的 ownership / final area 目标。

## 3. 网络：先 b6c96，再 nbt，再 transformer

完全按 `modelconfigs.py` 取，**不改结构**，只改常量：

| 参数 | KataGo | 我们 |
| --- | --- | --- |
| 棋盘 | `pos_len = 19` | **9** |
| policy 每格输出 | 1（一个落点一个 logit） | **9**（一个数字一个 logit），摊平成 729 |
| pass | 有 | nopass 不用；保留一个 pass logit 给经典规则 |
| 输入平面 | 22 | 22（语义自定义） |
| 全局特征 | 19 | 19（把 A 放进来） |
| 头 | policy(+optimistic) / value 3 类 / score mean+stdev / lead / vartime / ownership / score belief / Q 值 | **全保留**，只改尺寸 |

阶段：`b6c96`（1.03M，和现役同参数量，先证明管线通）→ `b10c128` → `b10c256nbt` →
`b10c384nbt`（KataGo 标"该成本下的推荐配置"）→ transformer 版本。

**唯一必须动的地方是 policy 头**：`conv2p` 从 `1×1 p1→num_policy_outputs` 改成
`1×1 p1→9·num_policy_outputs` 再 reshape，并把对称性变换、`fillPolicyTarget`、
合法着法 mask 的对齐方式改成"(格子, 数字)"两维。这是整个移植里最容易出错的地方，
要有断言：policy 张量在 8 种旋转下与目标同步。

## 4. 训练：系数原样照抄

`metrics_pytorch.py` 里的乘数就是规格（不要调，除非有对照）：

| 损失 | 系数 |
| --- | ---: |
| policy（本人） | 1.0 |
| policy（对手/辅助） | 0.15 |
| value（3 类 CE） | 1.20 |
| TD value（KL，3 档） | 1.20 × `td_value_loss_scales` |
| ownership | 1.5 |
| scoring | 4.0 × `(sqrt(loss/2+1)−1)` |
| score mean | 0.0015（Huber δ=12） |
| score belief（cdf / pdf） | 0.020 / 0.020 |
| score stdev | 0.001 |
| lead | 0.0060 |
| variance time | 0.0003 |
| 短线价值/分数误差 | 2.0 / 0.00002 |
| Q 值（winloss / score） | 1.5 / 0.0008 |

数据侧（这些是"训练方法"的一半，必须一起搬）：

- `-max-train-bucket-per-new-data 4`、`-max-train-bucket-size 5000000`、`-no-repeat-files`。
- **policy surprise 加权**（`playSettings.policySurpriseDataWeight = 0.5`、
  `valueSurpriseDataWeight = 0.1`）：把每手的写入次数按 KL(目标‖先验) 重分配。
- **soft resignation**：胜负已定后降 `targetWeight` 到 0.1。
- **playout cap randomization**：25% 全搜索、75% 廉价搜索，廉价那批 policy 权重 0.15。
  （注意：我们实测 512→1024 visits 只慢 1.6%，这条搬过来要重新标定比例，见 §7 风险。）

## 5. 搜索：产数据质量的另一半

KataGo 的训练数据质量一半来自搜索，这几条要一起搬（否则数据分布和它的训练方法对不上）：

1. **forced playouts + policy target pruning**（论文 §3.2）：被强制探索出来的访问不计入目标。
2. **根节点 policy softmax 温度**（1.25 早盘 → 1.1，半衰期按棋盘面积）。
3. **shaped Dirichlet noise**（总 alpha = 10.83 × 面积比，一半均匀一半按 logit 集中）。
4. **subtree value bias correction**（λ=0.35、α=0.8，桶 = 上一手/上两手 + 5x5 局部模式）：
   官称 30–60 Elo。
5. **dynamic variance-scaled cPUCT + uncertainty-weighted playouts**：官称 +75 Elo。
6. **score/ownership 在搜索里的使用**：终局精确解 + 每格所有权。

## 6. 里程碑

| # | 内容 | 验收 |
| --- | --- | --- |
| **M1** | 自对弈输出 KataGo 二进制训练数据；`shuffle.py` → npz；`train.py` 能读 | 跑通 `train.py` 1 个 epoch 不报错，且 loss 数量级合理 |
| **M2** | policy 头 9-per-cell 改造 + 全部头打通（含 ownership / score belief / Q） | `python/test.py` 通过；导出 ONNX 与 PyTorch 数值一致 |
| **M3** | 引擎改走 ONNX Runtime（复用 `numerith_onnx/` 外壳，CUDA EP） | 同一局面 CPU / ORT-CUDA / PyTorch 三方逐头数值一致 |
| **M4** | 训练闭环跑一代（b6c96），与现役 b6c96 同池对战 | Elo 不输现役（管线正确性），再看涨 |
| **M5** | 搜索侧 6 条搬完 + 数据加权打开 | 同数据量下 Elo 提升可测 |

## 7. 风险与代价（要提前认）

1. **这是把项目从"自研引擎"改成"KataGo 训练栈 + ONNX 推理"**，改的是主干，不是补丁。
   UI 的模型发现、`.bin` 格式、`nn.cpp`/`nn_cuda.cu` 都要让位或并行保留一段时间。
2. **ORT 的推理速度**要重新量：`numerith_onnx` 实测 18.6M 模型 CPU 单次前向 20–30 ms。
   GPU 上要用 CUDA Execution Provider，并测 batch 吞吐；如果比手写 CUDA 慢很多，
   self-play 吞吐会掉，窗口预算要重算。
3. **playout cap randomization 的收益在我们这儿可能不成立**（visits 不贵）。这条要单独
   对照，不能因为"KataGo 有"就默认搬。
4. **KataGo 的训练配置是按 19×19 围棋调的**（bucket 4、窗口 5M、batch 256、lr 曲线）。
   我们 9×9、每局 54 手、729 个着法，这些常数要重新标定，但**不要和结构一起改**。
5. **对照仍然是唯一标准**：M4/M5 都要在同一份冻结语料、同一 visits、同池对局上比，
   否则又会变成"感觉更强了"。

## 8. 参考

- 论文：[Accelerating Self-Play Learning in Go](https://arxiv.org/abs/1902.10565)
- 方法汇总：[docs/KataGoMethods.md](https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md)
- 架构说明：[docs/NetworkArchitectures.md](https://github.com/lightvector/KataGo/blob/master/docs/NetworkArchitectures.md)
- ONNX：KataGo 上游的模型导出说明（v1.18+ 的 `dumponnx` 与 `.onnx` 直接加载）
- 我们的差距清单：[KATAGO_TRAINING_GAP.zh-CN.md](../reports/KATAGO_TRAINING_GAP.zh-CN.md)、
  [NETWORK_ARCH_GAP.zh-CN.md](../reports/NETWORK_ARCH_GAP.zh-CN.md)
- 外部模型只作参考解构，**不作模板**：[NUMERITH_ONNX_MODEL.zh-CN.md](../reports/NUMERITH_ONNX_MODEL.zh-CN.md)

---

## 9. 进度

**2026-12-01 晚：M1 打通（数据 → 训练 → checkpoint），M3 的 Python 半边打通。**

| 里程碑 | 状态 |
| --- | --- |
| M1 数据格式 | **通**：SYSELF4 shard → npz（含 `train.py` 需要的 sidecar 与 `train.json`），KataGo 自己的 loader 能读 |
| M2 头与 policy | **通**：15 个头形状全对，扁平 policy 下标 `cell*9+number-1`，对称性/掩码/`policy_len` 全部按每格 9 个动作打通 |
| M3 推理 | **Python 半边通**：checkpoint → ONNX，ORT 与 PyTorch 15 个头最大差 4.8e-06；**C++ 引擎摄取未做** |
| M4 跑一代对比 | 未做（要先有 selfplay 产的正确目标，见下） |
| M5 搜索侧 6 条 | 未做 |

已落地的六处 vendored 改动（全部限制在"游戏形状"，Go 分支不变）：
`modelconfigs` 注册 `<kind>-9num`；`PolicyHead` 每格 9 个 logit；`apply_symmetry_policy`
带上 `policy_per_cell`；`metrics_pytorch` 的 `policymask` / `policy_len` / `modelconfigs` 导入。
清单与理由见 [../../training/katago/NUMERITH.md](../../training/katago/NUMERITH.md)。

实测（本机 CPU，合成数据 64 行、1 epoch）：`p0loss = 6.598`（≈ ln 730，等于随机初始化
在 730 个动作上的交叉熵）、`vloss = 1.20`、`sdregloss = 0.60`，而
`tdvloss1..3 = oloss = sloss = 0` —— 说明"没填的目标"权重真的为 0，不是悄悄算了错的东西。
checkpoint 里 `policy_head.conv2p.weight` 是 `(54, 32, 1, 1)` = 6 个 policy 输出 × 9 个数字。

踩到的坑（下次省时间）：

- `-datadir` 要指到**装 `train.json` 的那一层**，数据在它下面的 `train/` 与 `val/`；
- 每个 `.npz` 旁边要有 `<同名>.json` = `{"num_rows": N}`，否则 trainer 读不出行数；
- `train.py` 需要 `python/muon/`（不只是 `katago/`）；
- 本机 MX350 是 compute 6.1，Triton 拒绝编译 → 本地必须 `-no-compile`；
- `torch.onnx.export` 必须给 `dynamic_axes`，否则 trace 出 batch=1 的图，ORT 喂 batch=2 会报错。

下一步（按依赖顺序）：

1. selfplay 记录每手 MCTS 根值/分差/所有权 → 三个辅助价值档位与 ownership 目标解掉（M2 的最后一块）。
2. 引擎摄取 ONNX：在 `numerith_onnx/` 加一个 `katago_numerith` 模型契约（22 平面 + 19 全局量进，
   15 个头出，policy 取前 729 维），搜索的 Q 从 `value_winloss` 与 `scoremean` 取（M3 的 C++ 半边）。
3. 真数据上跑一代，与现役 b6c96 同池对战（M4）。

## 10. 训练闭环已经能跑（2026-12-01 深夜）

实测链路（本机 MX350，`b6c96-9num`，batch 256）：

| 阶段 | 命令 | 实测 |
| --- | --- | --- |
| 数据转换 | `python -m numerith.to_npz --data <shard> --dataset-dir <D>` | **17,213 行/秒**（20 万行 11.6 秒；分块 16384 行/文件，内存有界） |
| 训练 1 遍 | `train.py -datadir <D> -pos-len 9 -batch-size 256 -model-kind b6c96-9num` | 19 万行 **约 7.5 分钟**（≈440 样本/秒，MX350，`-no-compile`） |
| 导出 | `python -m numerith.export_onnx --checkpoint <R>/checkpoint.ckpt --out model.onnx --check` | 4.10 MB，15 个头与 PyTorch 最大差 **1.5e-05** |
| 一键 | `python -m numerith.run_loop --shards ... --workdir ...` | 三段串联并打印各自耗时 |

验证集是**按对局分**的（`--val-fraction`），不是按行分——否则同一局的相邻局面会同时出现在
两边，验证损失读出来就是训练损失。

按这个比率推算：一台 3080 大约是 MX350 的 10–15 倍，19 万行一遍 ≈ **30–45 秒**。也就是说
**训练不再是瓶颈**：一代 3,774 局自对弈（约 19.6 万局面）在 3080 上要 77 分钟，训练 4 遍才
3 分钟。窗口预算应该继续往"多产数据"倾斜。

**2026-12-01 时的阻塞**：租的服务器已经回收（`SHUYI_HOST` 连接失败：`Unable to connect to port 10912
on 223.109.239.36`）。本机只有 MX350（2 GB，compute 6.1，Triton 拒绝编译），跑不出"高性能"。
需要一台新机器；准备好之后：

```bash
# 1. 把仓库放到服务器上（training/ssh.py put 或 git clone）
# 2. 装依赖并自检（会顺带导出一个模型做 PyTorch/ONNX 一致性检查）
bash training/katago/bootstrap_server.sh
# 3. 自对弈产数据（沿用现有 selfplay），再把 shard 转成数据集并训练
PYTHONPATH=training/katago python -m numerith.run_loop     --shards runs/training/<run>/gen_00N/<shard>.dat     --workdir runs/training/<run>/katago     --batch-size 256 --samples-per-epoch <train_rows> --epochs 4
```

计划快照（后续进展见 `training/README.md` 的改进记录）：三个辅助价值档位与 ownership 目标（需要 selfplay 记录每手 MCTS 根值/分差，数据格式
v5），以及引擎侧摄入 KataGo 契约的 ONNX（M3 的 C++ 半边）。

## 11. M3 已闭合：引擎直接吃 KataGo 契约的 ONNX（2026-12-01）

`numerith_onnx` 现在认两种契约，靠输入名区分：

| 契约 | 输入 | 取用的输出 |
| --- | --- | --- |
| 外部数弈模型 | `binary [B,81]` int32、`overall [B,19]` | `policy`、`value_score10` |
| **KataGo 架构（新）** | `binaryInputNCHW [B,22,9,9]`、`globalInputNC [B,19]` | `policy`（第 0 头前 729 维）、`scoremean`、`value_winloss` |

- 特征编码在 `src/onnx_net.cpp::encodeFeaturesKatago`，与 `numerith/features.py` 同一套
  平面/全局量定义（plane 0 必须是在盘掩码）。
- 分数单位：`scoremean` 是原始目差（点），引擎按 `scoremean/10` 作为搜索的分数单位，
  A 由搜索自己加——和外部模型的 `value_score10` 完全同一套约定，所以 `score_mcts` 没改。
- `set_a` 会重建搜索，构造函数把 A 推进网络；`capabilities` 对这些模型报 `a_input=1`。
- **实测一致性**：起始局面 C++ `score10 = -0.337409`，Python `-0.337409`（6 位小数相同），
  policy argmax 同为 cell 9 / number 4。`numerith_onnx_tests` 在
  `NUMERITH_KATAGO_MODEL=<model.onnx>` 下跑这几项检查。
- 协议面已通：`set_model <model.onnx>` 之后 `capabilities` 报 `a_input=1`，
  `genmove red 64` 返回 `h8 4`。

剩下三件事，按依赖顺序：selfplay 记录每手 MCTS 根值 → 数据格式 v5 → 辅助价值档位与
ownership 目标；然后是真实 GPU 上跑一代与现役 b6c96 同池对战。

## 12. 数据格式 v5 与三个辅助价值档位（2026-12-01 深夜）

`SYSELF5` 只多一个字段：`rootValue` —— 选这个着法时搜索根节点的自身估值（手方视角，
根边累积值的访问加权平均）。有了它，训练侧才能算 KataGo 的短线价值目标：

```
target(t, λ) = (1-λ) Σ_{t'≥t} value(t') λ^(t'-t)
             = λ·rootValue(t) + (1-λ)·acc(t+1)      # 从结局往回折叠
λ = 1/(1+81·0.176), 1/(1+81·0.056), 1/(1+81·0.016)   # 约 50/16/6 手的视界
```

实测（4 层 32 通道小模型、6 局 64 visits、208 个局面、batch 16、1 epoch）：

| 指标 | v4 语料 | v5 语料 |
| --- | ---: | ---: |
| `tdvloss1/2/3` | 0 / 0 / 0（权重 0） | **0.446 / 0.732 / 0.287** |
| `vloss`（主头） | 1.20 | 1.24 |
| `oloss` / `sloss` / `leadloss` | 0 | 0（仍未填） |

`rootValue` 实测范围 0.0–0.984、均值 0.473，与"手方胜率"相符。转换器按 shard 版本自动
决定档位开关：v5 打开，v4 保持关闭（绝不用没记录的量去训练）。

仍是零权重的：ownership / scoring / lead / future-position，以及 TD 的**分数**档
（shard 没有逐手分数估计，填了也只是重新学一遍终局分差）。
