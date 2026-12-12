# 网络架构与 KataGo 的差距

2026-12-01。起因：用户问"网络模型架构本身有什么问题，KataGo 的模型是这样的吗"，并说打算在
ResNet 基础上引入 transformer 和 bottleneck。这份文件是逐层对照、缺陷清单和分阶段方案。

一句话：**我们的架构是"AlphaZero 的残差塔 + 两个极小的头"，KataGo 的 b6c96 在同一个参数
预算里塞的是"5x5 输入 + 全局池化块 + 32 通道的 policy 头 + 32 通道×3 池化的 value 头 +
分数分布头 + 所有权头"。** 参数总量几乎一样（1.03M vs 1.03M），信息通路差一个数量级。

---

## 0. 结论

> **更正（2026-12-01 18:30）。** 本文初稿写过"容量不是当前瓶颈"，依据是 b10c128（3.0M）
> 与 b6c96（1.0M）在 4.9M 局面下只差 18 Elo。那个推断是错的：它只测了"同一族架构、同一配方、
> 同一数据量下主干加宽 3 倍"一个动作，被我外推成了一般结论。外部 Numerith ONNX 模型
> （18.6M，`tf3-b7c192nbt`，分差头，分差搜索）在当时 **ONNX CPU EP 每步慢 10.6 倍**的条件下把我们的榜首
> `b10c128-s403675` 打成 **6–0**（同为 64 visits 与同为 1000 ms/步各 6–0）。详见
> [NUMERITH_ONNX_MODEL.zh-CN.md](NUMERITH_ONNX_MODEL.zh-CN.md)。
> 下面 §4.2 的相关段落已按此改写。

1. **最严重的缺陷不在主干，在 value 头**：主干 96 通道的信息，在池化那一刻被压成**每格 1 个数**，
   然后等权平均。KataGo 是每格 32 个通道、三种池化（mean / mean×面积 / max）拼成 96 维再进 MLP。
   我们的 value 头只有 962 个参数，占总参数 0.093%。
2. **全局信息进不了主干**：KataGo 在 stem 处把 19 个全局量线性映射进 C 个通道，并且每 2–3 个块
   插一个"全局池化块"。我们的全局量只在**头**里出现，主干里的卷积完全看不到"手里还剩哪些数字"。
3. **transformer + bottleneck 不是"以后再说"，而是现在就该做**：外部 Numerith ONNX 模型
   就是 `tf3-b7c192nbt`（3 个 transformer 块 + 7 个 nbt 卷积块，384/192，18.6M），它 6–0
   打穿了我们的 3.0M 榜首，且当时每步慢 10.6 倍。规格见
   [NUMERITH_ONNX_MODEL.zh-CN.md](NUMERITH_ONNX_MODEL.zh-CN.md)；原稿"排在最后"的判断作废。

---

## 1. 两个 b6c96：同名同参数，内容完全不同

| | 我们 `b6c96` | KataGo `b6c96`（1,027,911） |
| --- | ---: | --- |
| 参数量 | **1,031,566** | 1,027,911 |
| 输入 | 37 平面（18 石 + 1 手 + 18 数字数）+ 24 全局 | 22 平面 + 19 全局 |
| 输入卷积 | 3x3 | **5x5** |
| 全局量注入 | 只在头里 | stem 处 `Linear(19→C)` 加进主干 |
| 主干块 | 6 个普通残差块 | 6 个残差块，**其中 2 个是全局池化块** |
| 归一化 | **无**（默认初始化） | Fixup 初始化 + 头里一个 BN |
| 主干末端 | 无 norm（最后一块尾部有 ReLU） | **norm + act（TIP）** |
| policy 头 | `1x1 C→9`，加一个 `Linear(globals→9)` | `1x1 C→32` + 全局池化分支 → `1x1 32→K` |
| value 头 | `1x1 C→1`，**81 格等权平均** → `Linear(25→32)` → `Linear(32→1)` → sigmoid | `1x1 C→32`，**3 种池化 → 96 维** → `Linear(96→64)` → 3 类 logits |
| 分数 | 标量（SmoothL1，`tanh` 压到 ±1） | 均值 + 标准差 + **4 档分数分布（belief）** |
| 所有权图 | 无 | **有**（`1x1 V→1`，81 格） |
| 头参数占比 | 2,873 / 1,031,566 = **0.28%** | 约 3–4% |

（KataGo 的数字来自 [NetworkArchitectures.md](https://github.com/lightvector/KataGo/blob/master/docs/NetworkArchitectures.md)
和 `python/katago/train/modelconfigs.py` 的 `b6c96`；我们的是 `train_resnet.py:107-152` 加上
`.bin` 文件大小 `(size-36)/4`。）

## 2. 逐层对照

### 2.1 输入编码

- 我们：18 个数字平面（正负表示颜色）+ 1 个手方平面 + 18 个手数平面（值 = 剩余/3，**整张
  平面填同一个常数**）。
- KataGo：22 个二值平面 + 19 个全局量，**没有历史着法**以外的冗余；有最近 5 手的着法平面、
  ko、打吃、提子数等。
- 差距：我们的"手数平面"是常数平面，卷积只能把它当背景色用；而且**完全没有历史**
  （对手刚下在哪不知道）。阻挡/无过手规则只看棋盘，所以历史不是刚需，但"刚被威胁"这类
  信息确实丢了。

### 2.2 主干

- 我们：`Conv3x3→ReLU→Conv3x3→add→ReLU`，**后激活**，没有归一化，没有任何全局通路。
- KataGo：**pre-activation** 残差块（norm→act→conv→norm→act→conv→add），Fixup 初始化，
  每 2–3 块一个"global pooling 块"：一半通道走 3x3 卷积，另一半通道走 3x3 卷积 →
  全局池化（mean / mean×面积 / max，3G 个值）→ `Linear(3G→C−G)` 加回去。
  官方口径（论文 §5.2 的 `NoGPool` 消融）：去掉全局池化明显变弱。

### 2.3 policy 头

- 我们：一个 `1x1 C→9`（9 = 数字），输出 `[B,9,9,9]`，permute 成 729；另外把
  `Linear(globals→9)` 广播到每一格。**没有隐藏通道，没有全局池化分支。**
- KataGo：`1x1 C→P(32)` + 全局池化分支 `1x1 C→G(32)` → `Linear(3G→P)` 相加 →
  norm+act → `1x1 P→K`；pass 的 logit 也从同一份池化特征出。
- 差距：我们的头没有"先升维再降维"的容量；"下哪个数字"和"下在哪一格"被迫在同一个
  9 维线性映射里解决。

### 2.4 value 头（**最大的问题**）

```python
v = self.value_conv(h).mean(dim=(2, 3))      # [B,96,9,9] -> [B,1,9,9] -> [B,1]
v = torch.cat([v, global_features], dim=1)   # [B,25]
v = F.relu(self.value_fc1(v))                # 32
v = torch.sigmoid(self.value_fc2(v))         # 1
```

三个具体后果：

1. **信息瓶颈**：96 通道要先被一个 1x1 卷积压成**每格 1 个数**，再等权平均。网络无法表达
   "这个格子比那个格子重要"，也无法在池化前做非线性。KataGo 用 32 通道，池化后还有 96 维。
2. **它和"加模型没用"互相印证**：b10c128 把主干从 1.0M 加到 3.0M 却没换来棋力
   （18 Elo、区间重叠），因为**出口还是那 1 个通道**。加主干容量解决不了下游的漏斗。
3. **A 条件化被迫靠一个 32 单元的小 MLP**：P(赢 | A) = P(raw + A > 0)，这需要**分数的分布**，
   而我们的 score 头只给均值。所以模型得从"一个均值 + A"里反推阈值族，等于让它去学一个
   本来可以解析算出来的东西。KataGo 不把 komi 喂进 value 头：它直接 3 类输出 + 单独的分数
   分布头，komi 只在搜索里出现。

### 2.5 其它头

我们只有 policy / value / score 三个。KataGo 的 b6c96 就有：3 类 value + 4 档分数分布 +
分数均值/标准差 + lead + ownership 图 + （新版本）短线价值误差、乐观 policy、Q 值。
辅助头的作用不是"顺便多预测一点"，而是给共享主干**更密的梯度**——论文把它总结成
"预测目标的分量能大幅改善训练"。

---

## 3. 缺陷清单（按预期影响排序）

| # | 缺陷 | 为什么是问题 | 引擎成本 |
| --- | --- | --- | --- |
| 1 | value 头 1 通道 + 单一均值池化 | 见 §2.4，唯一的价值通路被掐成 1 维 | 小（改形状 + 加 max 池化） |
| 2 | 全局量不进主干、无全局池化块 | 主干看不见"手里还剩哪些数字"这种全局约束 | 中（加一种块） |
| 3 | 无归一化、无 Fixup | 6 块还行，块数一多就不好训；这也是我们要加深的前提 | **0**（只在训练侧） |
| 4 | policy 头无隐藏通道、无池化分支 | 容量不足，"下哪个数字"和"下哪格"耦合 | 小 |
| 5 | 没有分数分布头 → A 条件化靠小 MLP | 见 §2.4 第 3 点 | 小（多几个线性层） |
| 6 | 后激活残差块 | 与 #3 同源，换了归一化方案再一起看 | 0 |
| 7 | 无历史平面 | 数弈里影响有限（规则只看棋盘），优先级最低 | 小（改平面数） |

## 4. 关于 transformer + bottleneck

### 4.1 KataGo 的证据（都是它自己的口径）

- `modelconfigs.py` 原话：**"nbt（nested bottleneck）architectures are usually much better
  than the plain residual block nets"**；**"nbt transformers are usually much better than
  plain transformers"**；learnable RoPE 优于 RoPE，SwiGLU 好。
- 单体成本/Elo（`NetworkArchitectures.md` 汇总表，2026-08）：

| 架构 | 类型 | 参数 | 单次推理成本 | 峰值 Elo |
| --- | --- | ---: | ---: | ---: |
| b18c384nbt | 卷积 + nbt | 26.3M | 0.5x | ~13620 |
| **tf2-b10c384** | **transformer + nbt** | **10.5M** | **0.3x** | **~13710** |
| b28c512nbt | 卷积 + nbt | 72.8M | 1.0x | ~14160 |
| tf3-b11c768 | transformer + nbt3 | 70.4M | 1.1x | **~14540**（当前最强） |

  也就是：**transformer+nbt 用 2.5 分之一的参数、60% 的成本，追平了卷积 nbt**。这是"往
  transformer 走"最硬的一条证据。
- 它们现阶段的最佳配方是 `-fson-mish-rvgl-bnh`：fixed-scale 初始化 + 一个 BN、Mish、
  repvgg-linear 卷积、BN 头（驱动优化）+ 非 BN 头（推理用）。

### 4.2 我们的反证与边界

- 上表里**最小的 transformer 是 10.5M 参数**。我们在 1M 参数、4.9M 局面这个量级上，
  KataGo 没有公开证据。
- 我们自己的实测：**b10c128（3.0M）和 b6c96（1.0M）在 4.9M 局面下差 18 Elo、置信区间重叠。**
  ~~容量不是当前瓶颈。~~ **这条结论已作废**：它只说明"加宽我们这种普通残差塔的主干通道"
  没用——而我们的漏斗在头（1 通道等权平均），加主干到不了出口。外部 18.6M 模型
  （2880 维价值出口 + transformer + nbt + 分差头）在当时我们每步快 10.6 倍的条件下 6–0 赢我们，
  见 [NUMERITH_ONNX_MODEL.zh-CN.md](NUMERITH_ONNX_MODEL.zh-CN.md) §5。
- 有一条支持 attention 的**领域理由**：数弈的合法性和估值都依赖**全局的手牌约束**
  （每种数字只剩几个）——这比围棋更需要"全局量参与每一格的计算"。外部模型正是这么做的
  （19 个全局量线性映射进 384，与棋子 token 相加），并且用 smolgen 生成动态注意力偏置。

- **bottleneck：现在就可以做。** 一个 `bottlenest2` 子块 = `1x1 C→C/2` + `3x3 C/2→C/2` +
  `1x1 C/2→C` = 3.25C² 次乘加，普通块是 18C²，**约 1/5.5**；两个子块叠成一个块也只有
  6.5C²，是普通块的 36%。引擎只需要支持"不同输入/输出通道的卷积"（`conv3x3` 已经支持），
  不改算子种类。
- **transformer：现在也要做**（原稿说"排最后"，作废）。外部模型的规格已经跑通：3 个
  attention 块与 7 个 nbt 块**交替**，attention 只需要 q/k/v/out 四个 384→384 + softmax +
  LayerNorm + 一个 2 倍 FFN，**不需要 RoPE**（它用 smolgen 动态偏置）。这是可照抄的最小集合。

---

## 5. 分阶段方案

每个阶段都要求：**同等自对弈墙钟、同等 visits、同等局数**下比 Elo，并同时报参数和单次
推理耗时（我们要的是"每小时 Elo"，不是"同样参数下的 Elo"）。

| 阶段 | 改什么 | 引擎改动 | 先决条件 |
| --- | --- | --- | --- |
| **A（0 成本，先做）** | Fixup 初始化；pre-activation；Mish | **无**（只改 `train_resnet.py`） | — |
| **B（目标与搜索）** | value 目标改**回归分差**；Q = 分差（`scoreSearch`）；A 移出网络 | 中（已有 WIP） | A |
| **C（头）** | value 头 `V=192` + 15 路池化 → 76；policy 头 `C→32→9` + 池化分支 | 小 | B |
| **D（归一化 + 卷积块）** | BN（卷积块）+ LayerNorm（transformer）+ Mish；nbt 卷积块（1x1 下投影 / 2×2 个 3x3 / 1x1 上投影） | 中 | C |
| **E（注意力）** | 3 个 attention 块与 nbt 块交替；q/k/v/out + softmax + FFN(2×) + 动态偏置 | 大 | D |
| **F（规模）** | 384/192、10 块 → 按窗口预算放大 | 无（配置） | E |


我的建议是 **A→B→C 一个窗口做掉，D→E 紧接着**（原稿说 E/F 等数据翻十倍再谈，作废）。
理由：B 是"目标形式错"（我们拿胜率+sigmoid 去拟合分差问题，还把 A 塞进网络），C 是
"出口太窄"，D/E 是外部模型已经验证过的形状——它当时用 10.6 倍的每步耗时赢我们 6–0，说明
问题不在我们缺血，在于我们这套形状的上限。F 才是"要不要往上放大"，那要等 D/E 上机之后
看着 Elo/小时 决定。

## 6. 引擎 / 格式改动清单（每一阶段都要走完）

1. `engine/include/shuyi/nn.h`：`Block` 结构、`PolicyValueNet` 的层列表、`has*Head` 开关。
2. `engine/src/nn.cpp`：CPU 参考实现（`conv3x3` / `conv1x1` / `mean` / 新增的算子）。
3. `engine/src/nn_cuda.cu`：手写 kernel（现在是 `transposeInput` / `im2col` / `biasRelu` /
   `addRelu` / `policy` / `valueSpatial`），新算子要配套；**CPU 与 CUDA 的数值必须一致**。
4. 模型格式：`SHUYINN4` → 5，新版本号 + 可选头标志位；`train_resnet.py` 的 `save_bin/load_bin`
   与 `nn.cpp` 的 reader 必须同步。旧模型必须仍然能加载（`nn.h:31` 的原则）。
5. 测试：`engine/tests/test_engine.cpp` 的形状/数值断言 + `selfplay --mode parity`
   （`selfplay_gpu.cpp` 里已有 cuda vs cpu 的 logits/value/score 对比）。
6. `docs/ENGINE_ARCHITECTURE.zh-CN.md`、`docs/README.md` 索引、`training/README.md` §6 记录。

**注意**：架构一变就是新的一条模型链，旧链必须留在排行榜里当参照（同池、同 visits），
否则"新架构更强"和"多练了几代"分不开。

## 7. 验收口径

```
对照组：同一份冻结语料、同一个起点权重、同样的 self-play 墙钟
报告：  Elo（同池、同 visits、400+ 局）、参数量、单次推理耗时、每代墙钟
结论：  只有当 Elo/小时 变好才算赢；参数变多而 Elo/小时 不变等于没做成
```

冻结语料与 arm 跑法见 [KATAGO_TRAINING_GAP.zh-CN.md](KATAGO_TRAINING_GAP.zh-CN.md) §7。
