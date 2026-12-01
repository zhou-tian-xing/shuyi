# 网络架构与 KataGo 的差距

2026-12-01。起因：用户问"网络模型架构本身有什么问题，KataGo 的模型是这样的吗"，并说打算在
ResNet 基础上引入 transformer 和 bottleneck。这份文件是逐层对照、缺陷清单和分阶段方案。

一句话：**我们的架构是"AlphaZero 的残差塔 + 两个极小的头"，KataGo 的 b6c96 在同一个参数
预算里塞的是"5x5 输入 + 全局池化块 + 32 通道的 policy 头 + 32 通道×3 池化的 value 头 +
分数分布头 + 所有权头"。** 参数总量几乎一样（1.03M vs 1.03M），信息通路差一个数量级。

---

## 0. 结论

1. **最严重的缺陷不在主干，在 value 头**：主干 96 通道的信息，在池化那一刻被压成**每格 1 个数**，
   然后等权平均。KataGo 是每格 32 个通道、三种池化（mean / mean×面积 / max）拼成 96 维再进 MLP。
   我们的 value 头只有 962 个参数，占总参数 0.093%。
2. **全局信息进不了主干**：KataGo 在 stem 处把 19 个全局量线性映射进 C 个通道，并且每 2–3 个块
   插一个"全局池化块"。我们的全局量只在**头**里出现，主干里的卷积完全看不到"手里还剩哪些数字"。
3. **transformer + bottleneck 的方向对，但顺序要换**：bottleneck 先上（引擎只多一种卷积形状，
   换来同等成本下约 2.8 倍深度）；transformer 排在"头 + 全局池化 + 训练侧修复"之后，因为在
   我们现在的 1M 参数 / 5M 局面规模上，**没有证据说明它是瓶颈**——反而有反证（见 §4.2）。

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
  容量不是当前瓶颈，那么"更贵更强"的架构也就不是当前瓶颈。
- 但有一条支持 attention 的**领域理由**：数弈的合法性和估值都依赖**全局的手牌约束**
  （每种数字只剩几个）——这比围棋更需要"全局量参与每一格的计算"。所以方向没错，
  只是**先用最便宜的全局通路（gpool）验证这个假设**，再上 attention。

### 4.3 结论

- **bottleneck：现在就可以做。** 一个 `bottlenest2` 子块 = `1x1 C→C/2` + `3x3 C/2→C/2` +
  `1x1 C/2→C` = 3.25C² 次乘加，普通块是 18C²，**约 1/5.5**；两个子块叠成一个块也只有
  6.5C²，是普通块的 36%。引擎只需要支持"不同输入/输出通道的卷积"（`conv3x3` 已经支持），
  不改算子种类。
- **transformer：排在最后。** 它需要引擎新增一整套算子（QKV、softmax、LayerNorm、
  FFN/SwiGLU、RoPE），这是到目前为止最贵的引擎改动，而且要先有 §3 的 1/2/3/4 打底。

---

## 5. 分阶段方案

每个阶段都要求：**同等自对弈墙钟、同等 visits、同等局数**下比 Elo，并同时报参数和单次
推理耗时（我们要的是"每小时 Elo"，不是"同样参数下的 Elo"）。

| 阶段 | 改什么 | 引擎改动 | 先决条件 |
| --- | --- | --- | --- |
| **A（0 成本，先做）** | Fixup 初始化；pre-activation；Mish 可选 | **无**（只改 `train_resnet.py`） | — |
| **B（头）** | policy 头 `C→32→9` + 池化分支；value 头 `V=32` + 3 种池化 + `W=64` → 3 类；主干 stem 注入全局量 | 小：多几个 1x1 卷积和 max 池化 | A |
| **C（全局）** | 每 2–3 块插一个 gpool 块 | 中：新块类型（卷积 + 3G 线性 + mean/max 池化） | B |
| **D（辅助头）** | 分数**分布**头（163 档整数分，或 32 档分箱）+ 所有权头（81 格）；A 条件化改成从分布解析算 | 小：多几个线性层 + 一个 1x1 卷积 | C |
| **E（bottleneck）** | `bottlenest2` 替换普通块，`mid = C/2`，块数可翻倍 | 小：只换形状 | D |
| **F（transformer）** | 若干 `attn + ffn` 块与 bottleneck 块交织（KataGo 的做法：不是整塔替换，是每 3 块换 1 块） | **大**：QKV、softmax、LayerNorm、SwiGLU、RoPE | E + 数据规模上去 |

我的建议是 **A→B→C 一个窗口做掉，D 跟上；E/F 等数据量翻一个数量级再谈**。理由：
A/B/C 都是"信息通路"问题，D 是"目标分解"问题，都是我们实测到痛处的地方；E/F 是
"单位算力效率"问题，而我们现在不缺血。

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
