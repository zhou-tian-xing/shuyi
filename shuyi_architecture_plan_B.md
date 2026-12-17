# 数弈最终模型架构方案 B：宽主干嵌套瓶颈 Transformer

> **状态（2026-12-17）**：已实现。普通模型为 `SHUYINN5` 版本 8，带搜索价值/误差头的
> uncertainty 版为版本 9；训练记录在 `runs/training/b8c768nbt3tf-*`，演进报告见
> [`docs/reports/EVOLUTION.zh-CN.md`](docs/reports/EVOLUTION.zh-CN.md)。
>
> 模型族名：`b8c768nbt3tf`  
> Teacher：`gen_028`（`tf2-b12c336nbt2`）  
> 目标规模：约 25.8–26.0M 参数，原成熟模型的约 2.65 倍。

## 1. 架构来源

本方案借鉴 KataGo 2026 年推出的嵌套瓶颈 Transformer（Nested Bottleneck Transformer）架构，尤其是 `tf3-b10c512` 和 `tf3-b11c768`。

KataGo 将 Transformer 放在外层残差块的窄瓶颈内部，以较宽的主干保存信息，在较窄的通道空间内进行多轮 Attention 与 FFN 计算。

| KataGo 模型 | 主干宽度 | 瓶颈宽度 | 外层块数 | 内部 Transformer 层数 | 参数量 | 峰值 Elo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `b18c384nbt` | 384 | 192 | 18 | 0 | 26.33M | ~13620 |
| `tf3-b10c512` | 512 | 256 | 10 | 30 | 28.54M | ~14170 |
| `b28c512nbt` | 512 | 256 | 28 | 0 | 72.83M | ~14160 |
| `tf3-b11c768` | 768 | 384 | 11 | 33 | 70.44M | ~14540 |

数据来自 KataGo 官方架构文档（2026 年 8 月末的等 visits Elo 估计），仅用于说明其架构的参数效率，不代表等时间棋力，也不能直接推导数弈的棋力收益。

参考：
- [KataGo Network Sizes and Architectures](https://github.com/lightvector/KataGo/blob/master/docs/NetworkArchitectures.md)
- [KataGo Methods — Nested Bottleneck Residual Nets](https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md#nested-bottleneck-residual-nets)

## 2. 为什么改变现有架构

此前的数弈模型以 NBT2 卷积块为主体，少量全宽 Transformer 用于全局交互。方案 A（gen_029）将主干扩大到 512 通道，但没有改变这一基本计算模式。

方案 B 改为宽主干、窄瓶颈、多层 Transformer：

- **信息带宽**：主干由 512 扩至 768，外层残差路径保留全部通道。
- **参数分配**：移除主干中的 NBT2 空间卷积块，将主要计算预算分配给瓶颈 Transformer，而非昂贵的全宽 Attention。
- **全局交互**：从 3 层全宽 Transformer 改为 24 层窄宽度 Transformer。数弈的数字资源跨区域共享，适合反复进行全局动态信息交换；9×9 棋盘仅有 81 个 token。
- **估值能力**：保留方案 A 的双路径池化、独立 Value/Score MLP，不再引入狭窄的共享估值瓶颈。

与 KataGo 不同，本方案采用 768:256（3:1）的主干/瓶颈宽度比，而非 2:1，以维持约 26M 的参数预算；保留数弈的相对位置偏置和输入输出语义，不照搬 KataGo 的二维 RoPE 或训练配方。

| 配置 | gen_028 | 方案 A（gen_029） | 方案 B |
| --- | ---: | ---: | ---: |
| 主干通道 | 336 | 512 | **768** |
| 瓶颈通道 | 168 | 256 | 256 |
| 外层主干块数 | 14 | 15 | **8** |
| 卷积 NBT2 块数 | 12 | 12 | **0** |
| Transformer 层数 | 2 | 3 | **24** |
| Transformer 工作宽度 | 336 | 512 | 256 |
| Policy 中间通道 | 64 | 128 | 128 |
| Value/Score 聚合维度 | 152 | 792 | 1048 |
| 参数量（估算） | 9.75M | 25.25M | 约 26M |

外层块更少不等于实际计算深度更浅：方案 B 有 24 个内部 Transformer，每个包含两个独立的残差子层。

## 3. 完整网络配置

### 3.1 输入、Stem 与主干

| 模块 | 数量 | 输入 → 输出 / 配置 |
| --- | ---: | --- |
| 空间输入 | 1 | 40 × 9 × 9，维持现有编码 |
| 全局输入 | 1 | 24 维，维持现有语义 |
| Stem 空间卷积 | 1 | 5×5，40 → 768，stride=1，padding=2 |
| Stem 全局特征融合 | 1 | 沿用现有方式，24 → 768，广播至各位置 |
| 嵌套瓶颈 Transformer 块 | 8 | 768 → 256 → 768，每块包含 3 个 Transformer |
| 主干输出 | 1 | 768 × 9 × 9，接现有各输出头的预处理 |

第 1–8 个外层主干块全部采用相同配置，权重独立，不插入卷积残差块。除 Stem 外，主干仅使用逐位置线性投影与 Transformer 进行计算。

### 3.2 单个外层嵌套瓶颈块（重复 8 次）

| 顺序 | 模块 | 维度 | 配置 |
| ---: | --- | --- | --- |
| 1 | 预归一化与激活 | 768 → 768 | RMSNorm + SiLU |
| 2 | 降维投影 | 768 → 256 | 1×1 Conv / 逐 token Linear |
| 3 | Transformer 1 | 256 → 256 | Pre-RMSNorm、8 heads、SwiGLU |
| 4 | Transformer 2 | 256 → 256 | 同上，独立参数 |
| 5 | Transformer 3 | 256 → 256 | 同上，独立参数 |
| 6 | 预归一化与激活 | 256 → 256 | RMSNorm + SiLU |
| 7 | 升维投影 | 256 → 768 | 1×1 Conv / 逐 token Linear |
| 8 | 外层残差相加 | 768 → 768 | 与原始块输入相加 |

外层使用完整 768 通道的恒等残差；内部三个 Transformer 均在 256 通道空间执行。外层与内层残差同时保留。

### 3.3 单个内部 Transformer（共 24 层）

| 模块 | 配置 | 主要权重数量 |
| --- | --- | ---: |
| Attention Pre-Norm | RMSNorm，256 维 | — |
| Global 注入 | 24 → 256，沿用原 TF 的注入位置与融合方式 | 6,144 |
| Q、K、V 投影 | 各 256 → 256 | 196,608 |
| Self-Attention | 81 token，8 heads，每头 32 维；缩放点积、Softmax | — |
| 位置编码 | 保留现有二维相对位置偏置，适配 8 heads | — |
| Attention 输出投影 | 256 → 256 | 65,536 |
| Attention 残差 | 256 → 256 | — |
| FFN Pre-Norm | RMSNorm，256 维 | — |
| SwiGLU value 投影 | 256 → 768 | 196,608 |
| SwiGLU gate 投影 | 256 → 768 | 196,608 |
| SwiGLU 输出投影 | 768 → 256 | 196,608 |
| FFN 残差 | 256 → 256 | — |

SwiGLU 定义：`FFN(x) = W_down(SiLU(W_gate(x)) * W_up(x))`。

Attention 与 FFN 均有独立的 Pre-Norm 和恒等残差。RMSNorm 在每个 token 的通道维上计算；SwiGLU 隐藏宽度为 768。保留已有棋盘相对位置索引，不引入因果掩码。

外层归一化细节、全局投影宽度与保留原 Stem/输出头，是本方案对 KataGo 架构的适配约定，而非 KataGo 原版配置。

### 3.4 输出头

保留方案 A 的输出头设计与原有激活、归一化及输出语义，按 768 主干通道适配。主干的 RMSNorm/SiLU 不要求替换输出头既有的 BN/Mish。

| 模块 | 操作 | 维度 / 参数 |
| --- | --- | --- |
| Policy 预处理 | 沿用现有 BN + Mish | 768 |
| Policy 空间投影 | 1×1 Conv | 768 → 128 |
| Policy 全局融合 | 保留现有方式 | 全局 24 维，适配 128 通道 |
| Policy 输出 | 逐格 logits | 128 → 9，共 729 个动作 |
| Value/Score 共享预处理 | BN + Mish | 768 |
| 直接池化支路 | 空间平均池化 | 768 |
| 非线性池化支路 | 1×1 Conv → Mish → 空间平均池化 | 768 → 256 |
| 聚合特征 | 两路池化与 global 拼接 | 768 + 256 + 24 = 1048 |
| Value MLP | Linear → Mish → Linear → Sigmoid | 1048 → 512 → 1 |
| Score MLP | Linear → Mish → Linear → Tanh | 1048 → 512 → 1 |
| Ownership | 保留现有三分类头与预处理 | 768 → 3，每格 3 logits |
| Ownership loss 权重 | 保持不变 | 0.1 |

Value 为行动方获胜概率（含贴分 A）；Score 为行动方原始净分（不含贴分 A，保留原归一化）；Ownership 为行动方视角的终局控制权（对方／中立／己方）。Policy 动作编码、合法着法掩码及训练损失均保持不变。

## 4. 参数量与计算量

| 组成 | 单个参数量（主要矩阵） | 数量 | 合计 |
| --- | ---: | ---: | ---: |
| 外层降维 + 升维投影 | 393,216 | 8 | 3,145,728 |
| Attention Q/K/V/O | 262,144 | 24 | 6,291,456 |
| SwiGLU FFN | 589,824 | 24 | 14,155,776 |
| 主干主要矩阵小计 | — | — | **23,592,960** |
| 内层 global 投影 | 6,144 | 24 | 147,456 |
| Stem 5×5 卷积 | 768,000 | 1 | 768,000 |
| 双路径 Value/Score 头（含 BN、bias） | 1,273,602 | 1 | 1,273,602 |
| 其他 | — | — | Stem global、Policy、Ownership、归一化、位置偏置与其余 bias |
| **整网估算** | — | — | **约 25.8–26.0M** |

单个外层块的核心矩阵参数为：

`2 × 768 × 256 + 3 × (4 × 256² + 3 × 256 × 768) = 2,949,120`

理论推理开销约 2.1G MACs/局面（包含 Attention 矩阵乘法的近似估算），与方案 A 的约 1.99G 处于同一量级。实际参数量以构建后的 `sum(p.numel() for p in model.parameters())` 为准；24 层 Attention 的 Softmax、归一化、显存搬运及 kernel 启动开销可能显著影响 RTX 3080 上的实际吞吐。

## 5. 训练与实施

| 项目 | 配置 |
| --- | --- |
| 首代初始化 | 随机初始化，从 gen_028 冷启动 |
| 首代语料 | 优先复用 gen_029 已生成的 524,246 条 gen_028 teacher 样本（若完整保留且格式兼容） |
| 后续训练 | 同架构热启动 |
| 每代自对弈 | 6,000 局，256 visits |
| 训练 | 16 epochs，无跨代回放 |
| 竞技场 | 400 局，512 visits |
| 其他 | 保留 mixed 自对弈效用、错着分支、精确残局监督、A 值增强、现有 loss 与输入编码 |

首代采用已有冷启动学习率配方。Python、CPU、CUDA、导出和加载需同步支持新块结构，且保持与 gen_028 的混合评测兼容。部署前检查三端输出一致性、梯度与显存占用。

本方案不再追求简单扩容，而是用相近的参数预算重新分配主干信息宽度和全局推理深度。KataGo 的成功不能保证在数弈中取得同样收益；该方案落地后的实际吞吐、冷启动代价与棋力走势见上面的演进报告。
