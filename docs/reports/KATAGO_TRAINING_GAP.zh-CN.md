# 训练方法与 KataGo 的差距

2026-12-01。起因：用户问"训练应该对预测误差更大的点加权吗"，并指出训练器当初
"说要仿照 KataGo"，结果被简化成了 AlphaZero 的最小实现。这份文件把差距、我们自己的
实测证据和待办钉在这里，**改训练相关代码前先读它**。

一句话：**我们的训练器是 AlphaZero，不是 KataGo。** KataGo 在"目标、损失、数据加权、
搜索产数据"这四层上有十几处设计，我们只抄了骨架，其中"data 侧加权"这一层我们一处都没有。

---

## 0. 结论

1. 用户提的"按预测误差加权"**KataGo 确实在做，而且默认开着**：
   `policySurpriseDataWeight = 0.5`、`valueSurpriseDataWeight = 0.1`（`cpp/configs/training/selfplay*.cfg`）。
   我们一处都没有。这条是 KataGo 官方认定"g170 相对之前最大的改进之一"。
2. 但**value 侧照字面照抄会反向**：我们的价值目标是"这一局最后赢了没有"的**单次伯努利采样**，
   误差大的局面多数是标签噪声，不是模型无知。KataGo 在 value 侧用的是另一个量
   （KL(搜索值 ‖ 网络原始值)），权重也只有 policy 的五分之一。
3. 比"少了个加权"更严重的是：**每代 28 遍训练只有第 1 遍在起作用**。验证集从 epoch 1 起
   就不再下降，价值头在**实际使用的 A 值上**是越练越差的。多出来的 27 遍只是在背语料。

---

## 1. KataGo 做了什么（逐条可核对）

| 机制 | 机制细节 | 代码 / 文档位置 | 默认 |
| --- | --- | --- | --- |
| **Policy Surprise Weighting** | 惊讶度 = **KL(访问目标 ‖ 加过噪声的先验)**；每手写入次数 = `(1-wP-wV)·基础 + wP·归一化policy惊讶 + wV·归一化value惊讶`，再 `floor + Bernoulli(小数)` 决定写几遍 | `cpp/search/searchresults.cpp:631`（KL）、`cpp/program/play.cpp`（权重公式与 `resolveWeight`）、`docs/KataGoMethods.md` | wP=0.5, wV=0.1 |
| **不做重要性采样校正** | 就是单纯多写几遍，不缩梯度。理由：policy 只要"支持在最优点上"，不必无偏 | 同上 | — |
| **value 是 3 类分布 {win,loss,noresult} + 交叉熵** | 不是 sigmoid + MSE | `python/katago/train/metrics_pytorch.py`（`loss_value_samplewise` = 1.20 × CE） | 1.20 |
| **短线价值目标（4 个辅助头）** | 目标是**后续若干手 MCTS 根值**的指数加权平均；λ = 0 / 1/(1+0.176A) / 1/(1+0.056A) / 1/(1+0.016A)（A=棋盘面积），主头 λ=1 才是最终胜负 | `cpp/dataio/trainingwrite.cpp:566-576`（`fillValueTDTargets`）、`metrics_pytorch.py`（`loss_td_value` = KL） | `td_value_loss_scales` |
| **已定局的局面降权** | soft resignation：胜负已分后转廉价搜索、frequency weight 降到 0.1，避免把"垃圾手"写进数据 | `KataGoMethods.md` §Policy Surprise Weighting 附注 | — |
| **辅助头** | ownership 1.5、score belief(pdf) 0.020、score mean 0.0015、lead 0.0060、variance time 0.0003、opponent policy 0.15 | `metrics_pytorch.py:146-323` | 见括号 |
| **policy target pruning** | 扣掉"因为 forced playout 才产生"的那部分 visits，只留正常 PUCT 也会选的部分；被削到只剩 1 次访问的子节点直接删 | 论文 §3.2 | — |
| **playout cap randomization** | 25% 着法全搜索、75% 廉价搜索，廉价那批 policy 权重 0.15 | 论文 §3.1 | — |
| **训练/数据比** | 每个新样本平均只被看 ~4 遍（窗口 5M 行） | `-max-train-bucket-per-new-data 4`、`-no-repeat-files` | 4 |

来源：[论文](https://arxiv.org/abs/1902.10565)、[KataGoMethods.md](https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md)、
[NetworkArchitectures.md](https://github.com/lightvector/KataGo/blob/master/docs/NetworkArchitectures.md)。
本地核对用的快照在 `%TEMP%/kg/KataGo-master`（tarball，不是仓库的一部分）。

## 2. 我们做了什么

`training/train_resnet.py:872-883` 就是全部损失：

```
policy_loss = -(bp * logp).sum(dim=1).mean()      # 729 路交叉熵，权重 1.0，所有样本等权
value_loss  = mse(pred, bv)                        # sigmoid + MSE，权重 1.0
score_loss  = smooth_l1(outputs[2], bs)            # 唯一的辅助头，权重 0.5
```

- 价值目标是**硬标签**：`tools/selfplay/selfplay_gpu.cpp:1146` 把整局的
  `red`（0 / 0.5 / 1）写进该局每一个样本。**MCTS 每手的根值在生成时存在，被丢掉。**
- policy 目标是**原始访问分布**（`selfplay_gpu.cpp:946`）：729 个着法里带 1 次访问的长尾、
  以及 Dirichlet 噪声推出来的访问，全都算作要拟合的标签。
- **没有任何 per-sample 权重**，也没有 `targetWeight` 这种东西（数据格式 v4 没有这个字段）。
- A 条件化用的是"把 A 塞进 24 维全局向量 + 硬目标 `sign(raw + A)`"（`train_resnet.py:315-329`）。

## 3. 实测证据

### 3.1 28 遍训练只有第 1 遍在起作用

`runs/training/b6c96-nopass-20261129a/gen_004/train_metrics.csv`：

| epoch | train_loss | val_loss | val_policy | val_value | top1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.100 | **3.037** | **2.871** | **0.166** | **0.478** |
| 8 | 3.075 | 3.062 | 2.877 | 0.186 | 0.473 |
| 15 | 3.062 | 3.063 | 2.878 | 0.185 | 0.472 |
| 22 | 3.048 | 3.068 | 2.876 | 0.189 | 0.474 |
| 28 | 3.042 | 3.070 | 2.875 | **0.195** | 0.472 |

gen_000 / 001 / 002 是同一个形状：train 单调降，val 单调升，`val_value` 从 0.17 掉到 0.20。
验证集是同代 shard 里留出的 8%，**不是分布外**——连它都不变好，说明这 27 遍学到的东西
只对训练集那 92% 有效。

每代：18,495 步 × 512 / 196,248 局面 = **每个局面被喂 48 遍**（`plan.json`），
按 1.83 的回放系数摊到两代窗口也有 ~26 遍。KataGo 是 ~4 遍。

我们自己的对照：8 遍 / 28 遍打平，60 遍掉 32 Elo（`B10C128_RECIPE.zh-CN.md` §十）。
也就是说 28 已经在平台右侧，**再往上加是负收益，`EPOCHS_PER_GENERATION = 28` 没有依据**。

### 3.2 价值目标噪声已经到了地板

MSE 实测 0.17–0.20，而**伯努利标签的不可约噪声是 E[p(1-p)] ≤ 0.25**，典型局面落在
0.09–0.25。价值头已经贴着噪声地板，**换更大网络或多练几遍都不可能再降**——只有换目标
（软目标 / 短线目标）才行。

### 3.3 记忆化的直接证据

| 模型 | 语料 | 在不在训练集 | MSE | 解释方差 | AUC |
| --- | --- | --- | ---: | ---: | ---: |
| `b6c96-s457407` | 11-29 gen_005 | 在 | 0.116 | 53% | **0.925** |
| `b10c128-s380743` | 第三轮 gen_001 | 在 | 0.121 | 52% | 0.913 |
| `b10c128-s380743` | 第三轮 gen_002 | 不在 | 0.225 | 10% | **0.733** |
| `b6c96-s346359` | 第三轮 gen_002 | 不在 | 0.245 | 2% | 0.706 |

（`B10C128_RECIPE.zh-CN.md:280-294`）同一个模型、同一个搜索生成的下一批局面，
AUC 从 0.913 掉到 0.733。**对局里真正用到的是 0.73 那个头。**

### 3.4 A 值摊在没有用的地方

上一轮实际参数：`--a-anchor 0.5 --a-anchor-fraction 0.35`，剩下 65% 在 `[-4,4]` 上**连续
均匀抽**。A 只在整数之间才有区别，所以这 65% 基本撒在 7 个**永远用不到**的等价类上。
`train_resnet.py` 早就有 `--a-values`（每个等价类一个代表），`run_session.sh` 从没传过。
代价直接写在 3.1 的表里：`val_value` 是在 A=0.5 上量的，它在上升。

---

## 4. 为什么 value 侧不能照字面"按误差加权"

policy 侧的参照是"网络自己的先验"——干净、无噪声，所以误差大 = 有东西可学。
value 侧的参照如果是"最终胜负"，误差里混着两种东西：

- 模型无知（该学）→ **KL(搜索值 ‖ 网络值)**；
- 标签噪声（学不了）→ 一局的实际结果只是一次采样。

按 `|target − pred|` 加权，等于**专门去重复"结果纯属意外"的局面**，是 noisy-label
hard-example mining 的经典失败模式。KataGo 在 value 侧做的是反方向：把目标**变软变平滑**
（后续手搜索值的指数加权平均），加权只用 KL 而且只给 0.1，官方原话是"much more
experimental and unproven"。

**所以正确说法**：用户的直觉在 policy 侧原样成立（0.5），在 value 侧要换成
KL(搜索值‖网络值) 且只给 0.1。

---

## 5. 待办（按性价比排序，附落点）

修改任何一条之前，先按 §7 冻结一份语料做对照，不要一次改两处。

| # | 改什么 | 落点 | 成本 | 预期 |
| --- | --- | --- | --- | --- |
| 1 | 每代遍数 28 → 4~8，省下的时间换对局数 | `training/budget.py:38` `EPOCHS_PER_GENERATION` | 一行 | 立刻，见 3.1 |
| 2 | A 只留 `0.5,1.5,-0.5` 三档，anchor 占比 0.7 | `training/run_session.sh:155` 加 `--a-values` | 一行 | `val_value` 应该重新随训练下降 |
| 3 | value 损失 MSE → CE-on-logits（平局实测 0.0%，不用 3 类） | `train_resnet.py:878` | 几行 | 小，但免费 |
| 4 | **Policy surprise 加权**：`advance()` 里先验 `tlsPriors` 和访问目标都在手边，算 KL 后把该行写 `floor(w)+Bernoulli` 遍 | `tools/selfplay/selfplay_gpu.cpp:939-951` | ~30 行，**不改数据格式、不改训练器** | 最大的一条 |
| 5 | 已定局的手降权（对局结束时按胜负已定程度缩写入次数） | 同上 + `playSelfplayChunk` 收尾处 | ~20 行 | 中 |
| 6 | 数据格式 v5：每样本加 `float searchValue`（该手 MCTS 根值）+ `uint8 surprise` | `selfplay_gpu.cpp` 写盘、`train_resnet.py:68-79` dtype | 一体化改动 | 解锁下面两条 |
| 7 | 短线价值目标（λ 三档，EMA 后续手搜索值）+ 主头目标仍为最终胜负 | 依赖 #6 | 中 | 治 3.2/3.3 的病根 |
| 8 | 按 `targetWeight` 做 loss 加权（有了 #6 的字段才谈得上） | `train_resnet.py` | 小 | 依赖 #6 |

## 6. 不要做（都有实测）

- **按误差加权 value**：见 §4。
- **playout cap randomization**：需要"少 visits = 更便宜"。实测 512→1024 visits 只慢 1.6%
  （`B10C128_RECIPE.zh-CN.md` §十），这个杠杆在数弈上不存在。
- ~~**加参数/加模型**：b10c128（3.0M）在 4.9M 局面下和 b6c96（1.0M）差 18 Elo、区间重叠。~~
  **这条已作废（2026-12-01）**：外部 Numerith ONNX 模型 18.6M 参数在每步慢 10.6 倍的条件下
  6–0 打穿我们的 3.0M 榜首。加宽**我们的主干通道**确实没用，但不等于"容量不重要"，见
  [NUMERITH_ONNX_MODEL.zh-CN.md](NUMERITH_ONNX_MODEL.zh-CN.md) §5。
- **无限加训练遍数**：60 遍掉 32 Elo。

## 7. 怎么测（训练侧的对照不需要 10 小时窗口）

每代 self-play 4596 s、训练只有 503 s（**训练是窗口的 9%**），所以训练侧的 arm 极便宜：

```bash
# 1) 生成一代并冻结（约 77 分钟 @ 0.82 games/s，3774 局）
#    把 gen_00N/*.dat 单独存一份，之后所有 arm 都用这一份，绝不再生成
# 2) 每个 arm 训一遍（8 分钟）
python training/train_resnet.py --data <冻结的 shard> --init-model <同一个起点> \
    --epochs 8 --out runs/arms/<arm>.bin ...      # 各 arm 只差一个参数
# 3) 两两对局：同 visits、同颜色数，400 局 ≈ 10 分钟
shuyi_selfplay_gpu --mode match --model a.bin --model-b b.bin --visits 512 --games 400
```

一个 arm 的边际成本 ≈ 8 分钟训练 + 10 分钟对局，**一份语料可以喂十几个 arm**。
结论写回 `B10C128_RECIPE.zh-CN.md` 或新报告，并在这里补一行"已做"。

## 8. 复现本节所有数字

```bash
# 3.1 曲线
awk -F, 'NR==1 || NR%4==0' runs/training/b6c96-nopass-20261129a/gen_004/train_metrics.csv
# 3.1 遍数
cat runs/training/b6c96-nopass-20261129a/plan.json     # epochs=28, optimizer_steps=18495
grep -o -- "--lr [0-9e.-]*\|--epochs [0-9]*\|--value-weight [0-9.]*" \
    runs/training/b6c96-nopass-20261129a/session.log | sort -u
# 3.3 价值头探针
python training/probe_value_head.py --model ... --shard ...
```
